"""VirTues: cell-type predictions that change under a rotation of the crop by 90 degrees.

The cells, split and probe are those of :mod:`evaluation.invariance.celltyping.rotation`: the subset of the fold-0
held-out cells written by its ``subset`` stage, a ``StandardScaler`` on all identity rows of the VirTues embeddings
and ``LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42)`` fitted on the identity rows of
the fold-0 training images. At 90 degrees the crop path of that module reproduces ``torch.rot90(k=1)`` of the
stored crop exactly, so the ``_T_rot90`` view of :mod:`evaluation.virtues.celltyping_views` is the rotated crop.
With TTA the single-view scaler and probe are used; the TTA embedding of the rotated crop is the mean over ``g`` of
the view ``g`` of the rotated crop, i.e. the eight stored views in a permuted order (summed in that order).

Writes ``<base_path>/invariance/flip_rot90_<model>.json``.

Usage::

    python -m evaluation.virtues.celltyping_rot90 --config evaluation/virtues/configs/cords.yaml \\
        --subset $THESIS_RESULTS/celltyping/cords/invariance_rot90/subset.npz
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from evaluation.celltyping import label_mapping_path, load_config
from evaluation.celltyping.probe import load_rows
from evaluation.celltyping.views import D4, TRANSFORMS
from core.crossval import load_mapping  # upstream, on sys.path through evaluation.celltyping


def composition_table():
    """For each view g: the view h of the original crop that equals view g of the crop rotated by 90 degrees."""
    T = {k: (TRANSFORMS[k] or (lambda x: x)) for k in D4}
    g0 = torch.arange(25.).reshape(1, 5, 5)
    return {g: [h for h in D4 if torch.equal(T[h](g0), T[g](T["rot90"](g0)))][0] for g in D4}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="VirTues cohort config")
    ap.add_argument("--subset", required=True, help="subset.npz of evaluation.invariance.celltyping.rotation")
    ap.add_argument("--model", default="virtuesours_arcsinh")
    args = ap.parse_args()

    conf = load_config(args.config)
    emb = os.path.join(conf["base_path"], "embeddings")
    mapping = load_mapping(label_mapping_path(conf))
    s = np.load(args.subset, allow_pickle=True)
    comp = composition_table()

    views = {}
    for v in D4:
        X, y, t, ids = load_rows(os.path.join(emb, f"{args.model}_patch" + ("" if v == "identity" else f"_T_{v}")),
                                 mapping)
        views[v] = X
        if v == "identity":
            y0, t0, ids0 = y, t, ids
        else:
            assert np.array_equal(y, y0) and np.array_equal(t, t0) and np.array_equal(ids, ids0), v
    assert len(y0) == int(s["n_rows"]), (len(y0), int(s["n_rows"]))
    rows = s["rows"]
    assert np.array_equal(ids0[rows], s["cell_id"]) and np.array_equal(t0[rows].astype(str), s["tile"].astype(str))
    assert np.array_equal(y0[rows], s["y"])

    sc = StandardScaler().fit(views["identity"])
    clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42).fit(
        sc.transform(views["identity"])[s["train_rows"]], y0[s["train_rows"]])

    def pred(X):
        return clf.predict(sc.transform(X))

    def f1(p):
        return f1_score(y0[rows], p, average="macro", labels=clf.classes_, zero_division=0)

    p_id, p_r90 = pred(views["identity"][rows]), pred(views["rot90"][rows])
    tta_id = np.mean(np.stack([views[v][rows] for v in D4]), 0).astype(np.float32)
    tta_r90 = np.mean(np.stack([views[comp[g]][rows] for g in D4]), 0).astype(np.float32)
    pt_id, pt_r90 = pred(tta_id), pred(tta_r90)
    e0, e1 = views["identity"][rows], views["rot90"][rows]
    res = {
        "cohort": conf["dataset_name"], "n_cells": int(len(rows)), "n_images": int(len(s["images"])),
        "n_rows_all": int(len(y0)), "n_train_rows": int(len(s["train_rows"])),
        "probe_n_iter": int(np.max(clf.n_iter_)),
        "single_flips": int((p_id != p_r90).sum()), "single_flip_rate": float(np.mean(p_id != p_r90)),
        "tta_flips": int((pt_id != pt_r90).sum()), "tta_flip_rate": float(np.mean(pt_id != pt_r90)),
        "f1_identity": f1(p_id), "f1_rot90": f1(p_r90), "f1_tta": f1(pt_id), "f1_tta_rot90": f1(pt_r90),
        "rel_l2_median_single": float(np.median(np.linalg.norm(e1 - e0, axis=1) / np.linalg.norm(e0, axis=1))),
        "one_minus_cos_median_single": float(np.median(
            1 - (e0 * e1).sum(1) / np.linalg.norm(e0, axis=1) / np.linalg.norm(e1, axis=1))),
        "tta_max_abs_diff_rot90": float(np.abs(tta_r90 - tta_id).max()),
        "composition": comp,
    }
    print(json.dumps(res, indent=1))
    os.makedirs(os.path.join(conf["base_path"], "invariance"), exist_ok=True)
    with open(os.path.join(conf["base_path"], "invariance", f"flip_rot90_{args.model}.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
