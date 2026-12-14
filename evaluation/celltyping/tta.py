"""Test-time augmentation over D4: the per-cell mean of the embeddings of the eight D4 views.

Reads the identity directory ``<base_path>/embeddings/<source>`` and the seven view directories
``<source>_T_<transform>`` written by :mod:`evaluation.celltyping.inference`, checks that every view has the same
cells in the same order, and writes the mean to ``<source>_tta_d4`` (embeddings, labels and cell ids of the
identity view, and ``tta_manifest.json``). The views are averaged in the order of
:data:`evaluation.celltyping.views.D4`.

Usage::

    python -m evaluation.celltyping.tta --config evaluation/celltyping/configs/cords.yaml \\
        --source immuvis_768_patch_fmt_downpad64
"""
import argparse
import glob
import json
import os
from datetime import datetime

import numpy as np

from evaluation.celltyping import load_config
from evaluation.celltyping.views import D4

TTA_NAME = "tta_d4"


def _load_tissue(emb_dir: str, prefix: str):
    X = np.load(os.path.join(emb_dir, f"{prefix}_embeddings.npy"), allow_pickle=True).astype(np.float32)
    lab = os.path.join(emb_dir, f"{prefix}_labels.npy")
    y = np.load(lab, allow_pickle=True) if os.path.exists(lab) else None
    ids = np.load(os.path.join(emb_dir, f"{prefix}_cell_ids.npy"), allow_pickle=True)
    return X, y, ids


def aggregate_tta(emb_root: str, source: str) -> dict:
    src = {t: os.path.join(emb_root, source + ("" if t == "identity" else f"_T_{t}")) for t in D4}
    for t, d in src.items():
        if not os.path.isdir(d):
            raise FileNotFoundError(f"embeddings of the view {t!r} missing: {d}")
    prefixes = [os.path.basename(f)[: -len("_embeddings.npy")]
                for f in sorted(glob.glob(os.path.join(src["identity"], "*_embeddings.npy")))]
    if not prefixes:
        raise FileNotFoundError(f"no *_embeddings.npy in {src['identity']}")
    out_dir = os.path.join(emb_root, f"{source}_{TTA_NAME}")
    os.makedirs(out_dir, exist_ok=True)

    total = 0
    for prefix in prefixes:
        views = {t: _load_tissue(d, prefix) for t, d in src.items()}
        ref_ids = views["identity"][2]
        for t, (_, _, ids) in views.items():
            if ids.shape != ref_ids.shape or not np.array_equal(ids, ref_ids):
                raise ValueError(f"tissue {prefix!r}: the cells of view {t!r} differ from the identity view")
        X_mean = np.mean(np.stack([views[t][0] for t in D4], axis=0), axis=0).astype(np.float32)
        _, y, ids = views["identity"]
        np.save(os.path.join(out_dir, f"{prefix}_embeddings.npy"), X_mean)
        if y is not None:
            np.save(os.path.join(out_dir, f"{prefix}_labels.npy"), y)
        np.save(os.path.join(out_dir, f"{prefix}_cell_ids.npy"), ids)
        total += len(X_mean)

    manifest = {"source": source, "tta_name": TTA_NAME, "tta_transforms": D4, "aggregation": "mean",
                "n_tissues": len(prefixes), "n_cells": total,
                "created_at": datetime.utcnow().isoformat() + "Z"}
    with open(os.path.join(out_dir, "tta_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[tta] mean of {len(D4)} views, {total} cells -> {out_dir}")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="cohort config")
    ap.add_argument("--source", required=True,
                    help="identity embedding directory name under <base_path>/embeddings, "
                         "e.g. immuvis_768_patch_fmt_downpad64")
    args = ap.parse_args()
    aggregate_tta(os.path.join(load_config(args.config)["base_path"], "embeddings"), args.source)


if __name__ == "__main__":
    main()
