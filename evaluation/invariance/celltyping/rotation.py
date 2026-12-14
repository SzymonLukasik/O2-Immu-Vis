"""Cell-type predictions that change when the cell crop is rotated by 90 degrees.

Cells: the held-out part of fold 0 of ``StratifiedGroupKFold(5, shuffle=True, random_state=42)`` over the
images of the cohort (rows and labels as the probe of :mod:`evaluation.celltyping.probe` reads them from the
stored identity embeddings of ImmuVis-768; those of O2-ImmuVis-256 must line up). If that part has more than
30,000 cells, its images are permuted (``default_rng(0)``) and whole images are taken until at least 20,000
cells are reached. Of these images, in the same order, the first ones up to at least 10,000 cells form the
subset (11,098 / 11,444 / 10,222 cells for IMMUcan Phenotyping / cords / danenberg).

Probe: per model, ``StandardScaler`` fitted on all stored identity rows of the cohort and
``LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42)`` fitted on the stored identity
rows of the fold-0 training images. ImmuVis-768 with TTA uses the single-view scaler and probe.

Crops: a 64 x 64 window of the raw image and of the instance mask around the cell (rounded centroid, the same
rounding as the upstream crop extraction, zero outside the image). The 32 x 32 crop is sampled from the window
about the centre of the stored crop, image bilinear and mask nearest neighbour, then masked to the cell. At 0
degrees this reproduces the stored crop and at 90 degrees ``torch.rot90(k=1)`` of it exactly (both checked on
every cell). The crops are preprocessed and encoded at the training scale by
:func:`evaluation.celltyping.hook.setup_model`; for ImmuVis-768 the mean over the eight D4 views of each crop is
computed as well.

A changed prediction is a cell whose predicted type differs between the crop and the rotated crop.

Stages (each per cohort)::

    subset   rows and fold-0 split -> <out>/subset.npz
    probe    probes on the stored identity embeddings -> <out>/probe_<model>.joblib, stored_identity_<model>.npy
    embed    crops at 0 and 90 degrees, encoded -> <out>/emb_<model>[_no_tf32]/<tile>.npz
    count    changed predictions and embedding change -> <out>/count_<model>[_no_tf32].json

Usage (from the repository root)::

    python -m evaluation.invariance.celltyping.rotation subset --config evaluation/celltyping/configs/cords.yaml
    python -m evaluation.invariance.celltyping.rotation probe  --config evaluation/celltyping/configs/cords.yaml
    python -m evaluation.invariance.celltyping.rotation embed  --config ... --model immuvis_768 --batch 256
    python -m evaluation.invariance.celltyping.rotation count  --config ... --model immuvis_768

The thesis counts were computed with batch 256 for ImmuVis-768, and for O2-ImmuVis-256 with batch 64 (32 on
cords), both in the default TF32 mode of the GPU; O2-ImmuVis-256 also with ``--no-tf32`` (full single
precision). The batch size changes the floating-point rounding of the embeddings, not their meaning.
"""
import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from evaluation.celltyping import DEFAULT_REGISTRY, label_mapping_path, load_config, load_registry_entry

MODELS = {"immuvis_768": "spatial_mean", "o2immuvis_256": "irrep_invariant"}
BASE_MODEL = "immuvis_768"
STORED = {"immuvis_768": "immuvis_768_patch_fmt_downpad64",
          "o2immuvis_256": "o2immuvis_256_patch_pool_irrep_invariant_fmt_downpad64"}
SUB_MIN, SUB_MAX = 20000, 30000    # held-out part above SUB_MAX cells: whole images until SUB_MIN cells
SUB_CUT = 10000                    # subset: the first of those images until SUB_CUT cells
WIN, CW = 64, 31.5                 # window size; window coordinate of the rotation centre
CHUNK = 512                        # cells per crop batch inside a tile
VIEWS = {"reference": 0.0, "rot90": 90.0}


def stored_dir(conf, name):
    return name if os.path.isabs(name) else os.path.join(conf["base_path"], "embeddings", name)


def mapping_for(conf):
    from core.crossval import load_mapping
    return load_mapping(label_mapping_path(conf))


def stage_subset(conf, out, stored):
    from sklearn.model_selection import StratifiedGroupKFold
    from evaluation.celltyping.probe import load_rows
    mapping = mapping_for(conf)
    X, y, t, ids = load_rows(stored_dir(conf, stored[BASE_MODEL]), mapping)
    for m in MODELS:
        if m != BASE_MODEL:
            _, y2, t2, ids2 = load_rows(stored_dir(conf, stored[m]), mapping)
            assert np.array_equal(y, y2) and np.array_equal(t, t2) and np.array_equal(ids, ids2), \
                f"rows of {m} do not line up with {BASE_MODEL}"
    tr, te = next(iter(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, t)))
    imgs = np.array(sorted(set(t[te])))
    if len(te) > SUB_MAX:
        order, n = [], 0
        for im in imgs[np.random.default_rng(0).permutation(len(imgs))]:
            order.append(im)
            n += int((t[te] == im).sum())
            if n >= SUB_MIN:
                break
    else:
        order = list(imgs)
    take, n = [], 0
    for im in order:
        take.append(im)
        n += int((t[te] == im).sum())
        if n >= SUB_CUT:
            break
    sub = te[np.isin(t[te], take)]
    np.savez(f"{out}/subset.npz", rows=sub, tile=t[sub].astype(str), cell_id=ids[sub], y=y[sub], train_rows=tr,
             test_rows=te, images=np.array(take, dtype=str), n_rows=len(y))
    print(f"{len(y)} rows; fold-0 held-out {len(te)} cells / {len(imgs)} images; "
          f"subset {len(sub)} cells / {len(take)} images: {take}", flush=True)


def stage_probe(conf, out, stored):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from evaluation.celltyping.probe import load_rows
    mapping = mapping_for(conf)
    inv = {v: k for k, v in mapping.items()}
    s = np.load(f"{out}/subset.npz", allow_pickle=True)
    for m in MODELS:
        X, y, _, ids = load_rows(stored_dir(conf, stored[m]), mapping)
        assert len(y) == int(s["n_rows"]) and np.array_equal(ids[s["rows"]], s["cell_id"])
        np.save(f"{out}/stored_identity_{m}.npy", X[s["rows"]])
        path = f"{out}/probe_{m}.joblib"
        if os.path.exists(path):
            continue
        t0 = time.time()
        sc = StandardScaler().fit(X)
        Xs = sc.transform(X).astype(np.float32)
        clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42).fit(
            Xs[s["train_rows"]], y[s["train_rows"]])
        joblib.dump({"scaler": sc, "clf": clf, "class_names": [str(inv.get(k, k)) for k in clf.classes_]}, path)
        print(f"probe {m}: {(time.time() - t0) / 60:.1f} min, n_iter {int(np.max(clf.n_iter_))}", flush=True)


def _bilinear(win, pr, pc):
    """win (N, C, H, W) float64; pr, pc (h, w) source positions; zero outside win. Returns (N, C, h, w)."""
    H, W = win.shape[-2:]
    pr, pc = np.round(pr, 9), np.round(pc, 9)    # grid positions at 0 and 90 degrees hit the grid exactly
    r0, c0 = np.floor(pr).astype(int), np.floor(pc).astype(int)
    wr, wc = pr - r0, pc - c0
    pad = np.pad(win, ((0, 0), (0, 0), (1, 2), (1, 2)))       # zero ring, so that r0 in [-1, H] is addressable

    def g(r, cc):
        valid = (r >= -1) & (r <= H) & (cc >= -1) & (cc <= W)
        return pad[:, :, np.clip(r, -1, H) + 1, np.clip(cc, -1, W) + 1] * valid
    return (1 - wr) * ((1 - wc) * g(r0, c0) + wc * g(r0, c0 + 1)) + wr * ((1 - wc) * g(r0 + 1, c0) + wc * g(r0 + 1, c0 + 1))


def _nearest(win, pr, pc):
    """win (N, H, W) int; nearest neighbour, 0 outside."""
    H, W = win.shape[-2:]
    r = np.floor(np.round(pr, 9) + 0.5).astype(int)
    cc = np.floor(np.round(pc, 9) + 0.5).astype(int)
    valid = (r >= 0) & (r < H) & (cc >= 0) & (cc < W)
    return win[:, np.clip(r, 0, H - 1), np.clip(cc, 0, W - 1)] * valid


def _positions(theta, n, centre_out, centre_in):
    """Source positions of an n x n output rotated by theta about the centres, in the sense of torch.rot90(k=1)."""
    a = np.deg2rad(theta)
    ca, sa = np.cos(a), np.sin(a)
    i, j = np.meshgrid(np.arange(n) - centre_out, np.arange(n) - centre_out, indexing="ij")
    return centre_in + i * ca + j * sa, centre_in - i * sa + j * ca


def make_crops(img_w, mask_w, cids, theta):
    """img_w (N, C, 64, 64) float64 windows, mask_w (N, 64, 64) instance windows -> (N, C, 32, 32) float32 crops."""
    pr, pc = _positions(theta, 32, 15.5, CW)
    im, mk = _bilinear(img_w, pr, pc), _nearest(mask_w, pr, pc)
    cm = (mk == cids[:, None, None]).astype(np.float64)
    return (im * cm[:, None]).astype(np.float32)


class Tile:
    """Raw image and instance mask of one tile, zero-padded, with the 64 x 64 window around each cell."""

    def __init__(self, processed_dir, tid, pos):
        self.img = np.load(os.path.join(processed_dir, "images", f"{tid}.npy"))
        self.mask = np.load(os.path.join(processed_dir, "masks", f"{tid}.npy"))
        self.H, self.W = self.mask.shape
        P = 40
        self.imgp = np.pad(self.img, ((0, 0), (P, P), (P, P)))
        self.maskp = np.pad(self.mask, ((P, P), (P, P)))
        self.P, self.pos, self.tid = P, pos, tid

    def windows(self, cids):
        iw, mw = [], []
        for cid in cids:
            r, c = (float(v) for v in self.pos.loc[(self.tid, int(cid))])
            r0 = int(np.clip(np.round(r), 0, self.H - 1)) + self.P     # rounding and clipping of the crop extraction
            c0 = int(np.clip(np.round(c), 0, self.W - 1)) + self.P
            iw.append(self.imgp[:, r0 - 32:r0 + 32, c0 - 32:c0 + 32])
            mw.append(self.maskp[r0 - 32:r0 + 32, c0 - 32:c0 + 32])
        return np.stack(iw).astype(np.float64), np.stack(mw)


_PP = {}


def _pp_init(dataset_name, clip_limits):
    _PP["d"], _PP["c"] = dataset_name, clip_limits


def _pp(a):
    import torch
    from evaluation.celltyping.hook import preprocess
    return preprocess(torch.from_numpy(a), _PP["d"], _PP["c"]).numpy()


def emb_dir(out, model, no_tf32):
    return f"{out}/emb_{model}" + ("_no_tf32" if no_tf32 else "")


def stage_embed(conf, out, model_key, registry, batch, nproc, no_tf32):
    import multiprocessing as mp
    import torch
    import yaml
    from evaluation.celltyping.hook import setup_model
    from evaluation.celltyping.views import D4, TRANSFORMS, disable_tf32, set_determinism

    s = np.load(f"{out}/subset.npz", allow_pickle=True)
    ed = emb_dir(out, model_key, no_tf32)
    os.makedirs(ed, exist_ok=True)
    entry = load_registry_entry(registry, model_key)
    set_determinism()
    model, prepare_fn, get_channels, compute_fn, device = setup_model(
        dataset_name=conf["dataset_name"], pooling=MODELS[model_key], input_format="downpad64", **entry)
    if no_tf32:
        disable_tf32()
    tta = model_key == BASE_MODEL
    channels = get_channels(None, None)
    with open(entry["panel_conf_path"]) as f:
        clip_limits = yaml.safe_load(f).get("clip_limits")
    ann = pd.read_csv(os.path.join(conf["processed_dir"], "sce_annotations.csv"))
    ann = ann.drop_duplicates(["tissue_id", "cell_id"], keep="last")
    pos = ann.set_index(["tissue_id", "cell_id"])[["Pos_Y", "Pos_X"]]
    views = [TRANSFORMS[t] for t in D4]
    pool = mp.get_context("fork").Pool(nproc, initializer=_pp_init, initargs=(conf["dataset_name"], clip_limits))

    def encode(crops_pp):
        res = {"single": [], "tta": []} if tta else {"single": []}
        for st in range(0, len(crops_pp), batch):
            xs = [torch.from_numpy(a) for a in crops_pp[st:st + batch]]
            chs = [channels] * len(xs)
            _, tok, _, _ = compute_fn(model, xs, chs, None, device, batch)
            res["single"].append(tok.float().cpu().numpy())
            if tta:
                acc = tok.float().cpu().numpy().astype(np.float64)
                for T in views[1:]:
                    _, tk, _, _ = compute_fn(model, [T(x) for x in xs], chs, None, device, batch)
                    acc += tk.float().cpu().numpy()
                res["tta"].append((acc / 8).astype(np.float32))
        return {k: np.concatenate(v) for k, v in res.items()}

    t_all = time.time()
    for tid in dict.fromkeys(s["tile"]):
        fo = f"{ed}/{tid}.npz"
        if os.path.exists(fo):
            continue
        t0 = time.time()
        cids = s["cell_id"][s["tile"] == tid]
        tile = Tile(conf["processed_dir"], tid, pos)
        acc = {}
        chk = {"n_exact_ref": 0, "maxabs_ref": 0.0, "n_exact_rot90": 0, "maxabs_rot90": 0.0}
        for c0 in range(0, len(cids), CHUNK):
            cc = cids[c0:c0 + CHUNK]
            iw, mw = tile.windows(cc)
            stored = np.stack([np.load(os.path.join(conf["processed_dir"], "crops", f"{tid}_{c}.npy")) for c in cc])
            for view, theta in VIEWS.items():
                crops = make_crops(iw, mw, cc, theta)
                ref = stored if view == "reference" else np.rot90(stored, 1, axes=(-2, -1))
                key = "ref" if view == "reference" else "rot90"
                chk[f"n_exact_{key}"] += int(sum(np.array_equal(a, b) for a, b in zip(crops, ref)))
                chk[f"maxabs_{key}"] = max(chk[f"maxabs_{key}"], float(np.abs(crops - ref).max()))
                crops_pp = pool.map(_pp, list(crops), chunksize=16)
                for k, v in encode(crops_pp).items():
                    acc.setdefault(f"{k}_{view}", []).append(v)
        res = {"cell_id": cids, **{k: np.concatenate(v) for k, v in acc.items()}}
        for k, v in chk.items():
            res[f"chk_{k}"] = np.array(v)
        np.savez(fo + ".tmp.npz", **res)
        os.replace(fo + ".tmp.npz", fo)
        print(f"{tid}: {len(cids)} cells, {(time.time() - t0) / 60:.1f} min, crop checks {chk} "
              f"(total {(time.time() - t_all) / 60:.1f} min)", flush=True)
    pool.close()
    print(f"embed done ({model_key}{', TF32 off' if no_tf32 else ''})", flush=True)


def stage_count(conf, out, model_key, no_tf32):
    import joblib
    s = np.load(f"{out}/subset.npz", allow_pickle=True)
    ed = emb_dir(out, model_key, no_tf32)
    parts = {}
    for tid in dict.fromkeys(s["tile"]):
        z = np.load(f"{ed}/{tid}.npz")
        assert np.array_equal(z["cell_id"], s["cell_id"][s["tile"] == tid]), tid
        for k in z.files:
            parts.setdefault(k, []).append(z[k] if not k.startswith("chk_") else z[k][None])
    E = {k: np.concatenate(v) for k, v in parts.items()}
    n = len(s["rows"])
    pr = joblib.load(f"{out}/probe_{model_key}.joblib")

    def predict(X):
        return pr["clf"].predict(pr["scaler"].transform(X))

    res = {"cohort": conf["dataset_name"], "model": model_key, "tf32": not no_tf32, "n_cells": int(n),
           "n_images": int(len(s["images"])),
           "crops_exact_reference": f"{int(E['chk_n_exact_ref'].sum())}/{n}",
           "crops_exact_rot90": f"{int(E['chk_n_exact_rot90'].sum())}/{n}"}
    stored = np.load(f"{out}/stored_identity_{model_key}.npy")
    e0 = E["single_reference"]
    res["reference_vs_stored"] = {
        "maxabs": float(np.abs(e0 - stored).max()),
        "rel_l2_max": float(np.max(np.linalg.norm(e0 - stored, axis=1) / np.linalg.norm(stored, axis=1))),
        "predictions_differ": int((predict(e0) != predict(stored)).sum())}
    for variant in ("single", "tta"):
        if f"{variant}_reference" not in E:
            continue
        e0, e90 = E[f"{variant}_reference"], E[f"{variant}_rot90"]
        p0, p90 = predict(e0), predict(e90)
        rel = np.linalg.norm(e90 - e0, axis=1) / np.linalg.norm(e0, axis=1)
        res[variant] = {"changed": int((p0 != p90).sum()), "changed_share": float(np.mean(p0 != p90)),
                        "rel_l2_median": float(np.median(rel)), "rel_l2_max": float(rel.max()),
                        "changed_cell_ids": [int(i) for i in s["cell_id"][p0 != p90]]}
    path = f"{out}/count_{model_key}" + ("_no_tf32" if no_tf32 else "") + ".json"
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["subset", "probe", "embed", "count"])
    ap.add_argument("--config", required=True, help="cohort config (evaluation/celltyping/configs/<cohort>.yaml)")
    ap.add_argument("--out", default=None, help="output directory (default <base_path>/invariance_rot90)")
    ap.add_argument("--embeddings", action="append", default=[], metavar="MODEL=DIR",
                    help="stored identity embeddings of a model (name under <base_path>/embeddings, or an absolute "
                         f"path); defaults: {STORED}")
    ap.add_argument("--model", choices=list(MODELS), help="embed / count: the model")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--nproc", type=int, default=6, help="processes for the preprocessing of the crops")
    ap.add_argument("--no-tf32", dest="no_tf32", action="store_true",
                    help="embed / count: convolutions in full single precision instead of the default TF32")
    a = ap.parse_args()
    conf = load_config(a.config)
    out = a.out or os.path.join(conf["base_path"], "invariance_rot90")
    os.makedirs(out, exist_ok=True)
    stored = dict(STORED)
    for item in a.embeddings:
        k, v = item.split("=", 1)
        if k not in MODELS:
            raise ValueError(f"unknown model {k!r}")
        stored[k] = v
    if a.stage in ("embed", "count") and a.model is None:
        ap.error("--model is required for embed and count")
    if a.stage == "subset":
        stage_subset(conf, out, stored)
    elif a.stage == "probe":
        stage_probe(conf, out, stored)
    elif a.stage == "embed":
        stage_embed(conf, out, a.model, a.registry, a.batch, a.nproc, a.no_tf32)
    else:
        stage_count(conf, out, a.model, a.no_tf32)


if __name__ == "__main__":
    main()
