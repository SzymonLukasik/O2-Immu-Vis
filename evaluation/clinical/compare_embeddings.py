#!/usr/bin/env python3
"""Compare two sets of clinical patch embeddings, patches matched by (img_path, coords0, coords1).

Every patch of ``--a`` must be present in ``--b`` (e.g. a recomputed sample against the stored run); of
``--b`` only the matching patches are read.
Reports max |a - b| / max |a| over all matched values and the per-patch relative L2 difference. With
``--pool`` both sides are averaged over the latent grid (h, w) first, which makes per-pixel embeddings
comparable with pooled (C, 1, 1) ones.

    python -m evaluation.clinical.compare_embeddings --a <dir> --a-name <name> --b <dir> --b-name <name> \
        [--pool] [--tol 1e-3]
"""
import argparse
import glob
import sys

import numpy as np
import pandas as pd

KEY = ["img_path", "coords0", "coords1"]


def _rows(e, pool):
    e = e.mean((2, 3)) if pool else e
    return list(np.asarray(e).reshape(len(e), -1).astype(np.float64))


def load(d, prefix, split, pool, keys=None):
    """Patches of one split; with ``keys`` (a frame of KEY columns) only those patches are read."""
    out = []
    for m in sorted(glob.glob(f"{d}/{prefix}_{split}_image_patches_metadata_batch_*.csv")):
        df = pd.read_csv(m)
        e = np.load(m.replace("_metadata_", "_embeddings_").replace(".csv", ".npy"), mmap_mode="r")
        assert len(df) == len(e), m
        if keys is not None:
            df = df.reset_index().merge(keys, on=KEY)
            if df.empty:
                continue
            e = e[df.pop("index").to_numpy()]
        df["row"] = _rows(e, pool)
        out.append(df)
    return pd.concat(out, ignore_index=True) if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--a-name", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--b-name", required=True)
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("--tol", type=float, default=1e-3)
    a = ap.parse_args()

    worst, n, rel = 0.0, 0, []
    for split in ("train", "test"):
        x = load(a.a, a.a_name, split, a.pool)
        if x is None:
            continue
        y = load(a.b, a.b_name, split, a.pool, keys=x[KEY])
        assert not x.duplicated(KEY).any() and not y.duplicated(KEY).any()
        j = x.merge(y, on=KEY, suffixes=("_a", "_b"))
        assert len(j) == len(x), (split, len(j), len(x))
        u, v = np.stack(j["row_a"].values), np.stack(j["row_b"].values)
        worst = max(worst, float(np.abs(u - v).max() / np.abs(u).max()))
        rel.append(np.linalg.norm(u - v, axis=1) / np.linalg.norm(u, axis=1))
        n += len(j)
        print(f"{split}: {len(j)} patches matched by (img_path, coords), {u.shape[1]} values each")
    rel = np.concatenate(rel)
    ok = worst < a.tol
    print(f"max |a - b| / max |a| = {worst:.3e}; per-patch relative L2: median {np.median(rel):.3e}, "
          f"max {rel.max():.3e}; {n} patches -> {'PASS' if ok else 'FAIL'} (tol {a.tol:g})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
