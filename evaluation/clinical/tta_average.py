#!/usr/bin/env python3
"""8-view D4 TTA embeddings from stored per-view embeddings (ImmuVis-768 + TTA in tab:clinical).

Averages the eight fixed-frame views written by ``evaluation.invariance.clinical.views``
(``<views>/T_<view>/``) into one directory with the batch layout of the loader, under the model name
``--name``, so that it is read as an ordinary model of format ``immuvis``. Accumulation in float64 in
the order of ``embed.D4``, then cast to float32.

Check: the identity view, averaged over (h, w), must agree with the embeddings of the single-view
run (``--reference``, files named after ``--reference-name``) to a relative difference of 1e-3.

    python -m evaluation.clinical.tta_average --views <dir> --views-name rot-vanilla768-e199 \
        --out <dir> --name vanilla-768-pxshuf-e199-tta \
        --reference <dir> --reference-name vanilla-768-pxshuf-e199
"""
import argparse
import glob
import os
import shutil
import sys

import numpy as np
import pandas as pd

from evaluation.clinical.embed import D4

TS = list(D4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True, help="directory with T_<view>/ subdirectories")
    ap.add_argument("--views-name", required=True, help="model name in the file names of the views")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True, help="model name of the averaged files")
    ap.add_argument("--reference", required=True, help="embeddings of the single-view run")
    ap.add_argument("--reference-name", required=True)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    n, worst, checked, change = 0, 0.0, 0, []
    for f in sorted(glob.glob(f"{a.views}/T_identity/*_embeddings_batch_*.npy")):
        b = os.path.basename(f)
        m = b.replace("_embeddings_", "_metadata_").replace(".npy", ".csv")
        ref = pd.read_csv(f"{a.views}/T_identity/{m}")
        ident = np.load(f)
        acc = np.zeros(ident.shape, np.float64)
        for T in TS:
            assert pd.read_csv(f"{a.views}/T_{T}/{m}").equals(ref), (T, m)
            acc += np.load(f"{a.views}/T_{T}/{b}")
        mean = (acc / len(TS)).astype(np.float32)
        np.save(f"{a.out}/{b.replace(a.views_name, a.name)}", mean)
        shutil.copy(f"{a.views}/T_identity/{m}", f"{a.out}/{m.replace(a.views_name, a.name)}")
        n += len(ref)

        a2 = ident.reshape(len(ident), ident.shape[1], -1).mean(-1)
        m2 = mean.reshape(a2.shape[0], a2.shape[1], -1).mean(-1)
        change.append(np.linalg.norm(m2 - a2, axis=1) / np.linalg.norm(a2, axis=1))
        rb = f"{a.reference}/{b.replace(a.views_name, a.reference_name)}"
        if os.path.exists(rb):
            rm = pd.read_csv(rb.replace("_embeddings_", "_metadata_").replace(".npy", ".csv"))
            if len(rm) == len(ref):
                assert (rm["img_path"].values == ref["img_path"].values).all(), ("patch order differs", b)
            r = np.load(rb)
            r = r.reshape(len(r), r.shape[1], -1).mean(-1)
            if len(r) == len(a2):
                worst = max(worst, float(np.abs(r - a2).max() / np.abs(r).max()))
                checked += 1
            else:
                print(f"[check] {b}: {len(r)} patches in the single-view run, {len(a2)} here", flush=True)
    change = np.concatenate(change)
    print(f"wrote {a.out}: {n} patches, mean of {len(TS)} views")
    print(f"[check] identity view vs single-view run: {checked} files compared, max rel diff {worst:.1e}")
    print(f"[info] relative L2 change identity -> 8-view mean per patch: median {np.median(change):.3f}, "
          f"max {change.max():.3f}")
    if checked == 0 or worst > 1e-3:
        print("IDENTITY CHECK FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
