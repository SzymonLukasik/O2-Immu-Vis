#!/usr/bin/env python3
"""Per-view directories of the 8-view VirTues clinical embeddings computed by the paper's authors.

The source holds one file per cohort and split with a ``transform`` column,
``<src>/<panel>/{train,test}_{metadata.csv,embeddings.npy}``. This writes one directory per view in the
same (``virtues``) loader format, ``<out>/T_<view>/<panel>/...``, read by ``evaluate.py`` (all views)
and by the VirTues single-view row of tab:clinical (``T_identity``).

View names follow ``embed.D4`` (rotK_hflip = hflip after rotK; hflip flips the last axis). The source's
``flip`` flips the second-to-last axis and ``flip_rotK`` is rotK after that flip. With
vflip = hflip o rot180 and rotK o hflip = hflip o rot(-K): flip -> rot180_hflip, flip_rot90 -> rot90_hflip,
flip_rot180 -> hflip, flip_rot270 -> rot270_hflip.

    python -m evaluation.invariance.clinical.split_views --src <8-view dir> --out <dir>
"""
import argparse
import os

import numpy as np
import pandas as pd

MAP = {"original": "identity", "rot90": "rot90", "rot180": "rot180", "rot270": "rot270",
       "flip": "rot180_hflip", "flip_rot90": "rot90_hflip", "flip_rot180": "hflip", "flip_rot270": "rot270_hflip"}
PANELS = ["cords", "danenberg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="8-view embeddings, <src>/<panel>/{train,test}_*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for panel in PANELS:
        for split in ("train", "test"):
            m = pd.read_csv(f"{a.src}/{panel}/{split}_metadata.csv")
            X = np.load(f"{a.src}/{panel}/{split}_embeddings.npy", mmap_mode="r")
            assert len(m) == X.shape[0], (panel, split, len(m), X.shape)
            key = m["image_paths"] + "|" + m["coords0"].astype(str) + "|" + m["coords1"].astype(str)
            ref = set(key[m["transform"] == "original"])
            for src, T in MAP.items():
                out = f"{a.out}/T_{T}/{panel}"
                if os.path.exists(f"{out}/{split}_embeddings.npy"):
                    continue
                idx = np.flatnonzero((m["transform"] == src).to_numpy())
                assert set(key.iloc[idx]) == ref, (panel, split, src, "views do not line up")
                os.makedirs(out, exist_ok=True)
                m.iloc[idx].reset_index(drop=True).to_csv(f"{out}/{split}_metadata.csv", index=False)
                np.save(f"{out}/{split}_embeddings.npy", np.ascontiguousarray(X[idx]))
            print(f"{panel} {split}: {len(ref)} patches x {len(MAP)} views -> {a.out}/T_*/{panel}", flush=True)


if __name__ == "__main__":
    main()
