#!/usr/bin/env python3
"""8-view TTA embeddings of a base model in each of the eight orientations, from stored per-view embeddings.

The TTA embedding of the T-transformed tile is the mean over g in D4 of enc(g(T(tile))). Since
g(T(x)) = h(x) for one h in D4, and the stored view ``T_h`` is enc(h(tile)), it equals the mean over g of
``stored[h(T, g)]``. The composition table h(T, g) is derived from the transforms of ``embed.D4`` and
verified on two random arrays. Accumulation as in ``evaluation.clinical.tta_average`` (float64, g in the
order of ``embed.D4``, then float32). Each row of the table is a permutation of D4, so the eight TTA
views are means of the same eight arrays in a different order.

Output: ``<out>/T_<view>/<name>_<split>_image_patches_{embeddings,metadata}_batch_<i>.{npy,csv}``.
Checks: the metadata of every stored view are identical; with ``--reference`` the identity TTA view must
equal the TTA embeddings of ``tta_average.py`` to 1e-6.

    python -m evaluation.invariance.clinical.tta_views --views <dir> --views-name rot-vanilla768-e199 \
        --out <dir> --name rot-vanilla768-e199-tta8 [--reference <dir> --reference-name vanilla-768-pxshuf-e199-tta]
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from evaluation.clinical.embed import D4

TS = list(D4)


def composition_table():
    """h(T, g) with D4[g](D4[T](x)) == D4[h](x)."""
    x = torch.randn(1, 1, 6, 6, generator=torch.Generator().manual_seed(0))
    assert len({tuple(D4[T](x).flatten().tolist()) for T in TS}) == 8      # the 8 transforms differ on x
    H = {}
    for T in TS:
        for g in TS:
            y = D4[g](D4[T](x))
            hits = [h for h in TS if torch.equal(D4[h](x), y)]
            assert len(hits) == 1, (T, g, hits)
            H[T, g] = hits[0]
        assert sorted(H[T, g] for g in TS) == sorted(TS), T                  # each row is a permutation of D4
    x2 = torch.randn(3, 2, 5, 5, generator=torch.Generator().manual_seed(1))
    assert all(torch.equal(D4[g](D4[T](x2)), D4[H[T, g]](x2)) for T in TS for g in TS)
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", required=True, help="directory with T_<view>/ subdirectories (all eight)")
    ap.add_argument("--views-name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--reference", default=None, help="TTA embeddings of tta_average.py")
    ap.add_argument("--reference-name", default=None)
    a = ap.parse_args()

    H = composition_table()
    print("composition table h(T, g) [row T, column g in the order of the views]:")
    for T in TS:
        print(f"  {T:13s} " + " ".join(f"{H[T, g]:13s}" for g in TS))
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists; not overwriting")
    for T in TS:
        os.makedirs(f"{a.out}/T_{T}")

    n, ref_checked, ref_worst, ref_exact = 0, 0, 0.0, True
    pair_abs, pair_rel, pair_l2, n_identical_files = 0.0, 0.0, 0.0, 0
    files = sorted(glob.glob(f"{a.views}/T_identity/*_embeddings_batch_*.npy"))
    for f in files:
        b = os.path.basename(f)
        m = b.replace("_embeddings_", "_metadata_").replace(".npy", ".csv")
        meta = pd.read_csv(f"{a.views}/T_identity/{m}")
        views = {}
        for T in TS:
            assert pd.read_csv(f"{a.views}/T_{T}/{m}").equals(meta), (T, m)
            views[T] = np.load(f"{a.views}/T_{T}/{b}")
        tta = {}
        for T in TS:
            acc = np.zeros(views["identity"].shape, np.float64)
            for g in TS:
                acc += views[H[T, g]]
            tta[T] = (acc / len(TS)).astype(np.float32)
            np.save(f"{a.out}/T_{T}/{b.replace(a.views_name, a.name)}", tta[T])
            meta.to_csv(f"{a.out}/T_{T}/{m.replace(a.views_name, a.name)}", index=False)
        n += len(meta)
        n_identical_files += all(np.array_equal(tta[T], tta["identity"]) for T in TS)
        for T1, T2 in itertools.combinations(TS, 2):
            x, y = tta[T1][:, :, 0, 0].astype(np.float64), tta[T2][:, :, 0, 0].astype(np.float64)
            pair_abs = max(pair_abs, float(np.abs(x - y).max()))
            pair_rel = max(pair_rel, float(np.abs(x - y).max() / np.abs(x).max()))
            pair_l2 = max(pair_l2, float((np.linalg.norm(x - y, axis=1) / np.linalg.norm(x, axis=1)).max()))
        if a.reference:
            r = f"{a.reference}/{b.replace(a.views_name, a.reference_name)}"
            if os.path.exists(r):
                rm = pd.read_csv(r.replace("_embeddings_", "_metadata_").replace(".npy", ".csv"))
                assert rm.equals(meta), ("metadata differs from the reference TTA run", b)
                rv = np.load(r)
                ref_exact &= bool(np.array_equal(rv, tta["identity"]))
                ref_worst = max(ref_worst, float(np.abs(rv - tta["identity"]).max()))
                ref_checked += 1
    res = dict(n_patches=n, n_files=len(files), files_with_all_8_identical=n_identical_files,
               max_abs_diff_between_orientations=pair_abs, max_rel_diff_between_orientations=pair_rel,
               max_patch_relL2_between_orientations=pair_l2, ref_files_checked=ref_checked,
               ref_identity_bitwise_equal=ref_exact, ref_identity_max_abs=ref_worst)
    print(json.dumps(res, indent=1))
    with open(f"{a.out}/tta_views.json", "w") as fh:
        json.dump(res, fh, indent=1)
    if a.reference and (ref_checked != len(files) or ref_worst > 1e-6):
        sys.exit("TTA identity view does not match the reference TTA run")


if __name__ == "__main__":
    main()
