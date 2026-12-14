"""Check that the VirTues embeddings cover the same cells, with the same labels, as those of the ImmuVis models.

For every tissue present in both identity embedding directories, compares the cell ids and the labels; also
compares the label counts over all tissues. Usage::

    python -m evaluation.virtues.label_check \\
        --virtues $THESIS_RESULTS/virtues/cords/embeddings/virtuesours_arcsinh_patch \\
        --immuvis $THESIS_RESULTS/celltyping/cords/embeddings/immuvis_768_patch_fmt_downpad64
"""
import argparse
import glob
import os

import numpy as np


def class_counts(labels, counts):
    u, k = np.unique(labels.astype(str), return_counts=True)
    for a, b in zip(u, k):
        counts[a] = counts.get(a, 0) + int(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--virtues", required=True, help="VirTues identity embedding directory")
    ap.add_argument("--immuvis", required=True, help="ImmuVis identity embedding directory of the same cohort")
    args = ap.parse_args()

    vf = sorted(glob.glob(os.path.join(args.virtues, "*_labels.npy")))
    of = sorted(glob.glob(os.path.join(args.immuvis, "*_labels.npy")))
    common = sorted(set(map(os.path.basename, of)) & set(map(os.path.basename, vf)))
    same = cells = 0
    cls_v, cls_o = {}, {}
    for f in common:
        lv = np.load(os.path.join(args.virtues, f), allow_pickle=True)
        lo = np.load(os.path.join(args.immuvis, f), allow_pickle=True)
        iv = np.load(os.path.join(args.virtues, f.replace("_labels", "_cell_ids")), allow_pickle=True)
        io = np.load(os.path.join(args.immuvis, f.replace("_labels", "_cell_ids")), allow_pickle=True)
        if len(lv) == len(lo) and (iv == io).all():
            same += int((lv == lo).all())
            cells += len(lv)
        class_counts(lv, cls_v)
        class_counts(lo, cls_o)
    print(f"tissues ImmuVis / VirTues / common: {len(of)} / {len(vf)} / {len(common)}; "
          f"tissues with identical cell ids and labels: {same} ({cells} cells); "
          f"label counts equal: {cls_v == cls_o}")
    if cls_v != cls_o:
        print(f"  VirTues {cls_v}\n  ImmuVis {cls_o}")


if __name__ == "__main__":
    main()
