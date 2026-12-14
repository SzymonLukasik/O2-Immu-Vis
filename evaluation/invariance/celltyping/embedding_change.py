"""Change of the cell embedding under the seven non-identity D4 transforms of the input crop.

For an identity embedding directory ``DIR`` and the view directories ``DIR_T_<transform>`` written by
``evaluation.celltyping.inference --transform`` for the same tissues, prints per transform the maximum and mean of
``|1 - cos|`` and the maximum relative L2 change ``||e_T - e|| / ||e||`` over the cells.

The thesis measurement used the first two tissues of each cohort (``inference --limit-tiles 2``, 14,410 cells over
the three cohorts) for O2-ImmuVis-256 at the training scale, and the same tissues of the full-cohort views of
ImmuVis-768 (``--tissues-from`` the O2-ImmuVis-256 directory). ``--compare-to`` compares the identity
embeddings with another directory of the same model, e.g. the full-cohort run.

Usage::

    python -m evaluation.invariance.celltyping.embedding_change \\
        --identity $THESIS_RESULTS/check/cords/embeddings/o2immuvis_256_patch_pool_irrep_invariant_fmt_downpad64
"""
import argparse
import glob
import os

import numpy as np

from evaluation.celltyping.views import D4


def change(a, b):
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
    rel = np.linalg.norm(a - b, axis=1) / (np.linalg.norm(a, axis=1) + 1e-12)
    return np.abs(1 - cos), rel


def compare(ref_dir, other_dir, names):
    c_all, r_all = [], []
    for n in names:
        a, b = np.load(os.path.join(ref_dir, n)), np.load(os.path.join(other_dir, n))
        assert a.shape == b.shape, (ref_dir, other_dir, n, a.shape, b.shape)
        c, r = change(a, b)
        c_all.append(c)
        r_all.append(r)
    return np.concatenate(c_all), np.concatenate(r_all)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--identity", required=True, help="identity embedding directory")
    ap.add_argument("--tissues-from", dest="tissues_from", default=None,
                    help="use the tissues present in this directory (default: those of --identity)")
    ap.add_argument("--compare-to", dest="compare_to", default=None,
                    help="another identity directory of the same model to compare with")
    ap.add_argument("--csv", default=None, help="also write the rows to this CSV file")
    args = ap.parse_args()

    names = sorted(os.path.basename(p) for p in glob.glob(f"{args.tissues_from or args.identity}/*_embeddings.npy"))
    if not names:
        raise FileNotFoundError(f"no *_embeddings.npy in {args.tissues_from or args.identity}")
    n_cells = sum(np.load(os.path.join(args.identity, n), mmap_mode="r").shape[0] for n in names)
    rows = []
    if args.compare_to:
        c, r = compare(args.identity, args.compare_to, names)
        rows.append(("compare_to", c.max(), c.mean(), r.max()))
    for t in D4[1:]:
        c, r = compare(args.identity, f"{args.identity}_T_{t}", names)
        rows.append((t, c.max(), c.mean(), r.max()))

    print(f"{os.path.basename(args.identity)}: {len(names)} tissues, {n_cells} cells")
    print(f"{'comparison':14s} {'max|1-cos|':>11s} {'mean|1-cos|':>11s} {'max relL2':>10s}")
    for t, cmax, cmean, rmax in rows:
        print(f"{t:14s} {cmax:11.3e} {cmean:11.3e} {rmax:10.3e}")
    if args.csv:
        with open(args.csv, "w") as f:
            f.write("identity,comparison,tissues,cells,max_1mcos,mean_1mcos,max_rel_l2\n")
            for t, cmax, cmean, rmax in rows:
                f.write(f"{args.identity},{t},{len(names)},{n_cells},{cmax},{cmean},{rmax}\n")


if __name__ == "__main__":
    main()
