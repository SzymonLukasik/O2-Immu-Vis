"""Per-marker table of one leave-one-marker-out run.

Reads the per-patch table written by run_validation.py (``<checkpoint>_full.csv``) and writes one row per marker:

    mse_mean        mean over the images of the per-image MSE
    pearson_mean    mean over the images of the per-image Pearson correlation
    pooled_pearson  Pearson correlation over the pixels of all images, from the per-image sufficient statistics
    n_images        number of images

A summary line (means over the markers, median MSE, and the correlation over all rows of the mean log-variance
with the log-MSE) is printed and, with ``--series``, appended to a text file.

Usage (from the repository root):

    python -m evaluation.virtual_staining.aggregate RUN_DIR/<checkpoint>_full.csv \\
        "$THESIS_RESULTS/virtual_staining/per_marker/aggregated_per_marker_o2immuvis_256_e199.csv"
"""
import argparse

import numpy as np
import pandas as pd


def aggregate(d):
    g = d.groupby("marker")
    s = g[["sum_pred", "sum_gt", "sum_pred2", "sum_gt2", "sum_predgt", "n_pix"]].sum()
    n = s.n_pix
    cov = s.sum_predgt / n - (s.sum_pred / n) * (s.sum_gt / n)
    vp = s.sum_pred2 / n - (s.sum_pred / n) ** 2
    vg = s.sum_gt2 / n - (s.sum_gt / n) ** 2
    return pd.DataFrame({"mse_mean": g.mse.mean(), "pearson_mean": g.pearson.mean(),
                         "pooled_pearson": cov / np.sqrt(vp * vg), "n_images": g.size()}).reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("per_patch_csv", help="per-patch table of run_validation.py")
    ap.add_argument("out_csv", help="per-marker table to write")
    ap.add_argument("--series", default=None, help="text file to which the summary line is appended")
    args = ap.parse_args()

    d = pd.read_csv(args.per_patch_csv)
    a = aggregate(d)
    a.to_csv(args.out_csv, index=False)
    line = (f"e{d.ckpt_epoch.iloc[0]}: Pearson {a.pearson_mean.mean():.4f}  pooled {a.pooled_pearson.mean():.4f}  "
            f"MSE {a.mse_mean.mean():.5f}  median MSE {a.mse_mean.median():.5f}  "
            f"corr(logsigma,logMSE) {np.corrcoef(d.logsigma, np.log(d.mse + 1e-8))[0, 1]:.3f}")
    if args.series:
        with open(args.series, "a") as f:
            f.write(line + "\n")
    print(line)


if __name__ == "__main__":
    main()
