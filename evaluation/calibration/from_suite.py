"""Tables of the pixel-level calibration suite -> the two tables written by extract.py.

    python -m evaluation.calibration.from_suite DIR MODEL

DIR holds global_metrics.csv, ause.csv, coverage_curves.csv and sparsification_curves.csv of one model, as the
calibration suite writes them. Written into DIR: calibration_summary.csv and calibration_curves.csv in the format
of extract.py, with MODEL as the model name.

The definitions are those of extract.py. One difference: the suite draws the sparsification curve and the AUSE on
a pool of pixels (at most 2000 per patch and channel, 11.92 M pixels for the SCCHN1 test set), extract.py on all
97.6 M. For O2-ImmuVis-512 at epoch 199, which has both, the AUSE is .011869 on the pool against .011847 on all
pixels and the curves agree within 1.6 %; coverage, ECE and NLL are over all pixels in both and agree to 3e-8.
"""
import os
import sys

import pandas as pd


def main(d, model):
    g = pd.read_csv(os.path.join(d, "global_metrics.csv"))
    a = pd.read_csv(os.path.join(d, "ause.csv"))
    a = a[a.metric == "rmse"].set_index(["group_type", "group_value"])
    rows = []
    for x in g[g.group_type.isin(["global", "per_marker"])].itertuples():
        au = a.loc[(x.group_type, x.group_value)] if (x.group_type, x.group_value) in a.index else None
        # itertuples renames the columns coverage_at_0.50, ... (not identifiers) to their positions _<index + 1>
        rows.append({"model": model, "group": x.group_value, "n_pixels": x.n_pixels, "ece": x.ece_reg, "nll": x.mean_nll,
                     "rmse": x.rmse, "mean_sigma": x.sharpness_mean_sigma,
                     **{f"coverage_{q}": getattr(x, f"_{g.columns.get_loc(f'coverage_at_{q}') + 1}")
                        for q in ("0.50", "0.68", "0.90", "0.95", "0.99")},
                     "ause": None if au is None else au.ause, "ause_normalised": None if au is None else au.ause_normalised,
                     "pearson_logvar_logmae": x.pearson_logvar_logmae, "ause_pool_pixels": None if au is None else au.n_pixels})
    pd.DataFrame(rows).to_csv(os.path.join(d, "calibration_summary.csv"), index=False)

    c = pd.read_csv(os.path.join(d, "coverage_curves.csv"))
    c = c[c.group_type == "global"]
    s = pd.read_csv(os.path.join(d, "sparsification_curves.csv"))
    s = s[(s.group_type == "global") & (s.metric == "rmse")]
    cur = pd.concat([
        pd.DataFrame({"model": model, "curve": "coverage", "x": c.alpha.values, "y": c.empirical_coverage.values}),
        pd.DataFrame({"model": model, "curve": "sparsification", "x": s.fraction.values, "y": s.err_sigma.values,
                      "y_oracle": s.err_oracle.values, "y_random": s.err_random.values})])
    cur.to_csv(os.path.join(d, "calibration_curves.csv"), index=False)
    print(pd.DataFrame(rows).iloc[0].to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
