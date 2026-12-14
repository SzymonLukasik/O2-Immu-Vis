"""Collect the per-endpoint results of the clinical linear probe into clinical_endpoints.csv.

One row per model family, split seed, fold and endpoint of clinical_cv_results.csv, for the linear probe on the
paper's protocol (image-level 10-fold, C = 1: variant "scaled"); columns "family" and "protocol" ("img") are added in
front. figures/results.py (fig-clinical-scores) averages the folds of each seed.

    python -m figures.collect.clinical_endpoints_dump [--clinical-dir DIR] [--out-dir DIR]

Default directories: $THESIS_RESULTS/clinical and $THESIS_RESULTS/collected (see sources.py).
"""
import argparse
import os

import pandas as pd

from figures.collect import sources as S


def collect(clinical_dir):
    rows = []
    for fam, name, pat in S.CL_M:
        d = S.load_clinical(clinical_dir, pat, name, "_regul", family=fam)
        if d is None:
            print("missing", fam, "img")
            continue
        x = d[(d.variant == "scaled") & d.endpoint.isin(S.T12)].copy()
        x.insert(0, "protocol", "img")
        x.insert(0, "family", fam)
        rows.append(x)
        print(fam, "img", len(x), "rows,", x.endpoint.nunique(), "endpoints, seeds", sorted(x.seed.unique()))
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clinical-dir", default=S.results_root("clinical"), help="default: $THESIS_RESULTS/clinical")
    ap.add_argument("--out-dir", default=S.results_root("collected"), help="default: $THESIS_RESULTS/collected")
    a = ap.parse_args()
    if not a.clinical_dir or not a.out_dir:
        raise SystemExit("give --clinical-dir and --out-dir, or set THESIS_RESULTS")
    out = collect(a.clinical_dir)
    print(list(out.columns))
    os.makedirs(a.out_dir, exist_ok=True)
    dst = os.path.join(a.out_dir, "clinical_endpoints.csv")
    out.to_csv(dst, index=False)
    print("wrote", dst, len(out))


if __name__ == "__main__":
    main()
