"""Collect the cell-typing results behind the figures into results_data.json and perclass_data.json.

  results_data.json   "celltyping": cohort -> run name -> macro-F1 per fold (every crossval_*.npy of the cohort)
                      "celltyping_cells": cohort -> run name -> number of cells probed (figures/results.py reports
                      runs of one cohort that were probed on fewer cells than the others)
                      "paper_best_ct", "paper_best_cl": the paper's best published values
  perclass_data.json  cohort -> {"classes": class names, "runs": run name -> F1 per fold and class}

    python -m figures.collect.results_dump [--celltyping-dir COHORT=DIR ...] [--out-dir DIR]

Default directories: $THESIS_RESULTS/celltyping/<cohort> and $THESIS_RESULTS/collected (see sources.py).
"""
import argparse
import glob
import json
import os

import numpy as np

from figures.collect import sources as S


def collect(cohort_dirs):
    out = {"celltyping": {}, "celltyping_cells": {}}
    perclass = {}
    for coh, base in cohort_dirs.items():
        runs, cells = {}, {}
        perclass[coh] = {"classes": None, "runs": {}}
        for p in sorted(glob.glob(f"{base}/crossval/crossval_*.npy")):
            name = os.path.basename(p)[len("crossval_"):-len(".npy")]
            try:
                d = np.load(p, allow_pickle=True).item()
                runs[name] = [float(v) for v in np.asarray(d["macro_f1"], float)]
                if d.get("n_cells") is not None:
                    cells[name] = int(d["n_cells"])
                if d.get("f1_per_class_multiclass") is not None and d.get("class_names") is not None:
                    names = [str(x) for x in d["class_names"]]
                    f = np.asarray(d["f1_per_class_multiclass"], float)
                    if perclass[coh]["classes"] is None:
                        perclass[coh]["classes"] = names
                    if names == perclass[coh]["classes"] and f.ndim == 2 and f.shape[1] == len(names):
                        perclass[coh]["runs"][name] = f.round(5).tolist()
                    else:
                        print("per-class skipped (other classes or shape)", coh, name, f.shape)
            except Exception as e:  # a file of another kind in the folder
                print("skipped", p, repr(e))
        out["celltyping"][coh] = runs
        out["celltyping_cells"][coh] = cells
        full = max(cells.values(), default=0)
        print(coh, len(runs), "runs;", full, "cells;", "ON FEWER CELLS:",
              {k: v for k, v in cells.items() if v < full} or "none")
    out["paper_best_ct"] = {k: list(v) for k, v in S.PAPER_BEST_CT.items()}
    out["paper_best_cl"] = list(S.PAPER_BEST_CL)
    return out, perclass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--celltyping-dir", nargs="*", default=[], metavar="COHORT=DIR",
                    help="result directory of a cohort (default: $THESIS_RESULTS/celltyping/<cohort>)")
    ap.add_argument("--out-dir", default=S.results_root("collected"), help="default: $THESIS_RESULTS/collected")
    a = ap.parse_args()
    dirs = {c: S.results_root("celltyping", c) for c in S.COHORTS}
    dirs.update(dict(x.split("=", 1) for x in a.celltyping_dir))
    if not a.out_dir or not all(dirs.values()):
        raise SystemExit("give --out-dir and --celltyping-dir for every cohort, or set THESIS_RESULTS")
    out, perclass = collect(dirs)
    os.makedirs(a.out_dir, exist_ok=True)
    dst = os.path.join(a.out_dir, "results_data.json")
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", dst)
    dst = os.path.join(a.out_dir, "perclass_data.json")
    with open(dst, "w") as f:
        json.dump(perclass, f)
    print("wrote", dst, {c: len(v["runs"]) for c, v in perclass.items()})


if __name__ == "__main__":
    main()
