#!/usr/bin/env python3
"""Rows of tab:clinical and tab:clinical-width from the per-fold results of ``probe.py``.

Per model, endpoint, probe and split seed the macro-F1 is averaged over the ten folds; a seed's value
of the "mean" column is the mean over the seven endpoints, and the table gives the mean over the seeds.
The differences of tab:clinical-width are differences of these means, with the number of seeds in
which the first model is ahead. Nothing is refitted.

    python -m evaluation.clinical.table --config evaluation/clinical/configs/table.yaml
"""
import argparse

import numpy as np
import pandas as pd
import yaml

from evaluation.clinical.config import expand

# Column order of tab:clinical.
ENDPOINTS = [("danenberg", "PAM50"), ("danenberg", "Grade"), ("danenberg", "ERStatus"),
             ("danenberg", "ERBB2_pos"), ("cords", "DX.name"), ("cords", "Grade"), ("cords", "Relapse")]
PROBES = ("scaled", "scaled_pca256", "scaled_pca128")


def per_endpoint(path, model, probes):
    d = pd.read_csv(path)
    d = d[d.model == model]
    if d.empty:
        raise ValueError(f"no rows of {model} in {path}")
    assert d.groupby(["panel", "feature", "variant"]).fold.nunique().eq(10).all(), path
    m = d.groupby(["variant", "panel", "feature"]).f1_macro.mean()
    return {v: np.array([m[v, p, f] for p, f in ENDPOINTS]) for v in probes if v in m.index.get_level_values(0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    with open(a.config) as f:
        cfg = yaml.safe_load(expand(f.read()))
    seeds = cfg.get("seeds", [42, 7, 123])

    res = {r["label"]: {s: per_endpoint(r["results"].format(seed=s), r["model"], PROBES) for s in seeds}
           for r in cfg["rows"]}

    print("tab:clinical (probe scaled, mean over seeds " + ", ".join(map(str, seeds)) + ")")
    print(f"{'':28s} " + " ".join(f"{f[:9]:>9}" for _, f in ENDPOINTS) + "      mean   per seed")
    for lab, r in res.items():
        a7 = np.mean([r[s]["scaled"] for s in seeds], 0)
        print(f"{lab:28s} " + " ".join(f"{x:9.5f}" for x in a7) + f"  {a7.mean():8.5f}   "
              + " ".join(f"{r[s]['scaled'].mean():.4f}" for s in seeds))

    print("\ntab:clinical-width (mean of 7, mean over seeds): " + " / ".join(PROBES))
    M = {}
    for lab, r in res.items():
        M[lab] = {v: np.array([r[s][v].mean() for s in seeds]) for v in PROBES if all(v in r[s] for s in seeds)}
        print(f"{lab:28s} " + "  ".join(f"{M[lab][v].mean():.5f}" for v in M[lab]))
    for x, y in cfg.get("differences", []):
        print(f"{x} - {y}: " + "  ".join(
            f"{(M[x][v] - M[y][v]).mean():+.5f} ({int((M[x][v] > M[y][v]).sum())}/{len(seeds)})"
            for v in M[x] if v in M[y]))


if __name__ == "__main__":
    main()
