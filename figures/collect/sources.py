"""Where the cell-typing and clinical results are stored, and the loaders of the collectors.

Layout (defaults; every directory can be given on the command line):
  $THESIS_RESULTS/celltyping/<cohort>/crossval/crossval_<run>.npy   one file per probe run, written by
        evaluation/celltyping/probe.py: dict with "macro_f1" per fold, "n_cells",
        "class_names" and "f1_per_class_multiclass" (folds x classes)
  $THESIS_RESULTS/clinical/probe/<model>/s<seed>/clinical_cv_results.csv   written by evaluation/clinical/probe.py
        (image-level 10-fold; variant "scaled" = the linear probe with C = 1)
  $THESIS_RESULTS/clinical/<run>_regul/clinical_cv_results.csv       the layout of the stored thesis results (one
        directory per model group and split seed); read when the layout above is absent
"""
import os

import pandas as pd

COHORTS = ("nsclc2", "cords", "danenberg")      # nsclc2 = IMMUcan Phenotyping
SEEDS = (42, 7, 123)                            # split seeds of the clinical probe

# the 7 clinical endpoints, "<cohort>|<feature>"
T12 = ["cords|DX.name", "cords|Relapse", "cords|Grade", "danenberg|ERStatus", "danenberg|ERBB2_pos",
       "danenberg|Grade", "danenberg|PAM50"]

# model family (the name used by the figures), model name in clinical_cv_results.csv, result directory per split seed
# in the stored layout; PROBE_DIR: the directory of evaluation/clinical/probe.py per family
CL_M = [("v3_256", "equiv-v3-f256-e199", "f256_e199_s{s}"),
        ("van768", "vanilla-768-pxshuf-e199", "van768_e199_s{s}"),
        ("v3_512", "equiv-v3-int64-e199", "final512_e199_s{s}"),
        ("van1536", "vanilla-1536-pxshuf-e199", "final512_e199_s{s}")]
PROBE_DIR = {"v3_256": "o2immuvis_256", "van768": "immuvis_768", "v3_512": "o2immuvis_512", "van1536": "immuvis_1536"}

# The paper's best published values (arXiv:2602.04585v2): cell typing per cohort (Table 3) and the clinical mean of 7
# endpoints (Table 4), with the model that reaches them.
PAPER_BEST_CT = {"nsclc2": (0.790, "ImmuVis Conv"), "cords": (0.751, "ImmuViT"), "danenberg": (0.592, "ImmuVis Conv / ViT")}
PAPER_BEST_CL = (0.641, "ImmuSwin")


def results_root(*parts):
    root = os.environ.get("THESIS_RESULTS")
    return os.path.join(root, *parts) if root else None


def load_clinical(clinical_dir, pat, name, suf, family=None):
    """Rows of one model in the clinical_cv_results.csv of every split seed, with a column "endpoint".

    Reads the layout of evaluation/clinical/probe.py when it exists for the family, else the stored layout."""
    probe = f"{clinical_dir}/probe/{PROBE_DIR[family]}/s{{s}}" if family in PROBE_DIR else None
    if probe and any(os.path.exists(f"{probe.format(s=s)}/clinical_cv_results.csv") for s in SEEDS):
        paths = [(s, f"{probe.format(s=s)}/clinical_cv_results.csv") for s in SEEDS]
    else:
        paths = [(s, f"{clinical_dir}/{pat.format(s=s)}{suf}/clinical_cv_results.csv") for s in SEEDS]
    fr = [pd.read_csv(p).assign(seed=s) for s, p in paths if os.path.exists(p)]
    if not fr:
        return None
    d = pd.concat(fr)
    d = d[d.model == name].copy()
    d["endpoint"] = d.panel + "|" + d.feature
    return d
