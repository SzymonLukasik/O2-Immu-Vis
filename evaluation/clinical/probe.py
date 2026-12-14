#!/usr/bin/env python3
"""Stage 2 of the clinical evaluation: linear probe on image embeddings, image-level 10-fold CV.

The patch embeddings are averaged to one vector per image by the upstream loader (mean over the
latent grid, then over the patches of the image). Labels come from the clinical table; images
without a label are dropped, and classes below ``rare_class_threshold`` (5 %) of an endpoint's images
are removed. Outer split: ``StratifiedKFold(n_folds, shuffle=True, random_state=seed)`` over images.
Probes:

  scaled          StandardScaler -> LogisticRegression(C = 1, max_iter = 1000)   (tab:clinical)
  scaled_pca<k>   StandardScaler -> PCA(k), fitted on the training fold -> the same LogisticRegression
                  (tab:clinical-width, k = 256 and 128)

Writes ``<output_dir>/s<seed>/clinical_cv_results.csv`` (one row per model, endpoint, probe and
fold: accuracy, macro-F1) and ``clinical_summary.csv`` (macro-F1 averaged over the folds, and the
mean over the seven endpoints of the paper).

    python -m evaluation.clinical.probe --config evaluation/clinical/configs/probe/o2immuvis_256.yaml \
        --seed 42 --variants scaled scaled_pca256 scaled_pca128
"""
import argparse
import os

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from loaders import get_loader

from evaluation.clinical.config import load_evaluation_config

# The seven endpoints of the paper's clinical table (the configs also hold danenberg DeathBreast).
SEVEN_ENDPOINTS = {("danenberg", "PAM50"), ("danenberg", "Grade"), ("danenberg", "ERStatus"),
                   ("danenberg", "ERBB2_pos"), ("cords", "DX.name"), ("cords", "Relapse"),
                   ("cords", "Grade")}


def build(variant, seed):
    clf = LogisticRegression(max_iter=1000, random_state=seed, C=1.0)
    if variant == "scaled":
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    if variant.startswith("scaled_pca"):
        k = int(variant[len("scaled_pca"):])
        return Pipeline([("scaler", StandardScaler()),
                         ("pca", PCA(k, svd_solver="randomized", random_state=seed)),
                         ("clf", clf)])
    raise ValueError(f"unknown probe {variant!r}")


def endpoint_labels(panel_clinical, feature):
    """Label per image of one endpoint, indexed by the image file name with extension .tiff."""
    fc = panel_clinical[panel_clinical["feature"] == feature]
    fdf = fc.groupby("img_path")["feature_value"].first().to_frame()
    fdf.index = [str(i).split("/")[-1].split(".")[0] + ".tiff" for i in fdf.index]
    return fdf[~fdf.index.duplicated()]


def run(img_df, feat_df, prefix, variant, n_folds, rare, seed):
    common = feat_df.index.intersection(img_df.index)
    if len(common) == 0:
        raise ValueError("no overlap between embeddings and clinical labels")
    y = feat_df.loc[common, "feature_value"]
    cols = [c for c in img_df.columns if c.startswith(prefix)]
    X = img_df.loc[common, cols]
    keep = y.notna()
    X, y = X.loc[keep], y.loc[keep]
    freq = y.value_counts(normalize=True)
    keep = y.isin(freq[freq >= rare].index)
    X, y = X.loc[keep], y.loc[keep].astype("category")
    if y.nunique() < 2:
        raise ValueError("fewer than 2 classes after rare-class filtering")

    outer = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    rows = []
    for fold, (tr, te) in enumerate(outer.split(X, y), start=1):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        pipe = build(variant, seed)
        if variant.startswith("scaled_pca") and int(variant[len("scaled_pca"):]) > min(Xtr.shape):
            raise ValueError(f"PCA {variant[len('scaled_pca'):]} > min(n_train, p)={min(Xtr.shape)}")
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(X.iloc[te])
        rows.append({"fold": fold, "n_test": len(te),
                     "accuracy": accuracy_score(y.iloc[te], pred),
                     "f1_macro": f1_score(y.iloc[te], pred, average="macro")})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variants", nargs="+", default=["scaled", "scaled_pca128", "scaled_pca256"])
    ap.add_argument("--seed", type=int, default=None,
                    help="split seed (default: cross_validation.seed of the config)")
    ap.add_argument("--out", default=None, help="output directory (default: output_dir of the config)")
    args = ap.parse_args()

    cfg = load_evaluation_config(args.config)
    seed = cfg.cross_validation.seed if args.seed is None else args.seed
    rare = cfg.preprocessing.rare_class_threshold
    prefix = cfg.preprocessing.feature_prefix
    clinical = pd.read_csv(cfg.clinical_data.path, low_memory=False)
    rows = []
    for model_cfg in cfg.models:
        print(f"\nModel: {model_cfg.name}, split seed {seed}")
        load = get_loader(model_cfg.format)
        for panel in model_cfg.panels:
            img_df = load(cfg, model_cfg, panel)
            pc = clinical[clinical["dataset"] == panel]
            for feature in cfg.datasets[panel].features:
                fdf = endpoint_labels(pc, feature)
                for v in args.variants:
                    try:
                        r = run(img_df, fdf, prefix, v, cfg.cross_validation.n_folds, rare, seed)
                    except Exception as e:
                        print(f"    skip {panel}/{feature}/{v}: {e}")
                        continue
                    print(f"    {panel:9s} {feature:10s} {v:14s} f1={r.f1_macro.mean():.4f}", flush=True)
                    for _, x in r.iterrows():
                        rows.append({"model": model_cfg.name, "panel": panel, "feature": feature,
                                     "variant": v, **x.to_dict()})

    df = pd.DataFrame(rows)
    out = os.path.join(args.out or str(cfg.output_dir), f"s{seed}")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "clinical_cv_results.csv"), index=False)
    m = df.groupby(["model", "variant", "panel", "feature"])["f1_macro"].mean().reset_index()
    m = m[[(p, f) in SEVEN_ENDPOINTS for p, f in zip(m.panel, m.feature)]]
    piv = m.pivot_table(index=["model", "variant"], columns=["panel", "feature"], values="f1_macro")
    piv["Mean7"] = piv.mean(axis=1)
    print("\nMean macro-F1 over the seven endpoints:")
    print(piv.to_string(float_format=lambda v: f"{v:.4f}"))
    piv.to_csv(os.path.join(out, "clinical_summary.csv"))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
