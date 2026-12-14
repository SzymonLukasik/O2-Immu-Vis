#!/usr/bin/env python3
"""Changed clinical predictions under the D4 transforms of the test images (clinical column of tab:invariance).

Input: per-view embeddings, one directory ``<path>/T_<view>`` per view, of every model of the config
(``views.py`` for the in-house and the published models, ``split_views.py`` for VirTues,
``tta_views.py`` for ImmuVis-768 + TTA). Data preparation as in ``evaluation.clinical.probe`` (same
loader, label join and rare-class filtering), but the outer split is grouped by patient:
``StratifiedGroupKFold(10, shuffle=True, random_state=seed)``, split seeds 42 / 7 / 123. In each fold the
probe ``scaled`` (StandardScaler -> LogisticRegression, C = 1) is fitted on the training images in the
identity view only; every held-out image is then predicted in each view.

Writes one file of predictions per model, endpoint and seed,
``<out>/preds_<model name>_<panel>_<feature>_scaled_s<seed>.csv.gz`` (image, patient, fold, view, label,
prediction, class probabilities), and prints the share of changed predictions (``summary.py``).

    python -m evaluation.invariance.clinical.evaluate --config evaluation/invariance/clinical/configs/evaluate.yaml \
        --models rot-vanilla768-e199 --out <dir>
"""
import argparse
import copy
import os

import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold

from loaders import get_loader

from evaluation.clinical.config import load_evaluation_config
from evaluation.clinical.embed import D4
from evaluation.clinical.probe import build, endpoint_labels
from evaluation.invariance.clinical.summary import summarise

N_FOLDS = 10
VARIANT = "scaled"
# Patient key of each cohort in the clinical table.
PATIENT_KEY = {"danenberg": "metabric_id", "cords": "Patient_ID"}


def patient_map(panel_clinical, panel):
    """Patient per image, indexed like the image embeddings (file name with extension .tiff)."""
    sub = panel_clinical[panel_clinical["feature"] == PATIENT_KEY[panel]]
    s = sub.groupby("img_path")["feature_value"].first()
    s.index = [str(i).split("/")[-1].split(".")[0] + ".tiff" for i in s.index]
    return s[~s.index.duplicated()]


def load_views(cfg, model_cfg, panel, views):
    load = get_loader(model_cfg.format)
    out = {}
    for T in views:
        m = copy.deepcopy(model_cfg)
        m.path = os.path.join(model_cfg.path, f"T_{T}")
        out[T] = load(cfg, m, panel)
    idx = out["identity"].index
    for T in views:
        assert set(out[T].index) == set(idx), (model_cfg.name, panel, T, len(out[T]), len(idx))
        out[T] = out[T].loc[idx]
    return out


def predict_views(Xs, y, g, seed, prefix, views):
    cols = [c for c in Xs["identity"].columns if c.startswith(prefix)]
    outer = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    recs = []
    for fold, (tr, te) in enumerate(outer.split(Xs["identity"][cols], y, groups=g)):
        pipe = build(VARIANT, seed).fit(Xs["identity"][cols].iloc[tr], y.iloc[tr])
        for T in views:
            P = pipe.predict_proba(Xs[T][cols].iloc[te])
            for k, i in enumerate(te):
                recs.append({"img": y.index[i], "patient": g.iloc[i], "fold": fold, "T": T,
                             "y": y.iloc[i], "pred": pipe.classes_[P[k].argmax()],
                             **{f"p_{c}": P[k, j] for j, c in enumerate(pipe.classes_)}})
    return pd.DataFrame(recs)


def one(cfg_path, model_name, panel, feature, seed, views, out):
    cfg = load_evaluation_config(cfg_path)
    model_cfg = next(m for m in cfg.models if m.name == model_name)
    clinical = pd.read_csv(cfg.clinical_data.path, low_memory=False)
    pc = clinical[clinical["dataset"] == panel]
    groups = patient_map(pc, panel)
    fdf = endpoint_labels(pc, feature)
    Xs = load_views(cfg, model_cfg, panel, views)
    common = fdf.index.intersection(Xs["identity"].index)
    y = fdf.loc[common, "feature_value"]
    g = groups.reindex(common)
    keep = y.notna() & g.notna()
    y, g = y[keep], g[keep]
    freq = y.value_counts(normalize=True)
    keep = y.isin(freq[freq >= cfg.preprocessing.rare_class_threshold].index)
    y, g = y[keep].astype(str), g[keep]
    Xs = {T: X.loc[y.index] for T, X in Xs.items()}
    df = predict_views(Xs, y, g, seed, cfg.preprocessing.feature_prefix, views)
    df.to_csv(os.path.join(out, f"preds_{model_name}_{panel}_{feature}_{VARIANT}_s{seed}.csv.gz"), index=False)
    s = summarise(df)
    print(f"{model_name} {panel:9s} {feature:12s} s{seed}: rot90 {s['rot90']:.4f} "
          f"({s['n_rot90']} of {s['n_img']}), f1 identity {s['f1_identity']:.3f}", flush=True)
    return {"model": model_name, "panel": panel, "feature": feature, "seed": seed, **s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", nargs="+", default=None, help="model names of the config (default: all)")
    ap.add_argument("--views", nargs="+", default=list(D4),
                    help="views to predict (identity first); a model with fewer stored views needs this")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 123])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.views[0] != "identity" or set(args.views) - set(D4):
        raise ValueError(f"views must start with identity and be among {list(D4)}")
    cfg = load_evaluation_config(args.config)
    names = args.models or [m.name for m in cfg.models]
    os.makedirs(args.out, exist_ok=True)
    tasks = [(args.config, n, p, f, s, args.views, args.out) for n in names for p in cfg.datasets
             for f in cfg.datasets[p].features for s in args.seeds]
    res = pd.DataFrame(Parallel(n_jobs=args.jobs)(delayed(one)(*t) for t in tasks))
    res.to_csv(os.path.join(args.out, f"summary_{'_'.join(names)}.csv"), index=False)
    print(f"\nwritten to {args.out}; shares per endpoint and model: python -m "
          f"evaluation.invariance.clinical.summary --eval-dir {args.out} --models {' '.join(names)}")


if __name__ == "__main__":
    main()
