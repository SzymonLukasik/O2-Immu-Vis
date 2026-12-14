"""Calibration measures and example reconstructions from the saved leave-one-marker-out maps (CPU only).

Input: the per-pixel maps written by ``evaluation/virtual_staining/run_validation.py --save-maps-path`` for the
SCCHN1 (hn) test set: ``pred_mean``, ``pred_logvar``, ``target`` of shape (5960, 128, 128) = 149 patches x 40
held-out markers, plus ``marker`` and ``image_path`` per row. No model is run.

Output (in ``--out``):
  calibration_summary.csv   one row per model and group (all / marker): ECE, NLL, RMSE, mean sigma, coverage at
                            50 / 68 / 90 / 95 / 99 %, error-uncertainty correlation (pearson_logvar_logmae),
                            AUSE (rmse) and normalised AUSE (group "all" only)
  calibration_curves.csv    long table: model, curve (coverage | sparsification), x, y, y_oracle, y_random
  samples.npz               target and, per model, mean and sigma (float16) of the selected (marker, patch) pairs
  samples_selection.csv     the selected pairs with the per-patch Pearson of the two models compared

Definitions: variance = exp(clip(logvar, LOGVAR_CLIP)) clipped to VAR_CLIP; coverage of the central alpha-interval
on ALPHA_GRID; ECE = mean |coverage - alpha|; NLL of the Gaussian; sparsification with the RMSE as the error
(metrics.metrics_pixel.ause). Every pixel of every reconstruction is used.

Selection of the examples (fixed rule): per marker, gain = mean over patches of the per-patch Pearson of model A
minus model B (from the per-patch tables of run_validation.py). The 3 markers with the largest and the 3 with the
smallest gain are taken; for each, among the patches whose ground-truth sum is at least that marker's median, the
patches at the 25 / 50 / 75 % quantile of the per-patch difference. ``--selection`` reads the pairs from an earlier
run instead (the same examples for maps computed elsewhere).

Usage (from the repository root):

    python -m evaluation.calibration.extract --models o2immuvis_256_e199 --selection SELECTION.csv --out DIR
    python -m evaluation.calibration.extract --models a=/path/a.npz,b=/path/b.npz --a a --b b \\
        --csv-a A_full.csv --csv-b B_full.csv --out DIR

``--models`` takes "name" (file ``<maps>/loo_hn_<name>.npz``) or "name=/path/to/file.npz". The per-patch table of
a model is ``<loo-dir>/loo_hn_<name>/*_full.csv`` unless given with ``--csv-a`` / ``--csv-b``. ``--maps``,
``--loo-dir`` and ``--out`` default to ``$THESIS_RESULTS/loo_maps``, ``$THESIS_RESULTS/virtual_staining`` and
``$THESIS_RESULTS/calibration``.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from evaluation.calibration.metrics.config import ALPHA_GRID, LOGVAR_CLIP, VAR_CLIP, Z_ALPHA_GRID
from evaluation.calibration.metrics.metrics_pixel import ause

REPORT = (0.5, 0.68, 0.9, 0.95, 0.99)


def key(path):
    return os.path.basename(str(path))


def results_default(sub):
    root = os.environ.get("THESIS_RESULTS")
    return os.path.join(root, sub) if root else None


def loo_csv(model, loo_dir, csv):
    f = [csv[model]] if model in csv else glob.glob(os.path.join(loo_dir, f"loo_hn_{model}", "*_full.csv"))
    d = pd.read_csv(f[0])
    d["patch"] = d.image_path.map(key)
    return d


def select(a, b, loo_dir, csv):
    da, db = loo_csv(a, loo_dir, csv), loo_csv(b, loo_dir, csv)
    m = da.merge(db, on=["patch", "marker"], suffixes=("_a", "_b"))
    m["diff"] = m.pearson_a - m.pearson_b
    gain = m.groupby("marker")["diff"].mean().sort_values()
    markers = list(gain.index[-3:][::-1]) + list(gain.index[:3])
    rows = []
    for mk in markers:
        g = m[m.marker == mk]
        g = g[g.sum_gt_a >= g.sum_gt_a.median()].sort_values("diff").reset_index(drop=True)
        for q in (0.25, 0.5, 0.75):
            r = g.iloc[int(round(q * (len(g) - 1)))]
            rows.append({"marker": mk, "marker_gain": gain[mk], "quantile": q, "patch": r.patch,
                         "pearson_a": r.pearson_a, "pearson_b": r.pearson_b, "model_a": a, "model_b": b})
    return pd.DataFrame(rows)


def metrics(sigma, abs_r, with_ause=True):
    var = sigma.astype(np.float64) ** 2
    r = abs_r.astype(np.float64)
    z = np.sort((r / sigma).ravel())
    cov = np.searchsorted(z, Z_ALPHA_GRID, side="right") / z.size
    out = {"n_pixels": int(z.size), "ece": float(np.mean(np.abs(cov - ALPHA_GRID))),
           "nll": float(np.mean(0.5 * (np.log(2 * np.pi * var) + r * r / var))),
           "rmse": float(np.sqrt(np.mean(r * r))), "mean_sigma": float(sigma.mean())}
    for p in REPORT:
        out[f"coverage_{p:.2f}"] = float(cov[np.argmin(np.abs(ALPHA_GRID - p))])
    if sigma.ndim == 3 and len(sigma) > 2:
        # Error-uncertainty correlation: one point per patch-channel reconstruction, log of the mean predicted
        # variance against log of the mean absolute error.
        lv, le = np.log(var.mean(axis=(1, 2))), np.log(np.maximum(r.mean(axis=(1, 2)), 1e-30))
        out["pearson_logvar_logmae"] = float(np.corrcoef(lv, le)[0, 1])
    curves = [("coverage", ALPHA_GRID, cov, None, None)]
    if with_ause:
        s = ause(sigma, abs_r, metric="rmse")
        out.update(ause=s["ause"], ause_normalised=s["ause_normalised"])
        curves.append(("sparsification", s["fractions"], s["err_sigma"], s["err_oracle"], s["err_random"]))
    return out, curves


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="comma-separated: name or name=/path/to/maps.npz")
    ap.add_argument("--a", default=None, help="model A of the selection rule (not needed with --selection)")
    ap.add_argument("--b", default=None, help="model B of the selection rule (not needed with --selection)")
    ap.add_argument("--maps", default=results_default("loo_maps"), help="directory of loo_hn_<name>.npz")
    ap.add_argument("--loo-dir", default=results_default("virtual_staining"),
                    help="directory of the per-patch tables loo_hn_<name>/*_full.csv")
    ap.add_argument("--out", default=results_default("calibration"))
    ap.add_argument("--selection", default=None, help="samples_selection.csv of an earlier run")
    ap.add_argument("--csv-a", default=None, help="per-patch table (*_full.csv) of model A, by path")
    ap.add_argument("--csv-b", default=None, help="the same for model B")
    args = ap.parse_args()
    if args.out is None:
        ap.error("--out is required when THESIS_RESULTS is not set")
    if args.selection is None and (args.a is None or args.b is None):
        ap.error("--a and --b are required without --selection")
    csv = {m: c for m, c in ((args.a, args.csv_a), (args.b, args.csv_b)) if c}
    os.makedirs(args.out, exist_ok=True)

    sel = pd.read_csv(args.selection) if args.selection else select(args.a, args.b, args.loo_dir, csv)
    sel.to_csv(os.path.join(args.out, "samples_selection.csv"), index=False)
    print(sel.to_string(), flush=True)

    summary, curve_rows, samples = [], [], {}
    for model in args.models.split(","):
        model, _, path = model.partition("=")
        path = path or os.path.join(args.maps, f"loo_hn_{model}.npz")
        if not os.path.exists(path):
            print(f"missing: {path}", flush=True)
            continue
        z = np.load(path, allow_pickle=True)
        mean, logvar, target = z["pred_mean"], z["pred_logvar"], z["target"]
        marker = z["marker"].astype(str)
        patch = np.array([key(p) for p in z["image_path"]])
        sigma = np.sqrt(np.clip(np.exp(np.clip(logvar, *LOGVAR_CLIP)), *VAR_CLIP)).astype(np.float32)
        abs_r = np.abs(target - mean)
        print(f"{model}: {mean.shape}, {len(set(patch))} patches, {len(set(marker))} markers", flush=True)

        m, curves = metrics(sigma, abs_r)
        summary.append({"model": model, "group": "all", **m})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}, flush=True)
        for name, x, y, yo, yr in curves:
            for i in range(len(x)):
                curve_rows.append({"model": model, "curve": name, "x": x[i], "y": y[i],
                                   "y_oracle": None if yo is None else yo[i],
                                   "y_random": None if yr is None else yr[i]})
        for mk in sorted(set(marker)):
            i = marker == mk
            mm, _ = metrics(sigma[i], abs_r[i], with_ause=False)
            summary.append({"model": model, "group": mk, **mm})

        for j, r in sel.iterrows():
            i = np.where((marker == r.marker) & (patch == r.patch))[0]
            if len(i) != 1:
                print(f"  {model}: {r.marker} / {r.patch}: {len(i)} rows", flush=True)
                continue
            samples[f"{model}__mean__{j}"] = mean[i[0]].astype(np.float16)
            samples[f"{model}__sigma__{j}"] = sigma[i[0]].astype(np.float16)
            samples.setdefault(f"target__{j}", target[i[0]].astype(np.float16))
        del z, mean, logvar, target, sigma, abs_r

    pd.DataFrame(summary).to_csv(os.path.join(args.out, "calibration_summary.csv"), index=False)
    pd.DataFrame(curve_rows).to_csv(os.path.join(args.out, "calibration_curves.csv"), index=False)
    np.savez_compressed(os.path.join(args.out, "samples.npz"), **samples)
    print("written:", args.out, flush=True)


if __name__ == "__main__":
    main()
