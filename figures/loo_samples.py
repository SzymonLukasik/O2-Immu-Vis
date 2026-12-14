"""Figures from the saved leave-one-marker-out maps of the held-out SCCHN1 (hn) panel; no model is run.

fig-calibration                    (a) empirical minus nominal coverage of the central interval of the predicted
                                   Gaussian, against the nominal coverage (0 = calibrated; above 0 the intervals are
                                   too wide); (b) sparsification error: RMSE of the pixels kept after the most
                                   uncertain fraction is removed, minus the same with the pixels ordered by their true
                                   error (oracle). Prints the numbers of tab:calibration.
fig-calibration-examples           ground truth, predicted mean, |error| and predicted sigma of O2-ImmuVis-512 for six
                                   reconstructions
fig-loo-qualitative                ~30 M pair: one row per marker (the two with the largest and the two with the
                                   smallest gain of O2-ImmuVis-256 over ImmuVis-768, the patch at the median of the
                                   per-patch difference): ground truth, the predictions and their absolute errors
fig-loo-qualitative-128m           the same rule for O2-ImmuVis-512 against ImmuVis-1536, with the four-block run
fig-loo-qualitative-selected       examples of a shortlist picked by eye (four-block run against ImmuVis-1536)
fig-loo-qualitative-selected-more  the other examples of the shortlist

Inputs (directories written by evaluation/calibration/extract.py from the maps that
evaluation/virtual_staining/run_validation.py --save-maps-path stores; each holds samples.npz,
samples_selection.csv, calibration_curves.csv, calibration_summary.csv):
  --samples-256    O2-ImmuVis-256 at e199 (maps f256_e199)
  --samples-final  final checkpoints of the other models (V3_e199, van768pxshuf_e199, van1536pxshuf_e199, ...),
                   the 18 pairs of fig-loo-qualitative
  --samples-picks  the selection of selection_e199.csv (sets rule128m and shortlist), models at e199 including the
                   four-block run V3ma4_e199
  --suite          calibration suite of the four-block run at e199: calibration_curves.csv and
                   calibration_summary.csv (converted by evaluation/calibration/from_suite.py) and
                   compare_summary.csv of the suite's comparison table
  --per-patch-256, --per-patch-768
                   per-patch tables (*_full.csv of run_validation.py) of O2-ImmuVis-256 and ImmuVis-768 at e199, for
                   the per-marker gains of fig-loo-qualitative

    python -m figures.loo_samples --out DIR [--only calibration qualitative ...]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import inputs, style
from figures.common.style import FULL as W
from figures.common.theme import GRID, INK, INK2, colour, label

# theme key -> (name of the maps, line style, legend label); all at epoch 199. The base models are the pixel-shuffle
# ones (the models of the downstream tasks).
CAL = [("o2immuvis_256", "f256_e199", "-", "{}"), ("immuvis_768", "van768pxshuf_e199", "-", "{}"),
       ("o2immuvis_512", "V3_e199", "-", "{}"), ("o2immuvis_512", "V3ma4_e199", "-.", "{}, 4 stem blocks"),
       ("immuvis_1536", "van1536pxshuf_e199", "-", "{}")]
# qualitative figures: (theme key, name of the maps, column title); the first model is B, the second A (gain = A - B)
PAIR30 = [("immuvis_768", "van768pxshuf_e199", None), ("o2immuvis_256", "f256_e199", None)]
PAIR128 = [("immuvis_1536", "van1536pxshuf_e199", None), ("o2immuvis_512", "V3_e199", None),
           ("o2immuvis_512", "V3ma4_e199", "{}, 4 blocks")]
# columns of the selected examples, in the order of fig-loo-qualitative-128m. The one-block model took no part in the
# choice of the examples, which was made between the four-block run and ImmuVis-1536.
SELECTED_MODELS = [("immuvis_1536", "van1536pxshuf_e199", None), ("o2immuvis_512", "V3_e199", "{}, 1 block"),
                   ("o2immuvis_512", "V3ma4_e199", "{}, 4 blocks")]
ROWS = [0, 1, -1, -2]          # markers by gain: largest, second largest, smallest, second smallest
QUANTILE = 0.5

# Shortlist of 20 (marker, patch) pairs picked by eye from 40 rule-based candidates (four-block run against
# ImmuVis-1536 at e199), in two groups. fig-loo-qualitative-selected: per group the four pairs with the largest gain
# in per-patch Pearson, one per marker; fig-loo-qualitative-selected-more: the other twelve, each group by falling gain.
SHORTLIST_A = [("CD15", 3135), ("TCF7", 3487), ("CD303", 3214), ("PDL1", 3401)]     # base adds diffuse signal
SHORTLIST_B = [("Ecad", 3560), ("SMA", 3161), ("Ido1", 3161), ("HLADR", 3273)]      # base misses or blurs structure
SHORTLIST_A_MORE = [("TCF7", 3393), ("CD33", 3596), ("CD40", 3160)]
SHORTLIST_B_MORE = [("CD20", 3093), ("PDGFRb", 3079), ("Ki67", 3473), ("Ki67", 3738), ("HLADR", 3251), ("SMA", 3537),
                    ("PD1", 3275), ("Ecad", 3334), ("CD8a", 3492)]


def save(fig, name, args):
    style.save(fig, name, args, dpi=220, png_first=True)


def calibration(args):
    """fig-calibration and the numbers of tab:calibration. Sources: the extract of O2-ImmuVis-256 (--samples-256), the
    extract of the final checkpoints of the other models (--samples-final), and the tables of the calibration suite
    for the four-block run at e199 (--suite; its sparsification curve is drawn on a pool of 11.92 M pixels, the
    others on all 97.6 M)."""
    dirs = (args.samples_256, args.samples_final, args.suite)
    cur = pd.concat([pd.read_csv(os.path.join(d, "calibration_curves.csv")) for d in dirs])
    summ = pd.concat([pd.read_csv(os.path.join(d, "calibration_summary.csv")) for d in dirs])
    summ = summ[summ.group == "all"].set_index("model")
    assert not summ.index.duplicated().any()
    # error-uncertainty correlation of the suite (Pearson of log mean variance and log MAE over the 5,960
    # patch-channel reconstructions) for the models of its comparison table; the extract tables do not have it
    cmp_ = pd.read_csv(os.path.join(args.suite, "compare_summary.csv")).set_index("metric")
    for col, name in (("O2-ImmuVis-512 1-block e199", "V3_e199"), ("ImmuVis-1536 pxshuf e199 (base)", "van1536pxshuf_e199")):
        assert abs(cmp_.loc["ece_reg", col] - summ.loc[name, "ece"]) < 1e-6      # same maps in both sources
        summ.loc[name, "pearson_logvar_logmae"] = cmp_.loc["pearson_logvar_logmae", col]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.15), constrained_layout=True)
    handles = []
    for key, name, ls, lab in CAL:
        c = cur[(cur.model == name) & (cur.curve == "coverage")]
        a.plot(100 * c.x, 100 * (c.y - c.x), color=colour(key), lw=1.4, ls=ls)
        s = cur[(cur.model == name) & (cur.curve == "sparsification")]
        b.plot(100 * s.x, s.y - s.y_oracle, color=colour(key), lw=1.4, ls=ls)
        handles.append(Line2D([], [], color=colour(key), lw=1.4, ls=ls, label=lab.format(label(key))))
    a.axhline(0, color=INK2, lw=0.8, ls="--")
    a.text(2, 0.15, "calibrated", color=INK2, fontsize=7, va="bottom")
    a.set_xlabel("nominal coverage of the interval (%)")
    a.set_ylabel("empirical $-$ nominal coverage (pp)")
    a.set_xlim(0, 100)
    b.set_xlabel("most uncertain pixels removed (%)")
    b.set_ylabel("sparsification error (RMSE)")
    b.set_xlim(0, 100)
    b.set_ylim(0, None)
    for ax, t in ((a, "(a)"), (b, "(b)")):
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(t, loc="left", fontsize=9, color=INK)
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=7.5)
    save(fig, "fig-calibration", args)
    cols = ["pearson_logvar_logmae", "ece", "coverage_0.50", "coverage_0.90", "coverage_0.99", "mean_sigma", "nll",
            "rmse", "ause", "ause_normalised"]
    print(summ[cols].round(4).to_string())


def pearson(x, y):
    x, y = x.ravel().astype(np.float64), y.ravel().astype(np.float64)
    return float(np.corrcoef(x, y)[0, 1])


class Samples:
    """Selected (marker, patch) pairs and the maps of several sample files that share one selection."""

    def __init__(self, *dirs, subset=None):
        self.sel = pd.read_csv(os.path.join(dirs[0], "samples_selection.csv"))
        if subset:                              # selection_e199.csv: column "set" (rule128m | shortlist | new_candidates)
            self.sel = self.sel[self.sel["set"] == subset]
        self.z = [np.load(os.path.join(d, "samples.npz")) for d in dirs]
        for d in dirs[1:]:                      # same pairs in the same order, same ground truth
            o = pd.read_csv(os.path.join(d, "samples_selection.csv")).loc[self.sel.index]
            assert (o.marker == self.sel.marker).all() and (o.patch == self.sel.patch).all(), d
        for k in self.sel.index:
            t = [z[f"target__{k}"].astype(np.float32) for z in self.z if f"target__{k}" in z]
            assert all(np.abs(x - t[0]).max() < 2e-3 for x in t), k

    def get(self, key):
        for z in self.z:
            if key in z:
                return z[key].astype(np.float32)
        raise KeyError(key)


def gain_per_marker(csv_a, csv_b):
    """Mean over the 149 patches of the per-patch Pearson of A minus B, per marker (the rule of evaluation/calibration/extract.py)."""
    a, b = pd.read_csv(csv_a), pd.read_csv(csv_b)
    for d in (a, b):
        d["patch"] = d.image_path.map(os.path.basename)
    m = a.merge(b, on=["patch", "marker"], suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b) == 5960
    return (m.pearson_a - m.pearson_b).groupby(m.marker).mean()


def qualitative(name, smp, models, args, gain=None):
    """Rows: the two markers with the largest and the two with the smallest gain of A (models[1]) over B (models[0])
    among the selected ones; the patch at the median of the per-patch difference.  Columns: ground truth, one
    prediction per model, one absolute error per model.  gain: per-marker gains to use instead of the selection's
    (when the checkpoints shown are later than the ones the selection was made with)."""
    sel = smp.sel
    g = sel.drop_duplicates("marker").set_index("marker").marker_gain if gain is None else gain[sel.marker.unique()]
    order = g.sort_values(ascending=False).index.tolist()
    markers = [order[i] for i in ROWS]
    names = [(t or "{}").format(label(k)) for k, _, t in models]
    long = len(models) > 2 or any("," in n for n in names)          # titles in several lines
    wrap = (lambda t: t.replace(", ", ",\n")) if long else (lambda t: t)
    cols = ["ground truth"] + [wrap(n) for n in names] + [wrap(f"|error|, {n}") for n in names]
    n, nc = len(markers), len(cols)
    fs = 8 if nc <= 5 else 7
    fig, axes = plt.subplots(n, nc, figsize=(W, (0.42 if long else 0.2) + n * (W / nc + 0.02)),
                             constrained_layout=True)
    for r, mk in enumerate(markers):
        j = sel[(sel.marker == mk) & (np.isclose(sel["quantile"], QUANTILE))].index[0]
        t = smp.get(f"target__{j}")
        preds = [smp.get(f"{m}__mean__{j}") for _, m, _ in models]
        vmax = max(float(np.percentile(t, 99.8)), 0.15)
        emax = max(float(np.percentile(np.abs(np.stack(preds) - t), 99.8)), 0.05)
        panels = ([(t, "Greys", vmax, None)] + [(p, "Greys", vmax, pearson(p, t)) for p in preds]
                  + [(np.abs(p - t), "Purples", emax, None) for p in preds])
        for c, (img, cmap, vm, rho) in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img, cmap=cmap, vmin=0, vmax=vm, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(GRID)
                sp.set_linewidth(0.6)
            if r == 0:
                ax.set_title(cols[c], fontsize=fs, color=INK)
            if rho is not None:
                ax.text(0.03, 0.03, f"$r$ = {rho:.2f}", transform=ax.transAxes, fontsize=fs - 1, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
        axes[r, 0].set_ylabel(f"{mk}\n(gain {g[mk]:+.3f})".replace("-", "\u2212"), fontsize=fs, color=INK)
        print(name, mk, sel.loc[j, "patch"], "gain", round(float(g[mk]), 4), "vmax", round(vmax, 3), "emax",
              round(emax, 3), "r", [round(pearson(p, t), 3) for p in preds])
    save(fig, name, args)


MIN_SIGNAL = 0.02          # uncertainty(): mean target intensity below which a patch is left out of the extremes


def uncertainty(name, smp, args, model="V3_e199"):
    """fig-calibration-examples, what the predicted uncertainty looks like: ground truth, predicted mean,
    |error| and predicted sigma of one model, |error| and sigma on one colour scale for all panels.
    Rows 1 and 2: the four median reconstructions of fig-loo-qualitative-128m (same rule: markers by gain, ROWS,
    patch at QUANTILE). Row 3: among the rule-based reconstructions of the file (set rule128m, 6 markers x 3
    quantiles) whose target is not almost empty (mean intensity at least MIN_SIGNAL), the one with the largest and
    the one with the smallest ratio mean |error| / mean sigma, i.e. the most over- and the most under-confident
    reconstruction. The limit on the signal keeps patches without visible structure out of this choice (without
    it the under-confident example is a patch of cleaved PARP). Under every example: the share of
    its pixels inside the central 90 % interval, |x - mu| <= 1.645 sigma."""
    sel = smp.sel
    def maps(j):
        t = smp.get(f"target__{j}"); mu = smp.get(f"{model}__mean__{j}"); sg = smp.get(f"{model}__sigma__{j}")
        e = np.abs(mu - t)
        return dict(marker=sel.loc[j, "marker"], t=t, mu=mu, e=e, s=sg, ratio=float(e.mean() / sg.mean()),
                    cover=float((e <= 1.645 * sg).mean()))
    order = sel.drop_duplicates("marker").set_index("marker").marker_gain.sort_values(ascending=False).index.tolist()
    med = [maps(sel[(sel.marker == order[i]) & np.isclose(sel["quantile"], QUANTILE)].index[0]) for i in ROWS]
    allm = sorted((d for d in (maps(j) for j in sel.index) if d["t"].mean() >= MIN_SIGNAL), key=lambda d: d["ratio"])
    ext = [dict(allm[-1], note=r"$\sigma$ too small"), dict(allm[0], note=r"$\sigma$ too large")]
    data = med + ext
    for d in data:
        print(f"  {name}: {d['marker']:8s} mean|e| {d['e'].mean():.3f} mean sigma {d['s'].mean():.3f} ratio {d['ratio']:.2f} "
              f"cover90 {d['cover']:.2f} {d.get('note', '')}")
    emax = float(np.percentile(np.concatenate([np.r_[d["e"].ravel(), d["s"].ravel()] for d in data]), 99.5))
    cols = ["ground truth", "predicted mean", "|error|", r"predicted $\sigma$"]
    per, nr = 2, 3
    fig, axes = plt.subplots(nr, 4 * per, figsize=(W, 0.55 + nr * (W / 8 + 0.13)), constrained_layout=True)
    for i, d in enumerate(data):
        r, off = divmod(i, per); off *= 4
        vmax = max(float(np.percentile(d["t"], 99.8)), 0.15)
        for c, (img, cmap, vm, txt) in enumerate([(d["t"], "Greys", vmax, None), (d["mu"], "Greys", vmax, None),
                                                  (d["e"], "Purples", emax, f"{d['e'].mean():.3f}"),
                                                  (d["s"], "Purples", emax, f"{d['s'].mean():.3f}")]):
            ax = axes[r, off + c]
            im = ax.imshow(img, cmap=cmap, vmin=0, vmax=vm, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color(GRID); sp.set_linewidth(0.6)
            if r == 0:
                ax.set_title(cols[c], fontsize=7, color=INK)
            if txt:
                ax.text(0.03, 0.03, "mean " + txt.lstrip("0"), transform=ax.transAxes, fontsize=7, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
            if c == 3:
                pim = im
        axes[r, off].set_ylabel(d["marker"] + ("\n(" + d["note"] + ")" if "note" in d else ""), fontsize=7, color=INK)
        axes[r, off + 3].set_xlabel(f"{100 * d['cover']:.0f} % inside the 90 % interval", fontsize=7, color=INK, labelpad=2,
                                    loc="right")
    cb = fig.colorbar(pim, ax=axes[-1, :], orientation="horizontal", fraction=0.05, shrink=0.35, aspect=30)
    cb.ax.tick_params(labelsize=7); cb.set_label(r"|error| and $\sigma$, one scale for all panels", fontsize=7, color=INK)
    cb.outline.set_linewidth(0.4)
    save(fig, name, args)


def selected(name, smp, groups, models, args):
    """Examples chosen by eye from a shortlist, not by the median rule: for each (marker, patch) pair three panels (ground truth
    and one prediction per model, one grey scale per example), two examples per row.  groups: list of lists of
    (marker, patch number); the groups follow each other and each starts a new row."""
    sel = smp.sel
    pairs = [(gi, mk, pt) for gi, g in enumerate(groups) for mk, pt in g]
    rows_of = [(len(g) + 1) // 2 for g in groups]
    n = sum(rows_of)
    # column titles: consecutive variants of one model ("{}, 1 block", "{}, 4 blocks") get the model name once, as a
    # header over their columns, and the variant as the title; with four panels per example the full name does not
    # fit over one panel
    names, spans = [], []
    for i, (key, _, t) in enumerate(models):
        if t and t.startswith("{}, "):
            names.append(" \n" + t[4:])
            if spans and spans[-1][2] == key and spans[-1][1] == i - 1:
                spans[-1][1] = i
            else:
                spans.append([i, i, key])
        else:
            names.append((t or "{}").format(label(key)))
    k = 1 + len(models)
    wr = ([1] * k + [0.10]) * 2
    side = (W - 0.25) / (2 * k + 0.2)
    fig, axes = plt.subplots(n, len(wr), figsize=(W, 0.42 + n * (side + 0.05)), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=wr))
    for ax in axes.ravel():
        ax.axis("off")
    r0 = 0
    for gi, g in enumerate(groups):
        for e, (mk, pt) in enumerate(g):
            j = sel[(sel.marker == mk) & (sel.patch == f"{pt}.patch000.npy")].index[0]
            t = smp.get(f"target__{j}")
            preds = [smp.get(f"{m}__mean__{j}") for _, m, _ in models]
            vmax = max(float(np.percentile(t, 99.5)), 0.15)
            r, off = r0 + e // 2, (e % 2) * (k + 1)
            for c, img in enumerate([t] + preds):
                ax = axes[r, off + c]
                ax.axis("on")
                ax.imshow(img, cmap="Greys", vmin=0, vmax=vmax, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_color(GRID)
                    sp.set_linewidth(0.6)
                if r == 0:
                    ax.set_title((["ground truth"] + names)[c], fontsize=7, color=INK)
                if c:
                    ax.text(0.03, 0.03, f"$r$ = {pearson(preds[c - 1], t):.2f}", transform=ax.transAxes, fontsize=6,
                            color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.2, alpha=0.85))
            axes[r, off].set_ylabel(mk, fontsize=7, color=INK)
            if e == 0:
                axes[r, 0].text(-0.42, 1.0, f"({'abcdef'[gi]})", transform=axes[r, 0].transAxes, fontsize=9, color=INK,
                                va="top", ha="right")
            print(name, "abcdef"[gi], mk, pt, "vmax", round(vmax, 3), "r", [round(pearson(p_, t), 3) for p_ in preds])
        r0 += rows_of[gi]
    fig.canvas.draw()                       # fix the layout, then write the model name over its group of columns
    fig.set_layout_engine("none")
    for off in (0, k + 1):
        for i0, i1, key in spans:
            a0, a1 = axes[0, off + 1 + i0], axes[0, off + 1 + i1]
            top = a0.title.get_window_extent().y1 / fig.bbox.height
            fig.text((a0.get_position().x0 + a1.get_position().x1) / 2, top, label(key), ha="center", va="top",
                     fontsize=7, color=INK)
    save(fig, name, args)


FIGS = ("calibration", "calibration-examples", "qualitative", "qualitative-128m", "qualitative-selected",
        "qualitative-selected-more")


def main():
    ap = style.add_output_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--only", nargs="*", choices=FIGS, help="figures to draw (default: all)")
    base = ("virtual_staining", "samples")
    ap.add_argument("--samples-256", default=inputs.under_results(*base, "o2immuvis_256"),
                    help="default: $THESIS_RESULTS/virtual_staining/samples/o2immuvis_256")
    ap.add_argument("--samples-final", default=inputs.under_results(*base, "final"),
                    help="default: $THESIS_RESULTS/virtual_staining/samples/final")
    ap.add_argument("--samples-picks", default=inputs.under_results(*base, "picks_e199"),
                    help="default: $THESIS_RESULTS/virtual_staining/samples/picks_e199")
    ap.add_argument("--suite", default=inputs.under_results("calibration", "suite_o2immuvis_512_stem4_e199"),
                    help="default: $THESIS_RESULTS/calibration/suite_o2immuvis_512_stem4_e199")
    ap.add_argument("--per-patch-256", default=inputs.under_results("virtual_staining", "per_patch", "f256_e199_full.csv"),
                    help="default: $THESIS_RESULTS/virtual_staining/per_patch/f256_e199_full.csv")
    ap.add_argument("--per-patch-768",
                    default=inputs.under_results("virtual_staining", "per_patch", "van768pxshuf_e199_full.csv"),
                    help="default: $THESIS_RESULTS/virtual_staining/per_patch/van768pxshuf_e199_full.csv")
    args = ap.parse_args()
    for k in ("samples_256", "samples_final", "samples_picks", "suite", "per_patch_256", "per_patch_768"):
        inputs.require(getattr(args, k), "--" + k.replace("_", "-"))
    style.setup(args)
    wanted = args.only or FIGS
    if "calibration" in wanted:
        calibration(args)
    if "qualitative" in wanted:
        # the 18 pairs of the extract of the final checkpoints; gains recomputed at e199 from the per-patch tables
        g30 = gain_per_marker(args.per_patch_256, args.per_patch_768)
        qualitative("fig-loo-qualitative", Samples(args.samples_final, args.samples_256), PAIR30, args, g30)
    if "qualitative-128m" in wanted:
        qualitative("fig-loo-qualitative-128m", Samples(args.samples_picks, subset="rule128m"), PAIR128, args)
    if "qualitative-selected" in wanted:
        selected("fig-loo-qualitative-selected", Samples(args.samples_picks, subset="shortlist"),
                 [SHORTLIST_A, SHORTLIST_B], SELECTED_MODELS, args)
    if "qualitative-selected-more" in wanted:
        selected("fig-loo-qualitative-selected-more", Samples(args.samples_picks, subset="shortlist"),
                 [SHORTLIST_A_MORE, SHORTLIST_B_MORE], SELECTED_MODELS, args)
    if "calibration-examples" in wanted:
        uncertainty("fig-calibration-examples", Samples(args.samples_picks, subset="rule128m"), args)


if __name__ == "__main__":
    main()
