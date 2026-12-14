"""Result figures of chapter 5 and its appendix, and the numbers of tab:loo, tab:ma-depth, tab:width-matched and
tab:celltyping.

Figures (full text width, 6.10 in; mean as a marker and +/- SD as a line, because the value axes do not start at 0):
  fig-loo-vs-epoch              virtual staining on the held-out SCCHN1 panel against the training epoch
  fig-ma-depth                  one against four blocks in the marker-agnostic stem
  fig-celltyping-tta            cell-typing macro-F1 (cell-level 10-fold, training scale), with the TTA variants
  fig-celltyping-perclass       F1 per cell type, ~30 M pair
  fig-celltyping-perclass-128m  F1 per cell type, ~128 M pair
  fig-clinical-scores           clinical linear probe per endpoint (image-level 10-fold, C = 1)
  fig-width-matched             cell typing with the equivariant embedding projected to the width of the base model

Inputs (defaults under $THESIS_RESULTS, see figures/README.md):
  --loo-dir             per-marker and per-epoch tables of virtual staining (evaluation/virtual_staining/
                        run_validation.py, aggregated by evaluation/virtual_staining/aggregate.py)
  --results-data        results_data.json (figures/collect/results_dump.py): macro-F1 per fold of every cell-typing run
  --perclass-data       perclass_data.json (figures/collect/results_dump.py): F1 per fold and cell type
  --clinical-endpoints  clinical_endpoints.csv (figures/collect/clinical_endpoints_dump.py)

    python -m figures.results --out DIR                      # all figures
    python -m figures.results --out DIR --only loo ma-depth
    python -m figures.results --tables                       # numbers of the tables, printed

Run names inside the result files (C_f256e199dp_cv10, V3_e199, van1536pxshuf, ...) are the names under which the
runs were stored; figures/README.md maps them to the model names of the thesis.
"""
import argparse
import json
import os
import re

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from figures.common import inputs, style
from figures.common.theme import GRID, INK, INK2, MODELS, face, tint

W = style.FULL
SMALL = 8
O256, O512, B768, B1536 = "o2immuvis_256", "o2immuvis_512", "immuvis_768", "immuvis_1536"
SMALLM, LARGEM = [O256, B768], [O512, B1536]
COHORTS = [("nsclc2", "IMMUcan Phenotyping"), ("cords", "cords"), ("danenberg", "danenberg")]
G30, G128 = r"$\sim\!$30 M", r"$\sim\!$128 M"

ARGS = None                 # parsed command line, set in main()
_CACHE = {}


def data():
    """results_data.json: {"celltyping": cohort -> run -> macro-F1 per fold, "celltyping_cells": cohort -> run ->
    number of cells, "paper_best_ct": cohort -> (value, model), "paper_best_cl": (value, model), ...}."""
    if "data" not in _CACHE:
        _CACHE["data"] = json.load(open(inputs.require(ARGS.results_data, "--results-data")))
    return _CACHE["data"]


def loo_dirs():
    return [inputs.require(d, "--loo-dir") for d in ARGS.loo_dir]


# Runs of one cohort must be probed on the same cells: results_data.json carries the cell count of every run
# ("celltyping_cells"), and a run with fewer cells than the largest one of its cohort is reported.
WARNED = set()


def cv(coh, run):
    v = data()["celltyping"][coh].get(run)
    if v is None:
        print(f"  missing run {coh}/{run}")
        return None
    cells = data().get("celltyping_cells", {}).get(coh, {})
    cut = run in cells and cells[run] < max(cells.values())
    if cut and (coh, run) not in WARNED:
        WARNED.add((coh, run))
        print(f"  NOT COMPARABLE: {coh}/{run} was probed on a part of the cohort"
              + f" ({cells[run]} of {max(cells.values())} cells)")
    return np.asarray(v, float)


def point(ax, x, v, key, kind="full", ms=5):
    """One model: mean as a marker, +/- SD (ddof 1) as a line."""
    if v is None:
        return None
    v = np.atleast_1d(np.asarray(v, float))
    m, sd = v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)
    mfc, mec = face(key, kind)
    if sd:
        ax.plot([x, x], [m - sd, m + sd], color=mec, lw=1.1, solid_capstyle="butt", zorder=2)
    ax.plot([x], [m], marker=MODELS[key][2], ms=ms, mfc=mfc, mec=mec, mew=1.1, ls="none", zorder=3)
    return m


def handle(key, kind="full", ls="none", label=None, ms=5):
    mfc, mec = face(key, kind)
    return Line2D([], [], marker=MODELS[key][2], ms=ms, mfc=mfc, mec=mec, mew=1.1, color=mec, ls=ls, lw=1.2,
                  label=label or MODELS[key][0])


def grid(ax, axis="y"):
    getattr(ax, axis + "axis").grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=SMALL, colors=INK2, length=2.5)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)


def title(ax, t):
    ax.set_title(t, loc="left", fontsize=9, color=INK, pad=4)


def group_axis(ax, groups, gap=0.8):
    """x positions for groups of models, one tick per group at its centre."""
    xs, ticks, x = [], [], 0.0
    for n in groups:
        p = [x + i for i in range(n)]
        xs.append(p)
        ticks.append(np.mean(p))
        x = p[-1] + 1 + gap
    ax.set_xlim(-0.7, xs[-1][-1] + 0.7)
    ax.set_xticks(ticks)
    ax.tick_params(axis="x", length=0)
    return xs


def legend(fig, handles, ncol, y=0.0, **kw):
    fig.legend(handles=handles, loc="lower center", ncol=ncol, fontsize=SMALL, bbox_to_anchor=(0.5, y),
               columnspacing=1.2, handletextpad=0.4, handlelength=1.6, labelcolor=INK, **kw)


def save(fig, name):
    style.save(fig, name, ARGS)


# leave-one-marker-out virtual staining
PAPER_MSE_SCALE = 3.4 ** 2      # the paper reports MSE on inputs scaled by 3.4


def loo_reference():
    """Per-marker tables of the models evaluated on the other cluster: the reference table and its addendum (same
    columns, no model in both)."""
    r = pd.read_csv(inputs.find(loo_dirs(), "athena_loo_per_marker_reference_2026-10-22.csv"))
    a = pd.read_csv(inputs.find(loo_dirs(), "athena_loo_per_marker_addendum_2026-11-24.csv"))
    assert list(a.columns) == list(r.columns) and not set(a.model) & set(r.model)
    return pd.concat([r, a], ignore_index=True)


def loo_per_epoch():
    """Per-epoch summaries (mean over the 40 markers; the same aggregation as the mean of a per-marker table):
    {model prefix: frame}. They carry the epochs scored after the per-marker addendum."""
    out = {}
    for p in inputs.find_all(loo_dirs(), "athena_loo_per_epoch_*.csv"):
        pre = re.match(r"athena_loo_per_epoch_(.+)_\d{4}-\d{2}-\d{2}\.csv", os.path.basename(p)).group(1)
        g = pd.read_csv(p)
        assert (g.markers == 40).all() and pre not in out
        out[pre] = g
    return out


def loo_rows(pairs):
    """(series, epoch, Pearson per image, pooled Pearson, raw MSE) for (series, model prefix) pairs: the mean of the
    per-marker tables, plus the epochs that only the per-epoch summaries have. Where both have an epoch they must
    agree."""
    r, pe, rows = loo_reference(), loo_per_epoch(), []
    for series, pre in pairs:
        have = {}
        for m in r.model.unique():
            if m.rsplit("_e", 1)[0] == pre:
                g = r[r.model == m]
                have[int(m.rsplit("_e", 1)[1])] = (g.pearson_mean.mean(), g.pooled_pearson.mean(), g.mse_mean.mean())
        if pre in pe:
            for x in pe[pre].itertuples():
                v = (x.per_image_pearson, x.pooled_pearson, x.mse)
                if x.epoch in have:
                    assert np.allclose(have[x.epoch], v, rtol=0, atol=1e-6), (pre, x.epoch, have[x.epoch], v)
                else:
                    have[int(x.epoch)] = v
        rows += [(series, e, *v) for e, v in have.items()]
    return rows


def f256_tables():
    """Per-marker tables of O2-ImmuVis-256, one per scored epoch: (epoch, path)."""
    return [(int(p.rsplit("_e", 1)[1].split(".")[0]), p)
            for p in inputs.find_all(loo_dirs(), "aggregated_per_marker_f256_e*.csv")]


def loo_table():
    rows = loo_rows(((O512, "V3"), (O512 + "_stem4", "V3ma4"), (B1536, "van1536pxshuf"),
                     (B1536 + "_progressive", "van1536progdec"), (B768, "van768pxshuf"),
                     (B768 + "_progressive", "van768progdec")))
    for e, p in f256_tables():
        g = pd.read_csv(p)
        rows.append((O256, e, g.pearson_mean.mean(), g.pooled_pearson.mean(), g.mse_mean.mean()))
    d = pd.DataFrame(rows, columns=["series", "epoch", "pearson", "pooled", "mse"])
    d["mse"] *= PAPER_MSE_SCALE
    return d.sort_values("epoch")


# The paper's table of virtual-staining accuracy (zero-shot hn; pooled Pearson and MSE over the 38 markers without
# DNA1 and DNA2): the best published model and the paper's convolutional model (arXiv:2602.04585v2, Table 1).
PAPER_LOO38 = (("ImmuVis Swin", .778, .061, "--"), ("ImmuVis Conv", .774, .068, ":"))
PAPER_CONV = "ImmuVis Conv"
CONV_HANDLE = dict(color=INK2, ls=":", lw=1.1, label="ImmuVis Conv, published")
DNA = ("DNA1", "DNA2")


def loo38_table():
    """Pooled Pearson and MSE (paper's scale) over the paper's 38 markers (the 40 of the hn panel without DNA1 and
    DNA2), per epoch, from the per-marker tables (reference, addendum, the by-epoch table of the four-block run,
    the per-epoch tables of O2-ImmuVis-256)."""
    r = loo_reference()
    ex = r.model.str.extract(r"^(.+)_e(\d+)$")
    r = r[ex[1].notna()].assign(pre=ex[0], epoch=pd.to_numeric(ex[1]))      # models without an epoch out
    r["epoch"] = r.epoch.astype(int)
    m4 = pd.read_csv(inputs.find(loo_dirs(), "athena_loo_per_marker_by_epoch_V3ma4_2026-12-03.csv"))
    m4["pre"] = "V3ma4"
    r = pd.concat([r[~((r.pre == "V3ma4") & r.epoch.isin(m4.epoch.unique()))], m4], ignore_index=True)
    fr = []
    for e, p in f256_tables():
        g = pd.read_csv(p)
        g["pre"] = "f256"
        g["epoch"] = e
        fr.append(g)
    r = pd.concat([r] + fr, ignore_index=True)
    names = {"V3": O512, "V3ma4": O512 + "_stem4", "van1536pxshuf": B1536, "van1536progdec": B1536 + "_progressive",
             "van768pxshuf": B768, "van768progdec": B768 + "_progressive", "f256": O256}
    r = r[r.pre.isin(names)]
    n = r.groupby(["pre", "epoch"]).marker.nunique()
    assert (n == 40).all(), n[n != 40]
    assert set(DNA) <= set(r.marker)
    g = r[~r.marker.isin(DNA)].groupby(["pre", "epoch"]).agg(pooled=("pooled_pearson", "mean"),
                                                             mse=("mse_mean", "mean")).reset_index()
    g["series"] = g.pre.map(names)
    g["mse"] *= PAPER_MSE_SCALE
    return g.sort_values("epoch")


def fig_loo_pairs():
    """fig-loo-vs-epoch: one row per size pair, so that each panel compares a model with its counterpart; per-image
    Pearson over the 40 markers of the panel, pooled Pearson and MSE over the paper's 38 markers, so that the two
    published values can be drawn in the same panels. Vertical limits are set by the stable curves: ImmuVis-768
    with the progressive decoder, whose training is unstable, is drawn light and leaves the panel; its extreme value
    is written in the panel."""
    d = loo_table()
    d = d[d.epoch >= 29]
    d38 = loo38_table()
    d38 = d38[d38.epoch >= 29]
    unstable = B768 + "_progressive"
    rows = [("smaller pair", [(O256, O256, "-"), (B768, B768, "-"), (unstable, B768, "--")]),
            ("larger pair", [(O512, O512, "-"), (O512 + "_stem4", O512, "-."), (B1536, B1536, "-"),
                             (B1536 + "_progressive", B1536, "--")])]
    cols = (("pearson", r"Pearson, per image $\uparrow$" "\n40 markers"), ("pooled", r"Pearson, pooled $\uparrow$" "\n38 markers"),
            ("mse", r"MSE, paper's scale $\downarrow$" "\n38 markers"))
    fig, axes = plt.subplots(2, 3, figsize=(W, 4.75), sharex=True, sharey="col")
    for j, (col, t) in enumerate(cols):
        src = d if j == 0 else d38
        stable = src[src.series != unstable][col]
        lo, hi = stable.min(), stable.max()
        for who, pp, pm, pls in (PAPER_LOO38 if j else ()):
            lo, hi = min(lo, pp if j == 1 else pm), max(hi, pp if j == 1 else pm)
        pad = 0.06 * (hi - lo)
        for i, (name, order) in enumerate(rows):
            ax = axes[i, j]
            grid(ax)
            for who, pp, pm, pls in (PAPER_LOO38 if j else ()):
                ax.axhline(pp if j == 1 else pm, color=INK2, ls=pls, lw=0.9 if pls == "--" else 1.1, zorder=1)
            for series, key, ls in order:
                x = src[src.series == series].sort_values("epoch")
                mfc, mec = face(key, "full" if ls == "-" else "open")
                light = series == unstable
                ax.plot(x.epoch, x[col], color=mec, ls=ls, lw=0.9 if light else 1.2, marker=MODELS[key][2],
                        ms=2.6 if light else 3.2, mfc=mfc, mec=mec, mew=0.9, alpha=0.45 if light else 1.0,
                        zorder=3 if key.startswith("o2") else 2)
                if light:
                    # a short note where the panel is empty (the legend names the curve): top left for the per-image
                    # correlation, right of the middle for the pooled one (the published lines are at the top),
                    # top centre for the MSE (the curve is above the panel there)
                    up = col == "mse"
                    ext = x[col].max() if up else x[col].min()
                    xy, ha, va = {"pearson": ((0.03, 0.965), "left", "top"), "pooled": ((0.97, 0.42), "right", "center"),
                                  "mse": ((0.615, 0.975), "center", "top")}[col]
                    ax.annotate(f"unstable,\n{'up' if up else 'down'} to {ext:.3f}".replace("0.", "."), xy=xy,
                                xycoords="axes fraction", ha=ha, va=va, fontsize=SMALL - 1, color=mec, linespacing=1.05)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xticks([29, 79, 119, 159, 199])
            if i == 0:
                title(ax, t)
            else:
                ax.set_xlabel("epoch", fontsize=SMALL, color=INK2)
            if j == 0:
                ax.set_ylabel(name, fontsize=SMALL, color=INK2)
    hs = [handle(O256, ls="-"), handle(B768, ls="-", label=f"{MODELS[B768][0]}, pixel-shuffle"),
          handle(B768, "open", "--", f"{MODELS[B768][0]}, progressive"),
          handle(O512, ls="-"), handle(O512, "open", "-.", f"{MODELS[O512][0]}, 4 stem blocks"),
          handle(B1536, ls="-", label=f"{MODELS[B1536][0]}, pixel-shuffle"),
          handle(B1536, "open", "--", f"{MODELS[B1536][0]}, progressive"),
          Line2D([], [], color=INK2, ls="--", lw=0.9, label="best published (ImmuVis Swin)"), Line2D([], [], **CONV_HANDLE)]
    fig.tight_layout(rect=(0, 0.115, 1, 1), w_pad=0.8, h_pad=0.9)
    legend(fig, hs, 3)
    save(fig, "fig-loo-vs-epoch")
    print_loo38()


def print_loo38():
    """The two right-hand columns of tab:loo: pooled Pearson and MSE over the 38 markers at epoch 199."""
    d38 = loo38_table()
    e = d38[d38.epoch == 199].set_index("series")
    print("38 markers at e199 (pooled / MSE):", "  ".join(f"{k} {e.pooled[k]:.4f} / {e.mse[k]:.5f}" for k in e.index))


# depth of the marker-agnostic stem
def ma_depth_table():
    """Series: O2-ImmuVis-512 with one (default) and four stem blocks; ImmuVis-1536 with the progressive decoder with
    four (default) and one stem block (second run, complete to e199), and the first one-block run (stopped at e84,
    last scored epoch 79; printed only)."""
    rows = loo_rows(((O512, "V3"), (O512 + "_stem4", "V3ma4"), (B1536 + "_progressive", "van1536progdec"),
                     (B1536 + "_progressive_stem1", "van1536ma1s2progdec"),
                     (B1536 + "_progressive_stem1_run1", "van1536ma1progdec")))
    d = pd.DataFrame(rows, columns=["series", "epoch", "pearson", "pooled", "mse"])
    d["mse"] *= PAPER_MSE_SCALE
    return d.sort_values("epoch")


def fig_ma_depth():
    """1 against 4 blocks in the marker-agnostic stem, for both architectures (base: progressive decoder)."""
    d = ma_depth_table()
    d = d[d.epoch >= 29]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.6))
    order = [(B1536 + "_progressive_stem1", B1536, "open", "--"), (B1536 + "_progressive", B1536, "full", "-"),
             (O512, O512, "open", "--"), (O512 + "_stem4", O512, "full", "-")]
    for ax, col, t in zip(axes, ("pearson", "pooled", "mse"),
                          (r"Pearson, per image $\uparrow$", r"Pearson, pooled $\uparrow$",
                           r"MSE, paper's scale $\downarrow$")):
        grid(ax)
        for series, key, kind, ls in order:
            x = d[d.series == series]
            mfc, mec = face(key, kind)
            ax.plot(x.epoch, x[col], color=mec, ls=ls, lw=1.2, marker=MODELS[key][2], ms=3.2, mfc=mfc, mec=mec,
                    mew=0.9, zorder=3 if key.startswith("o2") else 2)
        title(ax, t)
        ax.set_xlabel("epoch", fontsize=SMALL, color=INK2)
        ax.set_xticks([29, 79, 119, 159, 199])
    p = d.pivot(index="epoch", columns="series", values="pearson")
    for deep, shallow in ((B1536 + "_progressive", B1536 + "_progressive_stem1"), (O512 + "_stem4", O512)):
        g = (p[deep] - p[shallow]).dropna()
        print(f"  gain 4 - 1 blocks, {deep} - {shallow}: " + "  ".join(f"e{e} {v:+.4f}" for e, v in g.items()))
    hs = [handle(O512, ls="-", label=f"{MODELS[O512][0]}, 4 blocks"),
          handle(O512, "open", "--", f"{MODELS[O512][0]}, 1 block"),
          handle(B1536, ls="-", label=f"{MODELS[B1536][0]}, 4 blocks"),
          handle(B1536, "open", "--", f"{MODELS[B1536][0]}, 1 block")]
    fig.tight_layout(rect=(0, 0.15, 1, 1), w_pad=0.8)
    legend(fig, hs, 2)
    save(fig, "fig-ma-depth")


# cell typing
# Stored run names of the cell-level 10-fold probes at the training scale (crop reduced 2x and padded to 64 px,
# input format "downpad64"), and of the base models with 8-view TTA.
RUNS = {O256: "C_f256e199dp_cv10", B768: "C_van768e199dp_cv10", O512: "C_v3512e199dp_cv10",
        B1536: "C_van1536e199dp_cv10"}
RUNS_TTA = {B768: "C_van768ttadp_cv10", B1536: "C_van1536e199ttadp_cv10"}
# names of the paper's models as printed in the figures (results_data.json stores the spelling of the loaders)
PAPER_NAMES = {"ImmuVis Conv": "ImmuVis Conv", "ImmuViT": "ImmuVis ViT", "ImmuVis Conv / ViT": "ImmuVis Conv, ViT",
               "ImmuSwin": "ImmuVis Swin"}
# The paper's convolutional model (ImmuVis Conv) in its Table 3 (cell typing, macro-F1) and Table 4 (clinical linear
# probe, in the order of ENDPOINTS, then the mean of 7), arXiv:2602.04585v2. It is drawn as a dotted line where it is
# not itself the best published model (there the dashed line is its value).
PAPER_CONV_CT = {"nsclc2": .790, "cords": .745, "danenberg": .592}
PAPER_CONV_CL = [.40, .52, .81, .80, .81, .54, .59, .638]
TTA_HANDLE = dict(marker="o", ms=5, mfc="white", mec=INK2, mew=1.1, color=INK2, ls="none", label="with 8-view TTA")


def fig_celltyping_tta():
    """Cell-typing macro-F1 on the paper's protocol (cell-level 10-fold): every base-architecture model followed by
    its 8-view TTA variant (open marker). The equivariant models have an invariant readout, so TTA does not change
    their embedding."""
    groups = [sum(([(k, "full", RUNS[k])] + ([(k, "open", RUNS_TTA[k])] if k in RUNS_TTA else []) for k in keys), [])
              for keys in (SMALLM, LARGEM)]
    hs = [handle(k) for k in SMALLM + LARGEM] + [Line2D([], [], **TTA_HANDLE)]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.75), sharey="col", squeeze=False)
    for c, (coh, cname) in enumerate(COHORTS):
        ax = axes[0, c]
        grid(ax)
        xs = group_axis(ax, [len(g) for g in groups])
        for items, pos in zip(groups, xs):
            for (k, kind, run), x in zip(items, pos):
                point(ax, x, cv(coh, run), k, kind)
        ax.set_xticklabels([G30, G128], fontsize=SMALL, color=INK2)
        title(ax, cname)
        v, who = data()["paper_best_ct"][coh]
        ax.axhline(v, color=INK2, ls="--", lw=0.9, zorder=1)
        ax.annotate(PAPER_NAMES.get(who, who), (1, v), xycoords=("axes fraction", "data"), xytext=(-2, 2),
                    textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=INK2)
        vc = PAPER_CONV_CT[coh]
        assert vc <= v + 1e-9 and (abs(vc - v) > 1e-9) == ("Conv" not in who), (coh, vc, v, who)
        if abs(vc - v) > 1e-9:
            ax.axhline(vc, color=INK2, ls=":", lw=1.1, zorder=1)
            ax.annotate(PAPER_CONV, (0, vc), xycoords=("axes fraction", "data"), xytext=(3, -2),
                        textcoords="offset points", ha="left", va="top", fontsize=6.5, color=INK2)   # clear of the markers
        if c == 0:
            ax.set_ylabel("macro-F1, cell-level 10-fold", fontsize=SMALL, color=INK2)
    hs.append(Line2D([], [], color=INK2, ls="--", lw=0.9, label="best published"))
    hs.append(Line2D([], [], **CONV_HANDLE))
    fig.tight_layout(rect=(0, 0.145, 1, 1), w_pad=0.8, h_pad=0.9)
    legend(fig, hs, (len(hs) + 1) // 2)
    save(fig, "fig-celltyping-tta")


# cell typing per cell type
CLASS_SHORT = {"Antigen-Presenting Cell": "Antigen-presenting", "ER-Negative Epithelial Cell": "ER-neg. epithelial",
               "ER-Positive Epithelial Cell": "ER-pos. epithelial", "Natural Killer Cell": "Natural killer",
               "B Cell": "B cell", "T Cell": "T cell", "Stromal Cell": "Stromal"}


def perclass(coh, run):
    """F1 per fold and cell type of one run (folds x classes) and the class names."""
    cv(coh, run)                                       # cell-count guard of the macro-F1 loader
    d = json.load(open(inputs.require(ARGS.perclass_data, "--perclass-data")))[coh]
    return np.asarray(d["runs"][run], float), d["classes"]


def celltyping_perclass(name, eq, base):
    """Cell-level 10-fold, training scale. Per cell type the F1 of the equivariant model and of the base model with
    8-view TTA, both as a paired difference to the base model (same folds; mean and SD over the folds). Cell types
    without cells are left out; the others are sorted by the F1 of the base model, which is printed at the right of
    each row."""
    re_, rb, rt = RUNS[eq], RUNS[base], RUNS_TTA[base]
    rows = {}
    for coh, _ in COHORTS:
        (e, names), (b, _), (t, _) = perclass(coh, re_), perclass(coh, rb), perclass(coh, rt)
        keep = [i for i in np.argsort(b.mean(0)) if b[:, i].max() > 0]
        rows[coh] = [(CLASS_SHORT.get(names[i], names[i]), b[:, i].mean(), e[:, i] - b[:, i], t[:, i] - b[:, i]) for i in keep]
    allv = [m for r in rows.values() for _, _, de, dt in r for m in (de.mean() + de.std(ddof=1), de.mean() - de.std(ddof=1),
                                                                      dt.mean() + dt.std(ddof=1), dt.mean() - dt.std(ddof=1))]
    lo, hi = np.floor(min(min(allv), 0) / 0.02) * 0.02 - 0.004, np.ceil((max(allv) + 0.004) / 0.02) * 0.02 + 0.004
    n = {c: len(r) for c, r in rows.items()}
    gap = 2.3                                          # rows taken by the title and the x axis between two stacked panels
    fig = plt.figure(figsize=(W, 0.4 + 0.205 * (n["nsclc2"] + 2.6)))
    gs = fig.add_gridspec(n["nsclc2"] * 10, 2, left=0.1, right=0.95, top=0.955, bottom=0.2, wspace=0.72)
    h1 = int(round(10 * (n["nsclc2"] - gap) * n["cords"] / (n["cords"] + n["danenberg"])))
    axes = {"nsclc2": fig.add_subplot(gs[:, 0]), "cords": fig.add_subplot(gs[:h1, 1]),
            "danenberg": fig.add_subplot(gs[h1 + int(gap * 10):, 1])}
    (mfc_e, mec_e), (mfc_t, mec_t) = face(eq, "full"), face(base, "open")
    for coh, cname in COHORTS:
        ax, r = axes[coh], rows[coh]
        grid(ax, "x")
        ax.axvline(0, color=MODELS[base][1], lw=1.0, zorder=1)
        for y, (lab, fb, de, dt) in enumerate(r):
            for d, dy, mfc, mec, mk in ((dt, 0.17, mfc_t, mec_t, MODELS[base][2]), (de, -0.17, mfc_e, mec_e, MODELS[eq][2])):
                m, sd = d.mean(), d.std(ddof=1)
                ax.plot([m - sd, m + sd], [y + dy, y + dy], color=mec, lw=1.1, solid_capstyle="butt", zorder=2)
                ax.plot([m], [y + dy], marker=mk, ms=4.3, mfc=mfc, mec=mec, mew=1.0, ls="none", zorder=3)
            ax.text(1.025, y, f"{fb:.3f}"[1:], transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=SMALL, color=INK2)
        ax.set_yticks(range(len(r)))
        ax.set_yticklabels([x[0] for x in r], fontsize=SMALL, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(r) - 0.45, -0.55)
        ax.set_xlim(lo, hi)
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.04))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.2f}".replace("0.", ".")))
        title(ax, cname)
        ax.text(1.025, 1.0, "F1", transform=ax.transAxes, ha="left", va="bottom", fontsize=SMALL, color=INK2)
        if coh != "cords":
            ax.set_xlabel(f"F1 minus F1 of {MODELS[base][0]}", fontsize=SMALL, color=INK2)
    hs = [handle(eq, "full", ms=4.3), handle(base, "open", ms=4.3, label=f"{MODELS[base][0]} with 8-view TTA"),
          Line2D([], [], color=MODELS[base][1], lw=1.0, label=f"{MODELS[base][0]} (F1 at the right of each row)")]
    legend(fig, hs, 3)
    save(fig, name)
    for coh, _ in COHORTS:
        r = rows[coh]
        print(f"  {name} {coh}: {MODELS[eq][0]} above {MODELS[base][0]} in {sum(de.mean() > 0 for _, _, de, _ in r)}/{len(r)} "
              f"cell types, above its TTA variant in {sum(de.mean() > dt.mean() for _, _, de, dt in r)}/{len(r)}; "
              f"corr(base F1, gain) {np.corrcoef([x[1] for x in r], [x[2].mean() for x in r])[0, 1]:+.2f}")


def fig_celltyping_perclass():
    celltyping_perclass("fig-celltyping-perclass", O256, B768)


def fig_celltyping_perclass_128m():
    celltyping_perclass("fig-celltyping-perclass-128m", O512, B1536)


# clinical
# model family names in clinical_endpoints.csv
CLIN = {O256: "v3_256", B768: "van768", O512: "v3_512", B1536: "van1536"}
ENDPOINTS = [(("danenberg", "PAM50"), "danenberg, PAM50"), (("danenberg", "Grade"), "danenberg, grade"),
             (("danenberg", "ERStatus"), "danenberg, ER"), (("danenberg", "ERBB2_pos"), "danenberg, ERBB2"),
             (("cords", "DX.name"), "cords, subtype"), (("cords", "Grade"), "cords, grade"),
             (("cords", "Relapse"), "cords, relapse")]
# The paper's Table 4 (linear probe, image-level 10-fold, one split): the best published value per endpoint and the
# model(s) that reach it, in the order of ENDPOINTS, then the mean of the 7. The table prints two decimals per
# endpoint, so ties are common.
PAPER_CL = [(.42, "ImmuVis Swin"), (.53, "VirTues"), (.81, "ImmuVis ViT, Conv"), (.80, "ImmuVis Conv, Swin"),
            (.83, "ImmuVis Swin,\nVirTues (IMC17M)"), (.55, "ImmuVis Swin"), (.61, "ImmuVis Swin"), (.641, "ImmuVis Swin")]


def clin_endpoints():
    """Linear probe, one row per model family, protocol, split seed and endpoint (mean over the 10 folds)."""
    d = pd.read_csv(inputs.require(ARGS.clinical_endpoints, "--clinical-endpoints"))
    return d.groupby(["family", "protocol", "seed", "panel", "feature"], as_index=False).f1_macro.mean()


def fig_clinical_scores():
    """Linear probe on the paper's protocol (image-level 10-fold, C = 1): macro-F1 of every model on each of the 7
    endpoints and their mean. Marker = mean over the 3 split seeds (a seed = mean over its 10 folds), line = +/- SD.
    Every panel has its own offset and the same span, so a vertical distance means the same in all of them."""
    d = clin_endpoints()
    d = d[d.protocol == "img"]
    keys = SMALLM + LARGEM
    eps = [e for e, _ in ENDPOINTS]
    vals = {}                                        # (panel index, model key) -> values over the seeds
    for i, (ep, _) in enumerate(ENDPOINTS):
        for k in keys:
            x = d[(d.family == CLIN[k]) & (d.panel == ep[0]) & (d.feature == ep[1])]
            vals[i, k] = x.sort_values("seed").f1_macro.values
    for k in keys:
        x = d[(d.family == CLIN[k]) & np.array([(p, f) in eps for p, f in zip(d.panel, d.feature)])]
        g = x.groupby("seed").f1_macro.agg(["size", "mean"])
        assert (g["size"] == len(eps)).all() and len(g) == 3, (k, g)
        vals[len(ENDPOINTS), k] = g["mean"].values
    titles = [lab for _, lab in ENDPOINTS] + ["mean of 7"]
    lo, hi = {}, {}
    for (i, k), v in vals.items():
        assert len(v) == 3, (i, k, v)
        sd = v.std(ddof=1)
        lo[i], hi[i] = min(lo.get(i, 9), v.mean() - sd), max(hi.get(i, -9), v.mean() + sd)
    assert abs(PAPER_CL[-1][0] - data()["paper_best_cl"][0]) < 1e-9
    for i, (v, who) in enumerate(PAPER_CL):
        vc = PAPER_CONV_CL[i]
        assert vc <= v + 1e-9 and (abs(vc - v) > 1e-9) == ("Conv" not in who), (i, vc, v, who)
        lo[i], hi[i] = min(lo[i], v, vc), max(hi[i], v)
    span = 1.2 * max(hi[i] - lo[i] for i in lo)
    fig, axes = plt.subplots(2, 4, figsize=(W, 4.75))
    for i, (ax, t) in enumerate(zip(axes.ravel(), titles)):
        grid(ax)
        xs = group_axis(ax, [len(SMALLM), len(LARGEM)])
        for ks, pos in zip((SMALLM, LARGEM), xs):
            for k, x in zip(ks, pos):
                point(ax, x, vals[i, k], k, ms=4.5)
        mid = (lo[i] + hi[i]) / 2
        ax.set_ylim(mid - span / 2, mid + span / 2)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.02))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".lstrip("0")))
        ax.set_xticklabels([G30, G128], fontsize=SMALL, color=INK2)
        v, who = PAPER_CL[i]
        ax.axhline(v, color=INK2, ls="--", lw=0.9, zorder=1)
        if abs(PAPER_CONV_CL[i] - v) > 1e-9:
            ax.axhline(PAPER_CONV_CL[i], color=INK2, ls=":", lw=1.1, zorder=1)
        ax.set_title(t, loc="left", fontsize=9, color=INK, pad=20)   # two lines of 7 pt below the title
        ax.annotate(who, (0, 1), xycoords="axes fraction", xytext=(0, 2.5), textcoords="offset points",
                    ha="left", va="bottom", fontsize=7, color=INK2).set_in_layout(False)   # model(s) of the dashed line
    for ax in axes[:, 0]:
        ax.set_ylabel("macro-F1", fontsize=SMALL, color=INK2)
    hs = [handle(k) for k in keys] + [Line2D([], [], color=INK2, ls="--", lw=0.9, label="best published"),
                                      Line2D([], [], **CONV_HANDLE)]
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.5, h_pad=1.0)
    legend(fig, hs, 3)
    save(fig, "fig-clinical-scores")
    print("image-level C=1, mean over 3 split seeds (SD):")
    for i, t in enumerate(titles):
        print(f"  {t:18s}", "  ".join(f"{k} {vals[i, k].mean():.3f} ({vals[i, k].std(ddof=1):.3f})" for k in keys))


# width-matched
# Per pair (cell-level 10-fold, training scale): equivariant model at full width, projected to the width of the base
# model (PCA fitted per training fold), base model, base model with 8-view TTA.
WM = {G30: [(O256, "tint", "C_f256e199dp_cv10"), (O256, "full", "C_f256e199dp_pcaproj768_cv10"),
            (B768, "full", "C_van768e199dp_cv10"), (B768, "open", "C_van768ttadp_cv10")],
      G128: [(O512, "tint", "C_v3512e199dp_cv10"), (O512, "full", "C_v3512e199dp_pcaproj1536_cv10"),
             (B1536, "full", "C_van1536e199dp_cv10"), (B1536, "open", "C_van1536e199ttadp_cv10")]}


def fig_width_matched():
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.85))
    groups = list(WM.items())
    for ax, (coh, cname) in zip(axes, COHORTS):
        grid(ax)
        xs = group_axis(ax, [len(items) for _, items in groups])
        for (_, items), pos in zip(groups, xs):
            for (key, kind, run), x in zip(items, pos):
                point(ax, x, cv(coh, run), key, kind)
        ax.set_xticklabels([g for g, _ in groups], fontsize=SMALL, color=INK2)
        title(ax, cname)
    axes[0].set_ylabel("macro-F1, cell-level 10-fold", fontsize=SMALL, color=INK2)
    k = dict(ms=5, mew=1.1, ls="none", color=INK2, mec=INK2)
    hs = [handle(O256, label=f"{MODELS[O256][0]} $\\to$ 768"), handle(O512, label=f"{MODELS[O512][0]} $\\to$ 1536"),
          handle(B768), handle(B1536),          # the legend fills column by column
          Line2D([], [], marker="o", mfc=tint(INK2), label="equivariant model at full width", **k),
          Line2D([], [], marker="s", mfc="white", label="base model with 8-view TTA", **k)]
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=0.8)
    legend(fig, hs, 3)
    save(fig, "fig-width-matched")


# numbers of the tables
def tables():
    print("tab:celltyping, mean macro-F1, cell-level 10-fold, training scale (NSCLC2 cords danenberg)")
    rows = [(k, RUNS[k]) for k in SMALLM + LARGEM] + [(k + " + TTA", RUNS_TTA[k]) for k in (B768, B1536)]
    for name, run in rows:
        vals = [cv(coh, run) for coh, _ in COHORTS]
        print(f"  {name:22s}", " ".join("  -  " if v is None else f"{v.mean():.4f}" for v in vals))
    print("\ntab:width-matched, difference of the mean macro-F1 (NSCLC2 cords danenberg), cell-level 10-fold, "
          "training scale")
    for g, items in WM.items():
        (_, _, full), (_, _, proj), (_, _, base), (_, _, tta) = items
        for lab, a, b in (("projected - base", proj, base), ("projected - base+TTA", proj, tta),
                          ("full width - base", full, base), ("full width - base+TTA", full, tta)):
            d = [cv(coh, a).mean() - cv(coh, b).mean() for coh, _ in COHORTS]
            print(f"  {g:14s} {lab:22s}", " ".join(f"{x:+.4f}" for x in d))
    print("\nleave-one-out at selected epochs (Pearson / pooled / MSE paper scale), 40 markers")
    d = loo_table()
    for s, e in ((O256, 79), (O256, 149), (O256, 199), (O512, 19), (O512, 199), (O512 + "_stem4", 199), (B768, 199),
                 (B1536, 199), (B1536 + "_progressive", 199), (B768 + "_progressive", 79)):
        x = d[(d.series == s) & (d.epoch == e)]
        if len(x):
            print(f"  {s:26s} e{e:<3d} {x.pearson.iloc[0]:.4f} / {x.pooled.iloc[0]:.4f} / {x.mse.iloc[0]:.4f}"
                  f"   (raw MSE {x.mse.iloc[0] / PAPER_MSE_SCALE:.5f})")
    print_loo38()


def ma_depth_numbers():
    """The cells of tab:ma-depth (e129 and the final epoch e199, all four arms) and the epochs around them."""
    d = ma_depth_table()
    print("\nstem depth, Pearson per image / pooled / MSE paper scale")
    arms = (B1536 + "_progressive_stem1", B1536 + "_progressive", O512, O512 + "_stem4")
    for e in (79, 129, 159, 199):
        for s in arms:
            x = d[(d.series == s) & (d.epoch == e)]
            print(f"  e{e:<3d} {s:30s} " + (f"{x.pearson.iloc[0]:.4f} / {x.pooled.iloc[0]:.4f} / {x.mse.iloc[0]:.4f}"
                                            if len(x) else "not scored"))
    print("  last epoch per arm: " + ", ".join(f"{s} e{d[d.series == s].epoch.max()}"
                                               for s in (B1536 + "_progressive_stem1_run1",) + arms))


def epoch79_numbers():
    """Values at epoch 79 quoted in the text of sec:exp-ablations: the two one-block runs of ImmuVis-1536 with the
    progressive decoder, and the two non-linearity variants of O2-ImmuVis-256 (no transition non-linearities,
    Fourier-ELU); the reference run of O2-ImmuVis-256 at e79 is in the leave-one-out block of tables()."""
    r = loo_reference()
    print("\nepoch 79, per-image Pearson / raw MSE")
    for m in ("van1536ma1progdec_e79", "van1536ma1s2progdec_e79", "V3f256fourier_e79", "V3f256noact_e79"):
        g = r[r.model == m]
        print(f"  {m:28s} {g.pearson_mean.mean():.4f} / {g.mse_mean.mean():.5f}   pooled {g.pooled_pearson.mean():.4f}")


FIGS = {"loo": fig_loo_pairs, "ma-depth": fig_ma_depth, "celltyping-tta": fig_celltyping_tta,
        "celltyping-perclass": fig_celltyping_perclass, "celltyping-perclass-128m": fig_celltyping_perclass_128m,
        "clinical-scores": fig_clinical_scores, "width-matched": fig_width_matched}


def main():
    global ARGS
    ap = style.add_output_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--only", nargs="*", choices=list(FIGS), help="figures to draw (default: all)")
    ap.add_argument("--tables", action="store_true", help="print the numbers of the tables and exit")
    ap.add_argument("--loo-dir", nargs="+", default=[inputs.under_results("virtual_staining", "per_marker")],
                    help="directories with the per-marker and per-epoch tables of virtual staining "
                         "(default: $THESIS_RESULTS/virtual_staining/per_marker)")
    ap.add_argument("--results-data", default=inputs.under_results("collected", "results_data.json"),
                    help="default: $THESIS_RESULTS/collected/results_data.json")
    ap.add_argument("--perclass-data", default=inputs.under_results("collected", "perclass_data.json"),
                    help="default: $THESIS_RESULTS/collected/perclass_data.json")
    ap.add_argument("--clinical-endpoints", default=inputs.under_results("collected", "clinical_endpoints.csv"),
                    help="default: $THESIS_RESULTS/collected/clinical_endpoints.csv")
    ARGS = ap.parse_args()
    if ARGS.tables:
        tables()
        epoch79_numbers()
        ma_depth_numbers()
        return
    style.setup(ARGS)
    for k in ARGS.only or list(FIGS):
        FIGS[k]()


if __name__ == "__main__":
    main()
