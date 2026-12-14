"""fig-loo-per-marker: virtual staining per marker, O2-ImmuVis-512 with four and with one stem block against
ImmuVis-1536 (pixel-shuffle decoder, the base model of the downstream tasks), all at epoch 199, on the 40 markers of
the held-out SCCHN1 (hn) panel.

Per marker: per-image Pearson (mean over the 149 images), pooled Pearson and MSE, drawn as the difference to the
base model (MSE as the relative change); rows sorted by the per-image difference of the four-block model. Printed:
mean and median difference, number of markers on which each model is better, and the paired two-sided Wilcoxon
signed-rank p over the 40 markers.

Inputs (per-marker tables of evaluation/virtual_staining/run_validation.py, aggregated per marker as in
evaluation/virtual_staining/aggregate.py), found by name in --loo-dir:
  athena_loo_per_marker_by_epoch_V3ma4_2026-12-03.csv    four stem blocks, rows of epoch 199
  athena_loo_per_marker_reference_2026-10-22.csv         models V3_e199 (one stem block), van1536pxshuf_e199

    python -m figures.loo_per_marker --out DIR [--loo-dir DIR ...]
"""
import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import wilcoxon

from figures.common import inputs, style
from figures.common.theme import GRID, INK, INK2, MODELS, face

REF = "athena_loo_per_marker_reference_2026-10-22.csv"
STEM4 = "athena_loo_per_marker_by_epoch_V3ma4_2026-12-03.csv"


def load(f, **where):
    d = {}
    for x in csv.DictReader(open(f)):
        if any(x[k] != v for k, v in where.items()):
            continue
        d[x["marker"]] = (float(x["pearson_mean"]), float(x["pooled_pearson"]), float(x["mse_mean"]))
    assert len(d) == 40, (f, where, len(d))
    return d


def main():
    ap = style.add_output_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--loo-dir", nargs="+", default=[inputs.under_results("virtual_staining", "per_marker")],
                    help="directories with the per-marker tables (default: $THESIS_RESULTS/virtual_staining/per_marker)")
    args = ap.parse_args()
    dirs = [inputs.require(d, "--loo-dir") for d in args.loo_dir]
    style.setup(args)
    ref = inputs.find(dirs, REF)
    ma4, eq, base = (load(inputs.find(dirs, STEM4), epoch="199"), load(ref, model="V3_e199"),
                     load(ref, model="van1536pxshuf_e199"))
    mk = sorted(base)
    assert sorted(ma4) == mk and sorted(eq) == mk
    A, E, B = (np.array([d[m] for m in mk]) for d in (ma4, eq, base))

    def diff(X):
        return np.stack([X[:, 0] - B[:, 0], X[:, 1] - B[:, 1], 100 * (X[:, 2] - B[:, 2]) / B[:, 2]], 1)
    dA, dE = diff(A), diff(E)
    for name, X, d in (("four blocks", A, dA), ("one block", E, dE)):
        for j, (lab, sgn) in enumerate((("per-image r", 1), ("pooled r", 1), ("MSE", -1))):
            raw = X[:, j] - B[:, j]
            print(f"{name:11s} {lab:11s}: mean {raw.mean():+.4f}, median {np.median(raw):+.4f}, better on {(sgn * raw > 0).sum()}/40, "
                  f"Wilcoxon p = {wilcoxon(raw).pvalue:.1e}" + (f", relative change median {np.median(d[:, 2]):+.1f} %" if j == 2 else ""))
    order = np.argsort(dA[:, 0])
    y = np.arange(len(mk))

    fig, axs = plt.subplots(1, 3, figsize=(style.FULL, 5.9), sharey=True)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.93, bottom=0.07, wspace=0.07)
    xl = ("per-image Pearson, difference", "pooled Pearson, difference", "MSE, relative change [%]")
    for j, ax in enumerate(axs):
        ax.axvline(0, color=MODELS["immuvis_1536"][1], lw=1.0, zorder=1)
        for yy in y:
            ax.axhline(yy, color=GRID, lw=0.4, zorder=0)
        mfc, mec = face("o2immuvis_512", "open")
        ax.plot(dE[order, j], y, ls="none", marker="o", ms=3.4, mfc=mfc, mec=mec, mew=0.9, zorder=2)
        mfc, mec = face("o2immuvis_512", "full")
        ax.plot(dA[order, j], y, ls="none", marker="o", ms=3.6, mfc=mfc, mec=mec, mew=0.9, zorder=3)
        ax.set_xlabel(xl[j], fontsize=7.5, color=INK2)
        ax.tick_params(labelsize=7, length=2)
        ax.set_ylim(-0.7, len(mk) - 0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        style.panel(ax, "abc"[j], dx=0.06, dy=1.005)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([mk[i] for i in order], fontsize=7)
    for ax in axs[1:]:
        ax.tick_params(axis="y", length=0)
    eq = MODELS["o2immuvis_512"][0]
    h = [Line2D([], [], ls="none", marker="o", ms=3.6, mfc=face("o2immuvis_512", "full")[0],
                mec=face("o2immuvis_512", "full")[1], label=f"{eq}, four stem blocks"),
         Line2D([], [], ls="none", marker="o", ms=3.4, mfc="white", mec=face("o2immuvis_512", "open")[1],
                label=f"{eq}, one stem block"),
         Line2D([], [], color=MODELS["immuvis_1536"][1], lw=1.0, label=MODELS["immuvis_1536"][0])]
    fig.legend(handles=h, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.58, 1.0),
               handletextpad=0.4, columnspacing=1.6, labelcolor=INK)
    style.save(fig, "fig-loo-per-marker", args)


if __name__ == "__main__":
    main()
