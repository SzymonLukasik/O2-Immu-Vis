"""fig-invariance-flips: share of downstream predictions that change when the input is rotated by 90 degrees.

A drawing of the numbers of tab:invariance of the thesis; nothing is computed or read here. The numbers are
written in ROWS below; they come from these evaluations:
  cell typing  held-out cells of fold 0 of an image-grouped 5-fold split (11,098 / 11,444 / 10,222 cells in
               IMMUcan Phenotyping / cords / danenberg): O2-ImmuVis-256 with the convolutions in full single
               precision, ImmuVis-768 and its TTA variant (evaluation/invariance/celltyping_rotation.py), the
               published ImmuVis Conv checkpoint (evaluation/invariance/published/) and VirTues
               (evaluation/virtues/);
  clinical     fixed-frame evaluation, linear probe with C = 1, patient-grouped 10-fold, split seeds 42 / 7 / 123,
               7 endpoints, 20,709 predictions per model (evaluation/invariance/clinical_rotation_eval.py and the
               scripts in evaluation/invariance/published/ and evaluation/invariance/clinical_o2/).
The two models with one changed cell are drawn at their exact shares (1 of 11,444 and 1 of 10,222 cells).

    python -m figures.invariance_flips --out DIR
"""
import argparse

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from figures.common import style
from figures.common.theme import GRID, INK, INK2, MODELS, face, label

SMALL = 8
VIRTUES = "#8a5fc0"          # a fourth hue for the one model of another family; not part of the shared theme
# (label, marker, face colour, edge colour, values in % for IMMUcan Phenotyping / cords / danenberg / clinical)
ROWS = [
    (MODELS["o2immuvis_256"][0], "o", *face("o2immuvis_256"), (0.0, 1 / 11444 * 100, 0.0, 0.0)),
    (MODELS["immuvis_768"][0], "s", *face("immuvis_768"), (10.4, 11.6, 16.3, 11.1)),
    (MODELS["immuvis_768"][0] + " + TTA", "s", *face("immuvis_768", "open"), (0.0, 0.0, 1 / 10222 * 100, 0.0)),
    (label("immuvis_conv_published"), "D", *face("immuvis_conv_published"), (10.1, 10.2, 16.9, 4.4)),
    ("VirTues", "v", VIRTUES, VIRTUES, (14.1, 11.2, 19.1, 11.5)),
]
PANELS = [("cell typing", "IMMUcan Phenotyping"), ("cell typing", "cords"), ("cell typing", "danenberg"),
          ("clinical prediction", "7 endpoints")]


def main():
    args = style.add_output_args(argparse.ArgumentParser(description=__doc__.split("\n")[0])).parse_args()
    style.setup(args)
    W = style.FULL
    fig, axes = plt.subplots(1, 4, figsize=(W, 2.45), sharey=True)
    for j, (ax, (task, cohort)) in enumerate(zip(axes, PANELS)):
        for i, (_, mk, mfc, mec, vals) in enumerate(ROWS):
            v = vals[j]
            ax.plot([i, i], [0, v], color=mec, lw=1.6, solid_capstyle="butt", zorder=2)
            ax.plot([i], [v], marker=mk, ms=5.5, mfc=mfc, mec=mec, mew=1.1, ls="none", zorder=3, clip_on=False)
            ax.text(i, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=SMALL, color=INK)
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        ax.set_xlim(-0.6, len(ROWS) - 0.4)
        ax.set_ylim(-0.6, 22.5)
        ax.set_xticks([])
        ax.set_yticks([0, 5, 10, 15, 20])
        ax.yaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=SMALL, colors=INK2, length=2.5)
        ax.spines["bottom"].set_visible(False)
        ax.spines["left"].set_color(INK2)
        if j:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
        ax.set_title(cohort, loc="left", fontsize=9, color=INK, pad=4, x=-0.04)
        ax.text(-0.04, 1.125, task, transform=ax.transAxes, fontsize=SMALL, color=INK2, ha="left", va="bottom")
    axes[0].set_ylabel("predictions that change (%)", fontsize=9, color=INK)
    handles = [Line2D([], [], marker=mk, ms=5.5, mfc=mfc, mec=mec, mew=1.1, color=mec, ls="none", label=lab)
               for lab, mk, mfc, mec, _ in ROWS]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=SMALL, bbox_to_anchor=(0.5, -0.03),
               columnspacing=1.0, handletextpad=0.2, handlelength=1.2, labelcolor=INK, frameon=False)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.82, bottom=0.15, wspace=0.14)
    style.save(fig, "fig-invariance-flips", args)


if __name__ == "__main__":
    main()
