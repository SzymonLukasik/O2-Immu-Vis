"""fig:equivariance-sweep: equivariance error of the trained models against the rotation angle of the input.

Reads the result file of ``evaluation.latent.equivariance_sweep``. One panel per level of the network, each with
its own vertical scale:
    e = ||f(R x) - law[R f(x)]|| / ||f(x) - mean||   inside the disc.
Dashed: the level's own map rotated forward and back (two interpolations of the map). Line: median over the
crops; band: quartiles. The base model is drawn on top.

    python -m figures.latent.equivariance_sweep --results-dir $THESIS_RESULTS/latent --out $THESIS_FIGURES_OUT

Output: fig-equivariance-sweep.pdf (other internal sizes and smoothed inputs get a suffix).
"""
import argparse

import numpy as np

from evaluation.latent import common
from evaluation.latent.equivariance_sweep import BASE_TAG, EQ_TAG, load, rel
from figures.common import style
from figures.common import theme as mt

import matplotlib.pyplot as plt                       # noqa: E402  (after the backend choice of figures.common.style)
from matplotlib.lines import Line2D                   # noqa: E402

THEME = {EQ_TAG: "o2immuvis_256", BASE_TAG: "immuvis_768"}   # result tag -> model key of the theme
MODELS = [BASE_TAG, EQ_TAG]
FRONT = BASE_TAG                                      # drawn on top of the other model
LEVELS = [("feat0", "marker-agnostic stage"), ("feat1", "stage 1"), ("feat2", "stage 2"), ("latent", "latent")]


def colour(tag):
    return mt.colour(THEME[tag])


def label(tag):
    return mt.label(THEME[tag])


def wrap(ang, y):
    """Close the circle: repeat the value of 0 at 360 when the sweep covers the full turn."""
    if ang[-1] + (ang[1] - ang[0]) >= 360 - 1e-6:
        return np.append(ang, 360.0), np.concatenate([y, y[..., :1]], -1)
    return ang, y


def curve(ax, ang, v, key, ref=False):
    a, v = wrap(ang, v)
    med = np.nanmedian(v, 0)
    z = 0.5 if key == FRONT else 0.0
    if ref:
        ax.plot(a, med, color=colour(key), lw=0.9, ls=(0, (3, 2)), zorder=2 + z)
        return med
    lo, hi = np.nanpercentile(v, 25, 0), np.nanpercentile(v, 75, 0)
    ax.fill_between(a, lo, hi, color=colour(key), alpha=0.18, lw=0, zorder=1 + z)
    ax.plot(a, med, color=colour(key), lw=1.4, zorder=3 + z)
    return med


def mark90(ax, ang, v, key):
    """Open markers on the median at 90, 180, 270 degrees; returns the largest of these medians."""
    idx = [i for i, a in enumerate(ang) if a > 0 and abs(a / 90 - round(a / 90)) < 1e-9]
    if not idx:
        return np.nan
    med = np.nanmedian(v, 0)[idx]
    ax.plot(ang[idx], med, ls="none", marker="o", ms=3.2, mfc="white", mec=colour(key), mew=0.9, zorder=6, clip_on=False)
    return float(np.nanmax(med))


def sci(v):
    e = int(np.floor(np.log10(v)))
    return rf"${v / 10 ** e:.0f}\cdot10^{{{e}}}$"


def style_axes(ax, ang):
    full = ang[-1] > 180
    ax.set_xlim(0, 360 if full else ang[-1])
    ax.set_xticks(np.arange(0, 361, 90) if full else np.arange(0, ang[-1] + 1, 15 if ang[-1] <= 90 else 45))
    ax.grid(True, color=mt.GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7, colors=mt.INK2, length=2)
    for s in ax.spines.values():
        s.set_color(mt.INK2)
        s.set_linewidth(0.6)


def plot(args):
    """Five panels on a 2 x 3 grid, each with its own vertical scale; legend in the sixth cell."""
    d, _ = load(args.results_dir, args.internal, args.smooth)
    ang = d["angles"].astype(float)
    panels = LEVELS + [("recon", "reconstruction")]
    fig, axes = plt.subplots(2, 3, figsize=(style.FULL, 3.7))
    flat = axes.ravel()
    worst = 0.0                                       # largest median of the equivariant model at 90, 180, 270
    for ax, (lev, title) in zip(flat, panels):
        for key in MODELS:
            curve(ax, ang, rel(d, key, lev, "num_ref_map"), key, ref=True)
            curve(ax, ang, rel(d, key, lev, "num"), key)
        worst = max(worst, mark90(ax, ang, rel(d, EQ_TAG, lev, "num"), EQ_TAG))
        ax.set_title(title, fontsize=8, color=mt.INK)
        style_axes(ax, ang)
        ax.set_ylim(0, None)
    for ax in axes[:, 0]:
        ax.set_ylabel("error of the feature map", fontsize=8, color=mt.INK)
    lg = flat[-1]
    lg.axis("off")
    handles = [Line2D([], [], color=colour(k), lw=1.4, label=label(k)) for k in MODELS]
    handles += [Line2D([], [], color=mt.INK2, lw=0.9, ls=(0, (3, 2)), label="the map rotated forward\nand back; same colours")]
    if np.isfinite(worst):
        handles += [Line2D([], [], ls="none", marker="o", ms=3.2, mfc="white", mec=colour(EQ_TAG), mew=0.9,
                           label=f"{label(EQ_TAG)} at 90, 180, 270:\nat most {sci(worst)}")]
    lg.legend(handles=handles, loc="center left", bbox_to_anchor=(-0.12, 0.5), fontsize=7.5, frameon=False,
              handlelength=1.6, borderaxespad=0, labelspacing=0.8)
    fig.supxlabel("rotation of the input (degrees)", fontsize=8, color=mt.INK)
    fig.tight_layout(pad=0.3, w_pad=1.0, h_pad=1.0)
    name = "fig-equivariance-sweep" + ("" if args.internal == 64 else f"-i{args.internal}") \
        + (f"-s{args.smooth:g}" if args.smooth else "")
    style.save(fig, name, args, dpi=220)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--internal", type=int, default=64)
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--results-dir", default=common.default_results_dir())
    style.add_output_args(ap)
    args = ap.parse_args()
    style.setup(args)
    plot(args)


if __name__ == "__main__":
    main()
