"""fig:latent-rotation-examples: change of the latent of ImmuVis-768 under a rotation of the input, tile by tile.

Reads the result files of ``evaluation.latent.latent_rotation_scan`` (scan tables of both cohorts, the per-channel
arrays, the picks and the examples). Rows (a)-(c): the tiles at the 5th, 50th and 95th percentile of the measure
for the rotation by 90 degrees: input tile, one channel of its latent, the same channel for the rotated input after
rotating back, their absolute difference, and the difference over all channels at each position for ImmuVis-768
and O2-ImmuVis-256. (d) distribution of the measure over the kept tiles, (e) relative change of the mean-pooled
latent; the three tiles are marked.

    python -m figures.latent.latent_rotation_examples --results-dir $THESIS_RESULTS/latent --out $THESIS_FIGURES_OUT

--neighbours draws every tile with its eight neighbours (not the thesis form).
"""
import argparse
import json
import os

import numpy as np

from evaluation.latent import common
from evaluation.latent.latent_rotation_scan import MEASURE, exclusions, read_scan
from figures.common import style
from figures.common import theme as mt

import matplotlib.pyplot as plt                       # noqa: E402  (after the backend choice of figures.common.style)

VAN, EQV = mt.label("immuvis_768"), mt.label("o2immuvis_256")


def _rgb(a):
    a = a.astype(np.float32)
    a = np.clip(a / np.maximum(np.percentile(a.reshape(3, -1), 99.5, axis=1)[:, None, None], 1e-6), 0, 1)
    return np.moveaxis(a, 0, -1)


def _emap(D, L, tot):
    """Change over all channels at each position, relative to the spread of the latent over the image's grid."""
    return np.linalg.norm(D - L, axis=0) / tot


def _channel(results_dir):
    """The channel shown: median error among the channels with above-median spatial spread, over all kept tiles of
    the scan, rot90."""
    df = read_scan(results_dir)
    keep, _ = exclusions(df)
    num, den = [], []
    for c in ("cords", "danenberg"):
        f = os.path.join(results_dir, f"latent_rotation_scan_{c}_chan.npz")
        if os.path.exists(f):
            z = np.load(f)
            num.append(z["chan_num_rot90"])
            den.append(z["chan_den"])
    num, den = np.concatenate(num)[keep], np.concatenate(den)[keep]
    sd = np.sqrt(den.sum(0) / (64 * len(den)))
    e = np.sqrt(num.sum(0) / np.maximum(den.sum(0), 1e-12))
    cand = np.flatnonzero((sd >= np.median(sd)) & np.isfinite(e))
    k = int(cand[np.argsort(e[cand])[len(cand) // 2]])
    return k, e


def plot(args):
    rd = args.results_dir
    P = [p_ for p_ in json.load(open(os.path.join(rd, "latent_rotation_scan_picks.json")))["picks"] if p_["kind"].startswith("p")]
    z = np.load(os.path.join(rd, "latent_rotation_scan_examples.npz"), allow_pickle=True)
    kinds = [str(x) for x in z["kinds"]]
    k, e_scan = _channel(rd)
    print(f"ImmuVis channel {k}: scan error {e_scan[k]:.3f} (median over channels {np.nanmedian(e_scan):.3f})")
    df = read_scan(rd)
    keep, _ = exclusions(df)
    K = df[keep]
    fig = plt.figure(figsize=(style.FULL, 6.0))
    outer = fig.add_gridspec(2, 1, height_ratios=[3.25, 1.0], hspace=0.20, left=0.085, right=0.985, top=0.945, bottom=0.075)
    gsp = outer[0].subgridspec(3, 6, hspace=0.22, wspace=0.16)
    gsh = outer[1].subgridspec(1, 2, wspace=0.24)
    ent = [kinds.index(p_["kind"]) for p_ in P]       # entries of the examples file, looked up by kind
    # the measured tile alone (128 px of input, 8 x 8 positions of the latent), or with its neighbours; the colour
    # scales are taken over what is drawn
    nb = args.neighbours
    W8 = (slice(None), slice(None)) if nb else (slice(8, 16), slice(8, 16))
    chan = [(z[f"{j}_vL"][k][W8], z[f"{j}_vD"][k][W8]) for j in ent]
    cmax = max(np.abs(a).max() for pair in chan for a in pair)
    emaps = [(_emap(z[f"{j}_vD"], z[f"{j}_vL"], z[f"{j}_vL_tot"])[W8], _emap(z[f"{j}_eD"], z[f"{j}_eL"], z[f"{j}_eL_tot"])[W8])
             for j in ent]
    emax = max(ev.max() for ev, _ in emaps)
    cols = ["input, 3 x 3 tiles" if nb else "input tile\n(128 px)", f"channel {k}", "rotated input,\nlatent rotated back",
            "|difference|", f"{VAN},\nall channels", f"{EQV},\nall channels"]
    rowname = {5: "low", 50: "median", 95: "high"}
    for r, (p_, j) in enumerate(zip(P, ent)):
        ax = [fig.add_subplot(gsp[r, c]) for c in range(6)]
        rgb = _rgb(z[f"{j}_rgb"])
        if nb:
            ax[0].imshow(rgb)
            ax[0].add_patch(plt.Rectangle((127.5, 127.5), 128, 128, fill=False, ec="w", lw=0.8))
        else:
            ax[0].imshow(rgb[128:256, 128:256])
        L, D = chan[r]
        for a, m_ in ((ax[1], L), (ax[2], D)):
            a.imshow(m_, cmap="RdBu_r", vmin=-cmax, vmax=cmax, interpolation="nearest")
        ax[3].imshow(np.abs(D - L), cmap="magma", vmin=0, vmax=cmax, interpolation="nearest")
        ev, ee = emaps[r]
        ax[4].imshow(ev, cmap="magma", vmin=0, vmax=emax, interpolation="nearest")
        ax[5].imshow(ee, cmap="magma", vmin=0, vmax=emax, interpolation="nearest")
        if nb:
            for c in range(1, 6):
                ax[c].add_patch(plt.Rectangle((7.5, 7.5), 8, 8, fill=False, ec="0.6", lw=0.6, ls="--"))
        for a in ax:
            a.set_xticks([])
            a.set_yticks([])
        ax[4].set_xlabel(f"relative change {p_[MEASURE]:.2f}", fontsize=6.5, labelpad=2)
        ax[5].set_xlabel(f"largest value {ee.max():.0e}".replace("e-0", "e-"), fontsize=6.5, labelpad=2)
        q = int(p_["kind"][1:])
        ax[0].set_ylabel(f"{rowname[q]} change\n({q}th pct.)\n{p_['cohort']}", fontsize=7)
        if r == 0:
            for a, t in zip(ax, cols):
                a.set_title(t, fontsize=7)
        style.panel(ax[0], "abc"[r], dx=-0.36)
    for c, (meas, xl) in enumerate([(MEASURE, "change of the latent, relative to its variation over the tile"),
                                    ("pooled_rel_l2_mean", "relative change of the mean-pooled latent")]):
        ax = fig.add_subplot(gsh[0, c])
        v = K[meas].to_numpy()
        bins = np.linspace(np.percentile(v, 0.1), np.percentile(v, 99.9), 50)
        ax.hist(v, bins=bins, color=mt.colour("immuvis_768"), alpha=0.6, weights=np.ones_like(v) / len(v))
        for n_, p_ in enumerate(P):        # the three tiles, named by their rows: the pooled measure orders them differently
            ax.axvline(p_[meas], color="k", lw=0.8, ls=":")
            ax.text(p_[meas], 0.98, f"({'abc'[n_]}) ", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=7)
        ax.set_xlabel(xl, fontsize=7)
        ax.tick_params(labelsize=6)
        if c == 0:
            ax.set_ylabel("fraction of tiles", fontsize=7)
        style.panel(ax, "de"[c], dx=-0.13)
    style.save(fig, "fig-latent-rotation-examples", args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=common.default_results_dir())
    ap.add_argument("--neighbours", action="store_true", help="show each tile with its eight neighbours")
    style.add_output_args(ap)
    args = ap.parse_args()
    style.setup(args)
    plot(args)


if __name__ == "__main__":
    main()
