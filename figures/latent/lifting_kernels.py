"""fig:lifting-kernels: the learned lifting convolution of the O2-ImmuVis-256 stem.

Reads lifting_kernels_dump.npz of ``evaluation.latent.lifting_kernels`` (the templates are recomputed with escnn).
  (a) the three template kernels of the 4 x 4 basis (+ marks the kernel centre): a Gaussian ring for the trivial
      component, and the ring times (cos phi, sin phi) and (cos 2 phi, sin 2 phi) for the pairs; a pair is drawn as
      an arrow (psi1) or as a line at half its angle (psi2);
  (b) the learned coefficient of every field and component, and the bias;
  (c) the stem applied to a crop, for the field boxed in (b): trivial output, psi1 output (arrows) and psi2 output
      (lines); the maps are 32 x 32 (stride 2).

    python -m figures.latent.lifting_kernels --results-dir $THESIS_RESULTS/latent --out $THESIS_FIGURES_OUT
"""
import argparse
import math
import os

import numpy as np

from evaluation.latent import common
from evaluation.latent.lifting_kernels import COMP, DUMP, K, S, template_conv, templates
from figures.common import style

import matplotlib.pyplot as plt                       # noqa: E402  (after the backend choice of figures.common.style)
from matplotlib.colors import TwoSlopeNorm            # noqa: E402

CMAP_K = "RdBu_r"


def draw_arrows(ax, img, c0, c1, step=2, color="C0"):
    """Pair (c0, c1) = (row, col) components on an H x H grid, drawn as arrows over the S x S image."""
    H = c0.shape[0]
    sc = S / H
    ax.imshow(img, cmap="Greys", vmin=0, vmax=1, alpha=0.25, interpolation="nearest", extent=(-0.5, S - 0.5, S - 0.5, -0.5))
    m = np.hypot(c0, c1)
    mx = m.max() + 1e-12
    ys, xs = np.mgrid[step // 2:H:step, step // 2:H:step]
    keep = m[ys, xs] > 0.15 * mx
    L = np.sqrt(np.clip(m / mx, 0, 1)) * step * sc * 0.95                     # compressive: weak responses stay visible
    u = (c1 / (m + 1e-12) * L)[ys, xs]
    v = (c0 / (m + 1e-12) * L)[ys, xs]
    ax.quiver((xs * sc + sc / 2 - 0.5)[keep], (ys * sc + sc / 2 - 0.5)[keep], u[keep], v[keep], angles="xy",
              scale_units="xy", scale=1, color=color, width=0.018, headwidth=3.0, headlength=3.6, pivot="mid")
    ax.set_xlim(-0.5, S - 0.5)
    ax.set_ylim(S - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
        s.set_color("0.6")


def draw_lines(ax, img, c0, c1, step=2, color="C3"):
    """Pair (c0, c1) of frequency 2 drawn as a line at half the pair's angle over the S x S image."""
    H = c0.shape[0]
    sc = S / H
    ax.imshow(img, cmap="Greys", vmin=0, vmax=1, alpha=0.25, interpolation="nearest", extent=(-0.5, S - 0.5, S - 0.5, -0.5))
    m = np.hypot(c0, c1)
    mx = m.max() + 1e-12
    ang = 0.5 * np.arctan2(c1, c0)
    for y in range(step // 2, H, step):
        for x in range(step // 2, H, step):
            if m[y, x] < 0.15 * mx:
                continue
            ln = 0.6 * step * sc * math.sqrt(min(m[y, x] / mx, 1.0))
            dy, dx = math.cos(ang[y, x]) * ln, math.sin(ang[y, x]) * ln
            cx, cy = x * sc + sc / 2 - 0.5, y * sc + sc / 2 - 0.5
            ax.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color=color, lw=1.6, solid_capstyle="round")
    ax.set_xlim(-0.5, S - 0.5)
    ax.set_ylim(S - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4)
        s.set_color("0.6")


def draw_template(ax, t, title):
    """A 4 x 4 kernel: heat map of the scalar (width 1) or of the magnitude with the pair drawn in every cell."""
    if t.shape[0] == 1:
        v = np.abs(t[0]).max() + 1e-9
        ax.imshow(t[0], cmap=CMAP_K, vmin=-v, vmax=v, interpolation="nearest")
    else:
        m = np.hypot(t[0], t[1])
        mx = m.max() + 1e-9
        ax.imshow(m, cmap="Greys", vmin=0, vmax=2.2 * mx, interpolation="nearest")
        ys, xs = np.mgrid[0:4, 0:4]
        if title.startswith("$\\psi_{1,1}"):                    # psi1: the pair is a vector, drawn as an arrow
            L = 0.8 / mx
            ax.quiver(xs, ys, t[1] * L, t[0] * L, angles="xy", scale_units="xy", scale=1, color="C0",
                      width=0.025, headwidth=3.5, headlength=4, pivot="mid")
        else:                                               # psi2: an orientation, drawn as a line at half the pair's angle
            ang = 0.5 * np.arctan2(t[1], t[0])
            L = 0.46 * np.sqrt(m / mx)
            for y in range(4):
                for x in range(4):
                    dy, dx = L[y, x] * np.cos(ang[y, x]), L[y, x] * np.sin(ang[y, x])
                    ax.plot([x - dx, x + dx], [y - dy, y + dy], color="C3", lw=2.0, solid_capstyle="round")
    ax.set_xticks(np.arange(-0.5, 4, 1))
    ax.set_yticks(np.arange(-0.5, 4, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(length=0)
    ax.grid(color="0.75", lw=0.5)
    ax.plot(1.5, 1.5, "k+", ms=5, mew=0.8)
    ax.set_title(title, fontsize=7.5, pad=3)


def plot(args):
    tmpl = templates(template_conv())
    d = np.load(os.path.join(args.results_dir, DUMP), allow_pickle=True)
    C, bias, worst, name, cname = d["C"], d["bias"], float(d["worst"]), str(d["name"]), str(d["cname"])
    x, y = d["x"], d["y"]
    print(f"[{name}] max relative residual of filter - coefficient x template: {worst:.1e}")
    # default field: the one whose smallest coefficient among the three shown components is largest
    fld = args.field if args.field is not None else int(np.argmax(np.abs(C[:, [0, 1, 3]]).min(axis=1)))
    print(f"field shown in (c): {fld}")

    fig = plt.figure(figsize=(style.FULL, 4.25))
    gs_ = fig.add_gridspec(2, 1, height_ratios=[0.9, 1.0], hspace=0.30, left=0.045, right=0.99, top=0.945, bottom=0.015)
    top = gs_[0].subgridspec(1, 2, width_ratios=[0.62, 1.63], wspace=0.34)   # room for the row labels of (b)
    ga = top[0].subgridspec(1, 3, wspace=0.2)
    axa = [fig.add_subplot(ga[0, i]) for i in range(3)]
    draw_template(axa[0], tmpl[0], "trivial")
    draw_template(axa[1], tmpl[2], "$\\psi_{1,1}$")
    draw_template(axa[2], tmpl[6], "$\\psi_{1,2}$")
    style.panel(axa[0], "a", dx=-0.25, dy=1.25)

    axb = fig.add_subplot(top[1])
    T = np.concatenate([C, bias[:, None]], axis=1)
    v = np.abs(T).max() + 1e-9
    axb.imshow(T.T, cmap=CMAP_K, norm=TwoSlopeNorm(0, -v, v), aspect="auto", interpolation="nearest")
    for i in range(T.shape[1]):
        for k in range(K):
            axb.text(k, i, f"{T[k, i]:.1f}".replace("-0.0", "0.0").replace("-", "−"),
                     ha="center", va="center", fontsize=7, color="w" if abs(T[k, i]) > 0.55 * v else "k")
    axb.set_yticks(range(6))
    axb.set_yticklabels([c[0] for c in COMP] + ["bias"], fontsize=7)
    axb.set_xticks(range(K))
    axb.set_xticklabels([str(k) for k in range(K)], fontsize=7)
    axb.set_xlabel("field", fontsize=7, labelpad=1)
    axb.tick_params(length=0)
    axb.set_title("learned coefficient of each field and component", fontsize=7.5, pad=3)
    style.panel(axb, "b", dx=-0.17, dy=1.08)
    axb.add_patch(plt.Rectangle((fld - 0.5, -0.5), 1, 6, fill=False, ec="k", lw=1.2))

    gc = gs_[1].subgridspec(1, 4, wspace=0.06)
    axc = [fig.add_subplot(gc[0, i]) for i in range(4)]
    img = x[0, 0]
    axc[0].imshow(img, cmap="Greys", vmin=0, vmax=max(0.3, float(img.max())), interpolation="nearest")
    axc[0].set_title(f"input ({cname})", fontsize=7.5)
    t0 = y[10 * fld]
    v0 = np.abs(t0).max() + 1e-9
    axc[1].imshow(t0, cmap=CMAP_K, vmin=-v0, vmax=v0, interpolation="nearest")
    axc[1].set_title("trivial output", fontsize=7.5)
    a0, a1 = y[10 * fld + 2], y[10 * fld + 3]
    b0, b1 = y[10 * fld + 6], y[10 * fld + 7]
    Mg = 2                                          # border of the output maps left out of the drawing
    for arr in (a0, a1, b0, b1):
        arr[:Mg, :] = 0
        arr[-Mg:, :] = 0
        arr[:, :Mg] = 0
        arr[:, -Mg:] = 0
    draw_arrows(axc[2], img, a0, a1, step=2)
    axc[2].set_title("$\\psi_{1,1}$ output, copy a", fontsize=7.5)
    draw_lines(axc[3], img, b0, b1, step=2)
    axc[3].set_title("$\\psi_{1,2}$ output, copy a", fontsize=7.5)
    for ax in axc:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
            sp.set_color("0.6")
    style.panel(axc[0], "c", dx=-0.1, dy=1.1)
    style.save(fig, "fig-lifting-kernels", args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--field", type=int, default=None, help="field shown in (c); default: largest min |coefficient| "
                                                            "over trivial, psi1 a, psi2 a")
    ap.add_argument("--results-dir", default=common.default_results_dir())
    style.add_output_args(ap)
    args = ap.parse_args()
    style.setup(args)
    plot(args)


if __name__ == "__main__":
    main()
