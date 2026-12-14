"""fig-block-ops: the point-wise operations of the equivariant ConvNeXt block at one pixel (illustration).

One pixel of a field type with K = 6 fields. Each field is drawn as a glyph: the trivial component as a disc (red
positive, blue negative, size = magnitude) and the psi1 copy a as an arrow from the disc centre (psi2 and the sign
component are omitted; every operation shown scales them like psi1). Top row of each panel: input; bottom row:
output.
  (a) equivariant pixel normalisation: trivial components centred across the fields, every field scaled by one
      common factor (RMS of the field norms), then a learned gain per field;
  (b) norm non-linearity: each field vector shrunk by its threshold b, zeroed if shorter, direction and component
      ratios unchanged; the grey arrows show what a component-wise ReLU would do: it clips negative components and
      so bends the arrows (and would not commute with rotations);
  (c) trivial gate: a sigmoid of a scalar computed from the trivial components multiplies the whole field;
  (d) the same three operations on a rotated input give the rotated output.
No result file is read.

    python -m figures.block_ops --out DIR
"""
import argparse
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

from figures.common import style

K = 6
TRIV = np.array([1.6, 0.4, -0.3, 1.1, 0.9, -0.8])
ANG = np.radians([20, 70, 135, 200, 250, 320])
LEN = np.array([1.2, 0.5, 0.9, 0.25, 1.5, 0.7])
PSI = np.stack([LEN * np.cos(ANG), LEN * np.sin(ANG)], 1)          # (K, 2)
GAIN = np.array([1.0, 1.3, 0.8, 1.0, 0.7, 1.1])
B = np.array([0.3, 0.3, 0.3, 0.6, 0.3, 0.3])                        # thresholds; field 3 falls below
GATE_W = np.array([0.8, -0.5, 0.3, 0.6, -0.9, 0.4])                 # gate: sigmoid(w . trivial + c)
ARR = "Simple,tail_width=0.7,head_width=2.6,head_length=2.4"


def norms(tr, ps):
    return np.sqrt(tr ** 2 + (ps ** 2).sum(1))


def pln(tr, ps):
    tr = tr - tr.mean()
    s = np.sqrt((norms(tr, ps) ** 2).mean()) + 1e-6
    return GAIN * tr / s, GAIN[:, None] * ps / s


def normact(tr, ps):
    n = norms(tr, ps); f = np.maximum(n - B, 0) / n
    return f * tr, f[:, None] * ps


def gate(tr, ps):
    g = 1 / (1 + np.exp(-(GATE_W * tr + 0.2)))
    return g * tr, g[:, None] * ps, g


def rotate(ps, th):
    c, s = math.cos(th), math.sin(th)
    return ps @ np.array([[c, s], [-s, c]])


def glyphs(ax, tr, ps, y, ghost=None, labels=None):
    for k in range(K):
        x = k * 1.0
        r = 0.07 + 0.2 * min(abs(tr[k]), 2.5) / 2.5
        ax.add_patch(Circle((x, y), r, color="C3" if tr[k] >= 0 else "C0", alpha=0.45, zorder=2))
        if np.hypot(*ps[k]) > 1e-9:
            ax.add_patch(FancyArrowPatch((x, y), (x + 0.8 * ps[k, 0], y + 0.8 * ps[k, 1]), arrowstyle=ARR,
                                         mutation_scale=2.0, color="C0", shrinkA=0, shrinkB=0, zorder=4))
        else:
            ax.plot(x, y, "x", color="C0", ms=5, mew=1.2, zorder=4)
        if ghost is not None and np.hypot(*ghost[k]) > 1e-9:
            ax.add_patch(FancyArrowPatch((x, y), (x + 0.8 * ghost[k, 0], y + 0.8 * ghost[k, 1]), arrowstyle=ARR,
                                         mutation_scale=2.0, color="0.5", alpha=0.7, shrinkA=0, shrinkB=0, zorder=3))
        if labels is not None:
            ax.text(x, y - 0.48, labels[k], fontsize=6.3, ha="center", va="center", color="0.3")


def frame(ax, title, note):
    ax.set_xlim(-0.85, K - 0.2); ax.set_ylim(-1.0, 2.15); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_linewidth(0.4); s.set_color("0.6")
    ax.set_title(title, fontsize=7.5, pad=3)
    ax.text(-0.72, 1.5, "in", fontsize=6.5, color="0.3", va="center", ha="center")
    ax.text(-0.72, 0.4, "out", fontsize=6.5, color="0.3", va="center", ha="center")
    ax.text(0.5 * (K - 1), -0.68, note, fontsize=6.5, color="0.25", ha="center", va="center")


def main():
    args = style.add_output_args(argparse.ArgumentParser(description=__doc__.split("\n")[0])).parse_args()
    style.setup(args)
    fig, axes = plt.subplots(2, 2, figsize=(style.FULL, 3.7)); axes = axes.flatten()
    th = math.radians(60)
    # (a) PLN
    t1, p1 = pln(TRIV, PSI)
    glyphs(axes[0], TRIV, PSI, 1.5); glyphs(axes[0], t1, p1, 0.4)
    frame(axes[0], "(a) pixel normalisation", "centre the trivial parts over the fields;\nscale all fields by one factor; gain per field")
    # (b) norm nonlinearity
    t2, p2 = normact(t1, p1)
    ghost = np.maximum(p1, 0)                                      # component-wise ReLU on the psi1 pair
    glyphs(axes[1], t1, p1, 1.5); glyphs(axes[1], t2, p2, 0.4, ghost=ghost, labels=[f"$b$={b:.1f}" for b in B])
    frame(axes[1], "(b) norm nonlinearity", "shrink each field by $b$, zero it below $b$ ($\\times$);\ngrey: what a component-wise ReLU would do")
    # (c) gate
    t3, p3, g = gate(t2, p2)
    glyphs(axes[2], t2, p2, 1.5); glyphs(axes[2], t3, p3, 0.4, labels=[f"{gi:.2f}" for gi in g])
    frame(axes[2], "(c) trivial gate", "whole field $\\times$ sigmoid of a linear map\nof the trivial parts (number)")
    # (d) rotated input through all three
    tr_r, ps_r = TRIV, rotate(PSI, th)
    a, b_ = pln(tr_r, ps_r); a, b_ = normact(a, b_); a, b_, _ = gate(a, b_)
    glyphs(axes[3], tr_r, ps_r, 1.5); glyphs(axes[3], a, b_, 0.4)
    frame(axes[3], "(d) input rotated by $60^\\circ$, through (a)(b)(c)", "equals the output of (c) turned by $60^\\circ$:\ndiscs unchanged, every arrow turned")
    err = max(np.abs(a - t3).max(), np.abs(b_ - rotate(p3, th)).max())
    fig.subplots_adjust(left=0.01, right=0.995, top=0.93, bottom=0.01, wspace=0.04, hspace=0.3)
    style.save(fig, "fig-block-ops", args)
    print(f"equivariance check of the three operations: max |out(rot in) - rot out(in)| = {err:.1e}")


if __name__ == "__main__":
    main()
