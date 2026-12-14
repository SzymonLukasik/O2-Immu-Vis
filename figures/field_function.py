"""fig-field-function: one fibre of the latent field type as a band-limited function on O(2) (illustration).

The ten numbers of one example fibre z, drawn as two scalars and four 2-vectors, the curve each of them adds on the
two sheets of O(2) (rotations r_theta, solid; reflections r_theta s, dashed), and their sum h_z. (a) the trivial
component and the first copies of psi_{1,1} and psi_{1,2} add the same curve to both sheets; (b) the sign component
and the second copies add curves of opposite sign. The curves are computed with escnn (bl_regular_representation(2)
of O(2) and the sampling kernel of its FourierPointwise non-linearity), so the figure follows the model's own
convention. No result file is read.

    python -m figures.field_function --out DIR
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from escnn import gspaces
from escnn.nn.modules.nonlinearities.fourier import _build_kernel
from matplotlib.lines import Line2D

from figures.common import style
from figures.common.theme import GRID, INK, INK2

W = 6.10
ROT, REF = "#104281", "#c2410c"            # rotation sheet (solid), reflection sheet (dashed)
gs = gspaces.flipRot2dOnR2(N=-1, maximum_frequency=2)
G = gs.fibergroup
rep = G.bl_regular_representation(2)
kern = _build_kernel(G, [(0, 0), (1, 0), (1, 1), (1, 2)])
kern = kern / np.linalg.norm(kern)
TH = np.linspace(0, 2 * np.pi, 361)
SHEET = {s: np.stack([(rep(G.element((s, float(t)))) @ kern).ravel() for t in TH]) for s in (0, 1)}   # h(g) = SHEET @ z
Z = np.array([0.9, 0.35, -0.55, 0.85, 0.5, 0.3, 0.3, -0.45, 0.25, 0.2])   # example fibre


def deg_axis(ax, labels=True):
    ax.set_xlim(0, 2 * np.pi)
    ax.set_xticks([0, np.pi, 2 * np.pi])
    ax.set_xticklabels([r"$0$", r"$180^\circ$", r"$360^\circ$"] if labels else [])
    ax.tick_params(labelsize=7, colors=INK2, length=2)
    ax.axhline(0, color=INK2, lw=0.5, zorder=1)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)


def sheets(ax, z, lw=1.5, alpha=1.0):
    ax.plot(TH, SHEET[0] @ z, color=ROT, lw=lw, alpha=alpha, zorder=3)
    ax.plot(TH, SHEET[1] @ z, color=REF, lw=lw, ls=(0, (4, 2)), alpha=alpha, zorder=3)


def fig_function(args):
    """The ten stored numbers of one fibre as two scalars and four vectors, the curve each of them adds on the two sheets,
    and the sum. Left block: trivial and the first copies (the same on both sheets); right block: sign and the second
    copies (opposite signs on the two sheets)."""
    H = 4.55
    comps = {  # key: (channels, name, kind)
        "t": ((0,), r"$\psi_{0,0}$ (trivial)", "scalar"), "s": ((1,), r"$\psi_{1,0}$ (sign)", "scalar"),
        "1a": ((2, 3), r"$\psi_{1,1}$, copy a", "arrow"), "1b": ((4, 5), r"$\psi_{1,1}$, copy b", "arrow"),
        "2a": ((6, 7), r"$\psi_{1,2}$, copy a", "axis"), "2b": ((8, 9), r"$\psi_{1,2}$, copy b", "axis")}
    blocks = [("t", "1a", "2a"), ("s", "1b", "2b")]
    part = {}
    for key, (ch, _, _) in comps.items():
        zz = np.zeros(10)
        zz[list(ch)] = Z[list(ch)]
        part[key] = (SHEET[0] @ zz, SHEET[1] @ zz)
    c = sum(part[k][0] for k in blocks[0])
    d = sum(part[k][0] for k in blocks[1])
    for k in blocks[0]:                                              # first copies and trivial: the same on both sheets
        assert np.allclose(part[k][0], part[k][1])
    for k in blocks[1]:                                              # second copies and sign: opposite signs
        assert np.allclose(part[k][0], -part[k][1])
    assert np.allclose(SHEET[0] @ Z, c + d) and np.allclose(SHEET[1] @ Z, c - d)
    vmax = 1.12 * max(np.abs(p[0]).max() for p in part.values())
    rmax = max(np.hypot(*Z[[2, 3]]), np.hypot(*Z[[4, 5]]), np.hypot(*Z[[6, 7]]), np.hypot(*Z[[8, 9]]), abs(Z[0]), abs(Z[1]))

    fig = plt.figure(figsize=(W, H))
    gw = 0.078                                                       # glyph box (figure fraction of the width), square
    gh = gw * W / H
    rows_y = [0.775, 0.615, 0.455]
    for b, keys in enumerate(blocks):
        xl = 0.012 + 0.505 * b
        xg, xc, wc = xl + 0.128, xl + 0.128 + gw + 0.022, 0.255
        fig.text(xl, 0.945, ["(a) what the two sheets share", "(b) what differs between the two sheets"][b], fontsize=9,
                 color=INK, ha="left", va="bottom")
        for r, key in enumerate(keys):
            ch, name, kind = comps[key]
            y = rows_y[r]
            vals = Z[list(ch)]
            txt = name + "\n" + (f"${vals[0]:.2f}$" if len(ch) == 1 else f"$({vals[0]:.2f},\\ {vals[1]:.2f})$")
            fig.text(xl, y + gh / 2, txt, fontsize=7.3, color=INK, ha="left", va="center", linespacing=1.5)
            ax = fig.add_axes([xg, y, gw, gh])                        # the stored number(s) as a disc, an arrow or an axis
            ax.set_xlim(-1.15, 1.15); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, ec=GRID, lw=0.7))
            if kind == "scalar":
                ax.add_patch(plt.Circle((0, 0), abs(vals[0]) / rmax, fc=INK if vals[0] > 0 else "white", ec=INK, lw=0.9))
                marks = []
            else:
                beta = np.arctan2(vals[1], vals[0])                   # angle from the upward direction, counter-clockwise
                L = np.hypot(*vals) / rmax
                ang = beta if kind == "arrow" else beta / 2
                dx, dy = -L * np.sin(ang), L * np.cos(ang)
                ax.plot([0, 0], [0, 1.0], color=GRID, lw=0.7)         # the reference direction (up)
                if kind == "arrow":
                    ax.annotate("", xy=(dx, dy), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3,
                                                                              shrinkA=0, shrinkB=0, mutation_scale=7))
                    marks = [ang % (2 * np.pi)]
                else:
                    ax.plot([-dx, dx], [-dy, dy], color=INK, lw=1.6, solid_capstyle="round")
                    marks = [ang % (2 * np.pi), (ang + np.pi) % (2 * np.pi)]
            ax = fig.add_axes([xc, y, wc, gh])                        # the curve it adds, on both sheets
            ax.plot(TH, part[key][0], color=ROT, lw=1.4, zorder=3)
            ax.plot(TH, part[key][1], color=REF, lw=1.4, ls=(0, (4, 2)), zorder=4)
            deg_axis(ax, labels=(r == 2))
            ax.set_ylim(-vmax, vmax)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            if marks:                                                # the direction of the arrow / of the axis on the theta axis
                ax.plot(marks, [-vmax] * len(marks), ls="none", marker="^", ms=4.5, mfc=INK, mec=INK, clip_on=False, zorder=6)
                if key.endswith("a"):                                 # first copies: the curve peaks there
                    for m in marks:
                        assert abs(np.interp(m, TH, part[key][0]) - part[key][0].max()) < 1e-3
                else:                                                # second copies: the curve crosses zero there
                    for m in marks:
                        assert abs(np.interp(m, TH, part[key][0])) < 1e-2 * vmax
            if r == 2:
                ax.set_xlabel(r"turn $\theta$", fontsize=7.5, color=INK2, labelpad=1)
    ax = fig.add_axes([0.075, 0.085, 0.50, 0.215])
    sheets(ax, Z)
    deg_axis(ax)
    ax.set_xlabel(r"turn $\theta$", fontsize=7.5, color=INK2, labelpad=1)
    ax.set_ylim(min((c + d).min(), (c - d).min()) - 0.08, max((c + d).max(), (c - d).max()) + 0.08)
    fig.text(0.012, 0.325, "(c) the six curves added: one function on the two sheets", fontsize=9, color=INK, ha="left",
             va="bottom")
    fig.legend(handles=[Line2D([], [], color=ROT, lw=1.5, label=r"rotation sheet $h(r_\theta)$ = (a) + (b)"),
                        Line2D([], [], color=REF, lw=1.5, ls=(0, (4, 2)), label=r"reflection sheet $h(r_\theta s)$ = (a) $-$ (b)"),
                        Line2D([], [], color=INK, lw=0, marker="^", ms=4.5, label="direction of the arrow or of the axis")],
               fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(0.60, 0.19), handlelength=2.2, labelspacing=0.9)
    style.save(fig, "fig-field-function", args, dpi=220)


def main():
    args = style.add_output_args(argparse.ArgumentParser(description=__doc__.split("\n")[0])).parse_args()
    style.setup(args)
    fig_function(args)


if __name__ == "__main__":
    main()
