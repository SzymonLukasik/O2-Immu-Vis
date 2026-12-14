"""fig-hyperkernel-comparison: the encoder hyperkernel of the base model and of the equivariant model as one
operation on the feature map (illustration).

(a) base model: the stem gives scalar channels per marker; the 1x1 kernel of one output channel is put together
    from one generated group per marker; every entry is free.
(b) equivariant model, one output field: the matrix of the 1x1 map onto it, one 10 x 10 block per input field
    (two blocks drawn, then dots). Per block 10 free numbers (a, b, A_ij, B_ij; primed in the second block: a
    different set), 90 entries fixed to zero. The framed row is the row drawn in (c).
(c) equivariant model: the stem gives fields of 10 slices per marker; the generated 1x1 kernel of one output slice
    (first component of the first psi_{1,1} copy of an output field) still reaches every marker and every field,
    but in each field only two entries may be non-zero: the first component of the two psi_{1,1} copies.

Drawn smaller than the model: 2 markers, 4 of the 16 channels per marker in (a), 2 of the 16 fields per marker in
(c). The zero pattern of (b) is the one escnn gives for R2Conv(rho, rho, kernel_size=1), rho =
bl_regular_representation(2) of O(2); --check recomputes it with escnn, for one and for two input fields, compares
it with the pattern drawn and exits with status 0 if they agree. No result file is read.

    python -m figures.hyperkernel_comparison --out DIR
    python -m figures.hyperkernel_comparison --check
"""
import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from figures.common import style
from figures.common.theme import FAMILY, INK, INK2

W, H = 61.0, 63.8            # drawing units of 0.1 in: the figure is 6.10 in wide
EQ, BASE = FAMILY["equivariant"][0], FAMILY["base"][0]

# slice colours: hue = frequency, lightness = copy. Worst pair of the six: OKLab distance 16 (normal vision),
# 8.7 under simulated protanopia / deuteranopia (Machado et al. matrices); the order of the slices is fixed too.
C_BASE = "#ef9a72"
COMP = [("#3a3a3a", r"$\psi_{0,0}$"), ("#e3b000", r"$\psi_{1,0}$"),
        ("#1f5fa8", r"$\psi_{1,1}$, copy 1"), ("#8fc1ea", r"$\psi_{1,1}$, copy 2"),
        ("#1a936f", r"$\psi_{1,2}$, copy 1"), ("#c6ecc0", r"$\psi_{1,2}$, copy 2")]
SLICE = [0, 1, 2, 2, 3, 3, 4, 4, 5, 5]           # slice of a field -> entry of COMP
FIELD = [COMP[i][0] for i in SLICE]
DARK = {"#3a3a3a", "#1f5fa8", "#1a936f"}         # fills that take white text
ZERO, ZERO_EC = "white", "#b9b6b0"
ROW = 2                                          # the output slice drawn in (c): first component of psi_{1,1}, copy 1

# the 10 x 10 map between two fields: entry name per (row, column); everything else is zero
ENTRY = {(0, 0): "a", (1, 1): "b"}
for _o, _n in ((2, "A"), (6, "B")):
    for _i in range(2):
        for _j in range(2):
            for _d in range(2):
                ENTRY[(_o + 2 * _i + _d, _o + 2 * _j + _d)] = f"{_n}_{{{_i + 1}{_j + 1}}}"
NONZERO = sorted(c for (r, c) in ENTRY if r == ROW)   # columns read by the output slice ROW: [2, 4]
NBLOCK = 2                                       # input fields drawn in (b)


def primed(name, k):
    """entry name in the block of input field k: the numbers of every block are a different set."""
    if k == 0:
        return name
    head, _, sub = name.partition("_")
    return head + (f"_{sub}" if sub else "") + "^{" + "\\prime" * k + "}"


def stack(ax, x, y, s, colors, dx, dy, gaps=None, lw=0.3):
    """Slices s x s, front slice at (x, y), each next one shifted by (dx, dy); gaps: {index: extra shift after it}."""
    gaps = gaps or {}
    pos, off = [], 0.0
    for i in range(len(colors)):
        pos.append((x + (i + off) * dx, y + (i + off) * dy))
        off += gaps.get(i, 0.0)
    for i in reversed(range(len(colors))):
        ax.add_patch(Rectangle(pos[i], s, s, fc=colors[i], ec=INK, lw=lw, zorder=10 + len(colors) - i))
    return pos


def label_group(ax, pos, s, first, last, text):
    """Label above the free top-left corner of a group of slices, with a short leader."""
    x, y = pos[first][0], pos[first][1] + s
    xm = (pos[first][0] + pos[last][0]) / 2
    ym = (pos[first][1] + pos[last][1]) / 2 + s
    ax.plot([xm, xm - 0.9], [ym + 0.1, ym + 1.0], color=INK2, lw=0.5, zorder=60)
    ax.text(xm - 1.05, ym + 1.0, text, fontsize=6.5, color=INK, ha="right", va="center", zorder=60)
    return x, y


def cells(ax, x, y, c, fills, lw=0.4):
    for i, f in enumerate(fills):
        ax.add_patch(Rectangle((x + i * c, y), c, c, fc=f, ec=ZERO_EC if f == ZERO else INK, lw=lw,
                               zorder=6 if f == ZERO else 7))


def op(ax, x, y, sym):
    ax.text(x, y, sym, fontsize=13, ha="center", va="center", color=INK)


def letter(ax, x, y, s, title):
    ax.text(x, y, f"({s})", fontsize=9, fontweight="bold", ha="left", va="baseline", color=INK)
    ax.text(x + 2.6, y, title, fontsize=8, ha="left", va="baseline", color=INK)


def note(ax, x, y, text, **kw):
    ax.text(x, y, text, fontsize=6.5, color=INK2, ha=kw.pop("ha", "center"), va=kw.pop("va", "top"), linespacing=1.15, **kw)


def panel_base(ax, y0):
    s, dx, dy, d = 7.0, 0.45, 0.26, 4
    x = 4.0
    pos = stack(ax, x, y0, s, [C_BASE] * (2 * d), dx, dy, gaps={d - 1: 2.6})
    for k, m in enumerate(("CD3", "Ecad")):
        label_group(ax, pos, s, d * k, d * k + d - 1, m)
    note(ax, x + s / 2, y0 - 0.6, "stem output:\nscalar channels")
    yc = y0 + s / 2 + 0.9
    op(ax, 17.6, yc, r"$\ast$")
    c, kx = 1.5, 22.6
    for k, m in enumerate(("Ecad", "CD3")):          # upper row = the marker at the back of the stack
        ky = yc + 0.35 - k * (c + 0.7)
        cells(ax, kx, ky, c, [C_BASE] * d)
        ax.text(kx - 0.45, ky + c / 2, m, fontsize=6.5, color=INK, ha="right", va="center")
    note(ax, kx + d * c / 2 - 1.2, yc - c - 0.35 - 0.6, "generated $1\\times1$ kernel:\none group per marker,\nevery entry free")
    op(ax, 30.6, yc, "$=$")
    ax.add_patch(Rectangle((32.6, y0 + 0.9), s, s, fc=C_BASE, ec=INK, lw=0.3))
    note(ax, 32.6 + s / 2, y0 + 0.9 - 0.6, "one output\nchannel")


def panel_matrix(ax, x0, y0):
    c, bg = 1.5, 0.9
    top = y0 + 10 * c
    for k in range(NBLOCK):
        xb = x0 + k * (10 * c + bg)
        for r in range(10):
            for q in range(10):
                name = ENTRY.get((r, q))
                fc = FIELD[q] if name else ZERO
                ax.add_patch(Rectangle((xb + q * c, top - (r + 1) * c), c, c, fc=fc, ec=INK if name else ZERO_EC,
                                       lw=0.4, zorder=7 if name else 6))
                if name:
                    ax.text(xb + (q + 0.5) * c, top - (r + 0.5) * c - 0.03, f"${primed(name, k)}$", fontsize=5.6,
                            ha="center", va="center", color="white" if fc in DARK else INK, zorder=8)
        for i in range(10):                           # colour key: input slice (top)
            ax.add_patch(Rectangle((xb + i * c, top + 0.3), c, 0.45, fc=FIELD[i], ec=INK, lw=0.3))
        ax.text(xb + 5 * c, top + 1.05, f"slices of input field {k + 1}", fontsize=6.5, ha="center", va="bottom", color=INK2)
    xe = x0 + NBLOCK * 10 * c + (NBLOCK - 1) * bg
    for i in range(10):                               # colour key: output slice (left)
        ax.add_patch(Rectangle((x0 - 0.75, top - (i + 1) * c), 0.45, c, fc=FIELD[i], ec=INK, lw=0.3))
    rows = [(0, 1, r"$\psi_{0,0}$"), (1, 1, r"$\psi_{1,0}$"), (2, 2, r"$\psi_{1,1}$"), (4, 2, r"$\psi_{1,1}$"),
            (6, 2, r"$\psi_{1,2}$"), (8, 2, r"$\psi_{1,2}$")]
    for r, n, lab in rows:
        ax.text(x0 - 1.0, top - (r + n / 2) * c, lab, fontsize=6.5, ha="right", va="center", color=INK)
    ax.text(x0 - 3.9, y0 + 5 * c, "slice of the output field", fontsize=6.5, ha="center", va="center", color=INK2, rotation=90)
    ax.add_patch(Rectangle((x0 - 0.12, top - (ROW + 1) * c - 0.12), xe - x0 + 0.24, c + 0.24, fill=False, ec=INK, lw=1.2, zorder=9))
    op(ax, xe + 2.3, y0 + 5 * c, r"$\cdots$")
    note(ax, xe + 5.0, y0 + 5 * c,
         "one $10\\times10$ block per input field:\n16 fields for every marker.\n"
         "Each block has its own 10 numbers\n(primed: a different set).", ha="left", va="center")
    note(ax, (x0 + xe) / 2, y0 - 0.6, "per block 10 free numbers, 90 entries fixed to 0; framed row: the kernel of (c) for one marker")


def panel_eq(ax, y0):
    s, dx, dy, nf = 7.0, 0.27, 0.156, 2
    x = 6.0
    cols = FIELD * (2 * nf)
    gaps = {9: 2.4, 19: 5.5, 29: 2.4}
    pos = stack(ax, x, y0, s, cols, dx, dy, gaps=gaps, lw=0.25)
    for k, m in enumerate(("CD3", "Ecad")):
        for p in range(nf):
            i = 10 * (nf * k + p)
            label_group(ax, pos, s, i, i + 9, f"{m}, field {p + 1}")
    note(ax, x + s / 2, y0 - 0.6, "stem output:\nfields of 10 slices")
    yc = y0 + s / 2 + 2.3
    op(ax, 28.8, yc, r"$\ast$")
    c, kx, fg = 0.74, 33.0, 0.7
    fills = [FIELD[i] if i in NONZERO else ZERO for i in range(10)]
    for k, m in enumerate(("Ecad", "CD3")):
        ky = yc + 0.5 - k * (c + 1.0)
        for p in range(nf):
            cells(ax, kx + p * (10 * c + fg), ky, c, fills, lw=0.35)
            if k == 0:
                ax.text(kx + p * (10 * c + fg) + 5 * c, ky + c + 0.3, f"field {p + 1}", fontsize=6.5, color=INK2, ha="center", va="bottom")
        ax.text(kx - 0.45, ky + c / 2, m, fontsize=6.5, color=INK, ha="right", va="center")
    note(ax, kx + (2 * 10 * c + fg) / 2, yc - c - 0.5 - 0.6,
         "generated $1\\times1$ kernel: in every field\ntwo entries free, the other eight fixed to 0")
    op(ax, 50.1, yc, "$=$")
    ax.add_patch(Rectangle((52.0, y0 + 2.3), s, s, fc=FIELD[ROW], ec=INK, lw=0.3))
    note(ax, 52.0 + s / 2, y0 + 2.3 - 0.6, "one slice of an\noutput field: $\\psi_{1,1}$,\ncopy 1, first component")


def legend(ax, y):
    items = [(C_BASE, "scalar channel")] + COMP + [(ZERO, "kernel entry fixed to 0")]
    widths = [8.6, 4.4, 4.4, 8.0, 8.0, 8.0, 8.0, 10.6]
    x = (W - sum(widths)) / 2
    for (col, lab), w in zip(items, widths):
        ax.add_patch(Rectangle((x, y), 0.95, 0.95, fc=col, ec=ZERO_EC if col == ZERO else INK, lw=0.4))
        ax.text(x + 1.3, y + 0.45, lab, fontsize=6.5, color=INK, ha="left", va="center")
        x += w


def check():
    """the zero pattern of a 1x1 equivariant map rho -> rho, from escnn, against the pattern drawn in (b)."""
    import torch
    from escnn import gspaces, nn as enn
    gs = gspaces.flipRot2dOnR2(N=-1, maximum_frequency=2)
    rho = gs.fibergroup.bl_regular_representation(2)
    assert np.allclose(rho.change_of_basis, np.eye(10)), "the field is not stored irrep by irrep"
    ft = enn.FieldType(gs, [rho])
    conv = enn.R2Conv(ft, ft, kernel_size=1, bias=False)
    pat = np.zeros((10, 10), bool)
    for i in range(conv.weights.numel()):
        with torch.no_grad():
            conv.weights.zero_()
            conv.weights[i] = 1.0
        conv.train(); conv.eval()
        pat |= np.abs(conv.filter[:, :, 0, 0].detach().numpy()) > 1e-9
    drawn = np.zeros((10, 10), bool)
    for r, c in ENTRY:
        drawn[r, c] = True
    print("irreps of the field:", rho.irreps, "| free parameters:", conv.weights.numel(), "| names drawn:", len(set(ENTRY.values())))
    print("pattern of escnn equals the pattern drawn:", bool((pat == drawn).all()))
    ok = bool((pat == drawn).all()) and conv.weights.numel() == len(set(ENTRY.values()))
    # NBLOCK input fields -> one output field: one block per input field, each with its own parameters
    ft_in = enn.FieldType(gs, [rho] * NBLOCK)
    conv = enn.R2Conv(ft_in, ft, kernel_size=1, bias=False)
    pat, owner = np.zeros((10, 10 * NBLOCK), bool), []
    for i in range(conv.weights.numel()):
        with torch.no_grad():
            conv.weights.zero_()
            conv.weights[i] = 1.0
        conv.train(); conv.eval()
        hit = np.abs(conv.filter[:, :, 0, 0].detach().numpy()) > 1e-9
        pat |= hit
        owner.append({q // 10 for q in np.where(hit.any(0))[0]})
    per_block = [sum(o == {k} for o in owner) for k in range(NBLOCK)]
    print(f"{NBLOCK} input fields -> 1 output field: free parameters:", conv.weights.numel(),
          "| parameters that touch one block only, per block:", per_block,
          "| pattern equals the drawn block repeated:", bool((pat == np.tile(drawn, (1, NBLOCK))).all()))
    ok = ok and bool((pat == np.tile(drawn, (1, NBLOCK))).all()) and per_block == [len(set(ENTRY.values()))] * NBLOCK
    return ok


def main():
    ap = style.add_output_args(argparse.ArgumentParser(description=__doc__.split("\n")[0]))
    ap.add_argument("--check", action="store_true", help="compare the drawn zero pattern with escnn and exit")
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if check() else 1)
    style.setup(args)
    fig = plt.figure(figsize=(W / 10, H / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    letter(ax, 0.2, 62.1, "a", f"{BASE}: one output channel")
    panel_base(ax, 49.7)
    letter(ax, 0.2, 45.1, "b", f"{EQ}: the map onto one output field, one block per input field")
    panel_matrix(ax, 5.6, 26.4)
    letter(ax, 0.2, 22.3, "c", f"{EQ}: one slice of an output field")
    panel_eq(ax, 4.9)
    legend(ax, 0.25)
    style.save(fig, "fig-hyperkernel-comparison", args, dpi=220)


if __name__ == "__main__":
    main()
