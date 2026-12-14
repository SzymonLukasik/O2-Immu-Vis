"""fig:field-atlas-samples: latent psi1 / psi2 copies of O2-ImmuVis-256 drawn on held-out cords test images, for
(marker, copy) pairs of fig:field-atlas.

Reads the stored files of the atlas (field_atlas_summary.npz, field_atlas_<cohort>_train.npz and the latents and
channels of the first test images, field_atlas_<cohort>_test_cores.npz); nothing is fitted here. For each pair
  - the copy is the one chosen for the marker on the training images (largest A_train), or a copy named explicitly
    ("marker:copy");
  - one constant phase per (marker, copy) is taken from the training images (angle of sum conj(z) t), as in the atlas;
  - the window is the --win x --win window of latent positions (224 px for 14) with the largest target magnitude
    sum |t| of that marker among the stored test images: chosen by the marker's signal, not by the alignment.
psi1: arrows of z e^{i phi} (row + i col), drawn over the block gradient. psi2: axes at angle arg(z e^{i phi}) / 2 +
90 degrees (the structure tensor holds the orientation of the gradient; the drawn axis is the direction of the fibre
or boundary). Printed per panel: held-out A of the pair over the test images (the atlas value) and the signed
alignment Re sum conj(z e^{i phi}) t / sum |z||t| inside the drawn window.

    python -m figures.latent.field_atlas_samples --results-dir $THESIS_RESULTS/latent --out $THESIS_FIGURES_OUT
"""
import argparse
import os

import numpy as np

from evaluation.latent import common
from evaluation.latent.field_atlas import _copies, alignment, load_moments
from figures.common import style

import matplotlib.pyplot as plt                       # noqa: E402  (after the backend choice of figures.common.style)
from matplotlib.collections import LineCollection     # noqa: E402

STRIDE = common.STRIDE
RED, BLUE, TGT = "#c0392b", "#1f5fa8", "#e69f00"
DEFAULT = {"psi1": ["PNAd", "Podoplanin", "CD34", "CD3"],
           "psi2": ["CD31-vWF", "SMA", "DNA1", "panCK"]}


def best_window(T, win):
    """T (h, w) complex target of one image -> (score, r0, c0) of the win x win window with the largest sum |T|."""
    a = np.abs(T)
    h, w = a.shape
    if h < win or w < win:
        return -1.0, 0, 0
    c = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s = c[win:, win:] - c[:-win, win:] - c[win:, :-win] + c[:-win, :-win]
    r0, c0 = np.unravel_index(s.argmax(), s.shape)
    return float(s[r0, c0]), int(r0), int(c0)


def plot(args):
    co = args.dataset
    WIN = args.win
    S = np.load(os.path.join(args.results_dir, "field_atlas_summary.npz"), allow_pickle=True)
    M = [str(m) for m in S[f"{co}_markers"]]
    tr = load_moments(args.results_dir, f"{co}_train")
    K = np.load(os.path.join(args.results_dir, f"field_atlas_{co}_test_cores.npz"), allow_pickle=True)
    assert [str(m) for m in K["markers"]] == M
    ncore = len(K["names"])
    geo = {}                                              # (image, marker) -> block geometry, computed on demand

    def target(k, m, kind):
        if (k, m) not in geo:
            geo[(k, m)] = common.block_geometry(np.asarray(K[f"chan{k}"][m], dtype=np.float32))
        g = geo[(k, m)]
        L = K[f"L{k}"]
        h, w = L.shape[1:]
        return (g[0] if kind == "psi1" else g[1] * g[2])[:h, :w]

    rows = []
    for kind, specs in (("psi1", args.psi1), ("psi2", args.psi2)):
        conv = S[f"{co}_{kind}_conv"]
        A_tr, A_te = S[f"{co}_{kind}_A_tr"], S[f"{co}_{kind}_A_te"]
        _, ph_tr = alignment(tr, kind, conv)              # (M, F) phase on the training images
        row = []
        for spec in specs:
            name, _, f = spec.partition(":")
            m = M.index(name)
            f = int(f) if f else int(A_tr[m].argmax())
            chosen = f == int(A_tr[m].argmax())
            assert conv[f] == 0, "mirror convention 1 is not handled here"
            phi = float(ph_tr[m, f])
            k = max(((best_window(target(k, m, kind), WIN) + (k,)) for k in range(ncore)))[3]
            _, r0, c0 = best_window(target(k, m, kind), WIN)
            z = _copies(K[f"L{k}"].astype(np.float32), kind)[f] * np.exp(1j * phi)
            T = target(k, m, kind)
            sl = np.s_[r0:r0 + WIN, c0:c0 + WIN]
            a_win = float(np.real(np.sum(np.conj(z[sl]) * T[sl])) / (np.sum(np.abs(z[sl]) * np.abs(T[sl])) + 1e-12))
            print(f"{kind} {name:16s} copy {f:3d} ({'train choice' if chosen else 'named'}): A_train {A_tr[m, f]:.2f}, "
                  f"A_test {A_te[m, f]:.2f}, train phase {np.degrees(phi):+6.1f} deg, image {K['names'][k]} "
                  f"window rows {r0}, cols {c0}, signed A in window {a_win:+.2f}")
            row.append(dict(kind=kind, name=name, f=f, k=k, r0=r0, c0=c0, z=z, T=T, A=float(A_te[m, f]), a_win=a_win,
                            chan=np.asarray(K[f"chan{k}"][m], dtype=np.float32)))
        rows.append(row)

    n = max(len(r) for r in rows)
    fig, axs = plt.subplots(2, n, figsize=(style.FULL, 2 * style.FULL / n + 0.32), squeeze=False)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.955, bottom=0.005, wspace=0.05, hspace=0.13)
    for i, row in enumerate(rows):
        for j in range(n):
            ax = axs[i, j]
            if j >= len(row):
                ax.axis("off")
                continue
            p = row[j]
            r0, c0 = p["r0"], p["c0"]
            crop = p["chan"][r0 * STRIDE:(r0 + WIN) * STRIDE, c0 * STRIDE:(c0 + WIN) * STRIDE]
            ax.imshow(crop, cmap="gray_r", vmin=0, vmax=max(np.percentile(crop, 99.5), 1e-6), interpolation="nearest", alpha=0.55)

            def glyphs(v, ref, col, lw, wid, zo):
                """v (WIN, WIN) complex; arrows (psi1) or axes (psi2); threshold and scale from the whole image."""
                mag = np.abs(v)
                thr, top = np.percentile(np.abs(ref), 50), np.percentile(np.abs(ref), 97)
                rr, cc = np.nonzero((mag >= thr) & (mag >= 0.2 * top))    # no glyphs shorter than a fifth of a cell
                y, x = (rr + 0.5) * STRIDE, (cc + 0.5) * STRIDE
                ln = STRIDE * np.minimum(1.0, mag[rr, cc] / top)
                if p["kind"] == "psi1":
                    u = v[rr, cc] / (mag[rr, cc] + 1e-12)
                    ax.quiver(x, y, 0.9 * ln * u.imag, 0.9 * ln * u.real, angles="xy", scale_units="xy", scale=1, color=col,
                              width=wid, headwidth=3.2, headlength=3.6, headaxislength=3.2, pivot="mid", zorder=zo)
                else:
                    th = np.angle(v[rr, cc]) / 2 + np.pi / 2
                    dx, dy = 0.5 * ln * np.sin(th), 0.5 * ln * np.cos(th)
                    ax.add_collection(LineCollection(np.stack([np.stack([x - dx, y - dy], 1), np.stack([x + dx, y + dy], 1)], 1),
                                                     colors=col, linewidths=lw, zorder=zo, capstyle="round"))
            sl = np.s_[r0:r0 + WIN, c0:c0 + WIN]
            if args.target:
                glyphs(p["T"][sl], p["T"], TGT, 2.2, 0.016, 2)       # the marker's own gradient / orientation
            glyphs(p["z"][sl], p["z"], BLUE if p["kind"] == "psi1" else RED, 0.9, 0.007, 3)
            ax.set_xlim(0, WIN * STRIDE)
            ax.set_ylim(WIN * STRIDE, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
                s.set_color("0.5")
            ax.set_title(f"{p['name'].replace('Collagen Type I', 'Collagen I')}, copy {p['f']}  ($A$ = {p['A']:.2f})".replace("0.", "."),
                         fontsize=7, pad=2.5)
        style.panel(axs[i, 0], "ab"[i], dx=-0.02, dy=1.01)
    style.save(fig, "fig-field-atlas-samples", args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cords")
    ap.add_argument("--win", type=int, default=14, help="window side in latent positions")
    ap.add_argument("--target", type=int, default=1, help="1: draw the marker's own gradient / orientation as well")
    ap.add_argument("--psi1", nargs="*", default=DEFAULT["psi1"])
    ap.add_argument("--psi2", nargs="*", default=DEFAULT["psi2"])
    ap.add_argument("--results-dir", default=common.default_results_dir())
    style.add_output_args(ap)
    args = ap.parse_args()
    style.setup(args)
    plot(args)


if __name__ == "__main__":
    main()
