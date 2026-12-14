"""fig:field-atlas: held-out alignment of the latent copies of O2-ImmuVis-256 with every marker of one cohort.

Reads field_atlas_summary.npz of ``evaluation.latent.field_atlas analyse``. Rows: the markers, ordered by
average-linkage clustering of their intensity correlation (co-localised markers in neighbouring rows). Columns: the
copies chosen for at least one marker on the training images. A dot marks the copy chosen for the marker of the
row, filled if the marker is aligned (A >= .30 and above the largest control value). (a) psi2 copies, (b) psi1.

    python -m figures.latent.field_atlas --results-dir $THESIS_RESULTS/latent --out $THESIS_FIGURES_OUT
"""
import argparse
import os

import numpy as np

from evaluation.latent import common
from evaluation.latent.field_atlas import KINDS
from figures.common import style

import matplotlib.pyplot as plt                       # noqa: E402  (after the backend choice of figures.common.style)


def plot(args):
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    d = np.load(os.path.join(args.results_dir, "field_atlas_summary.npz"), allow_pickle=True)
    co = args.dataset
    M = [str(m) for m in d[f"{co}_markers"]]
    nM = len(M)
    C = np.array(d[f"{co}_psi2_corr"])
    D = 1 - (C + C.T) / 2
    np.fill_diagonal(D, 0)
    rows = leaves_list(linkage(squareform(np.clip(D, 0, None), checks=False), "average"))
    pos = {m: i for i, m in enumerate(rows)}
    cols = {}
    for kind in KINDS:
        A_tr = d[f"{co}_{kind}_A_tr"]
        chosen = A_tr.argmax(1)
        cols[kind] = sorted(set(chosen.tolist()), key=lambda f: min(pos[m] for m in range(nM) if chosen[m] == f))
    w2, w1 = len(cols["psi2"]), len(cols["psi1"])
    fig = plt.figure(figsize=(style.FULL, 5.75))
    gs = fig.add_gridspec(1, 4, width_ratios=[w2, w1, 0.5, 0.01], wspace=0.06, left=0.19, right=0.93, top=0.947, bottom=0.075)
    for k, (kind, lab, letter) in enumerate((("psi2", r"$\psi_{1,2}$ copies", "a"), ("psi1", r"$\psi_{1,1}$ copies", "b"))):
        A_tr, A_te, fw = d[f"{co}_{kind}_A_tr"], d[f"{co}_{kind}_A_te"], float(d[f"{co}_{kind}_fw"])
        chosen = A_tr.argmax(1)
        cc = cols[kind]
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(A_te[np.ix_(rows, cc)], vmin=0, vmax=1, cmap="viridis", aspect="auto", interpolation="nearest")
        for m in range(nM):
            f = chosen[m]
            ok = A_te[m, f] >= .30 and A_te[m, f] > fw
            ax.plot(cc.index(f), pos[m], "o", ms=2.6, mfc="w" if ok else "none", mec="w", mew=0.6)
        ax.set_xticks(range(len(cc)))
        ax.set_xticklabels([str(f) for f in cc], rotation=90, fontsize=7)
        ax.set_yticks(range(nM))
        ax.set_yticklabels([M[m] for m in rows] if k == 0 else [], fontsize=7)
        ax.tick_params(length=1.5, pad=1.5)
        ax.set_xlabel(lab, fontsize=8, labelpad=2)
        style.panel(ax, letter, dx=0.07 if k else -0.02, dy=1.005)
    cax = fig.add_subplot(gs[0, 2])
    pb = cax.get_position()
    cax.set_position([pb.x0 + 0.012, pb.y0 + 0.3 * pb.height, 0.014, 0.4 * pb.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("held-out alignment $A$", fontsize=7)
    cb.ax.tick_params(labelsize=7, length=2)
    style.save(fig, "fig-field-atlas" if co == "cords" else f"fig-field-atlas-{co}", args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="cords")
    ap.add_argument("--results-dir", default=common.default_results_dir())
    style.add_output_args(ap)
    args = ap.parse_args()
    style.setup(args)
    plot(args)


if __name__ == "__main__":
    main()
