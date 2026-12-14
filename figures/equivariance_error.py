"""fig-equivariance-error: equivariance error against rotation angle for small networks with random weights.

Three two-layer networks on a synthetic tissue-like image (64 x 64): a steerable network with the norm
non-linearity, the same with a point-wise ReLU, and an ordinary CNN of the same width. The error is the relative
L2 distance between f(rotated input) and the rotated f(input) (positions moved and, for the steerable networks,
fibres transformed) inside a centred disc. The dashed curve is the resampling floor: the input rotated and rotated
back. No result file is read.

    python -m figures.equivariance_error --out DIR

Printed: per network the error at 0, 90 and 45 degrees and the maximum, and the floor at 45 degrees.
"""
import argparse
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from escnn import nn as enn

from figures.common import style
from figures.common.steerable import BL, ONE_FIELD, TRIV, disk_mask, fibre_rotate, gs, rotate_image


def synthetic_tissue(size=64):
    """Nuclei, membrane rings and one fibre, normalised to [0, 1]."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    img = np.zeros((size, size), np.float32)
    rng = np.random.RandomState(3)
    for _ in range(9):
        cy, cx = rng.uniform(8, size - 8, 2)
        r = rng.uniform(4.5, 7.0)
        d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        img += 0.9 * np.exp(-(d / (0.45 * r)) ** 2)                 # nucleus
        img += 0.6 * np.exp(-((d - r) / 1.1) ** 2)                  # membrane ring
    t = (xx - size / 2) * math.cos(0.5) + (yy - size / 2) * math.sin(0.5)
    n = -(xx - size / 2) * math.sin(0.5) + (yy - size / 2) * math.cos(0.5)
    img += 0.5 * np.exp(-(n / 1.5) ** 2) * (np.abs(t) < size * 0.45)  # fibre
    img += 0.03 * rng.randn(size, size)
    img = np.clip(img, 0, None)
    img = (img - img.min()) / (img.max() - img.min())
    return img.astype(np.float32)


class SteerNet(torch.nn.Module):
    def __init__(self, K=8, pointwise_relu=False):
        super().__init__()
        t1 = enn.FieldType(gs, [BL] * K)
        self.c1 = enn.R2Conv(TRIV, t1, 7, padding=3, bias=False)
        self.c2 = enn.R2Conv(t1, t1, 5, padding=2, bias=False)
        self.act = enn.NormNonLinearity(t1)
        self.pw = pointwise_relu
        self.out_type = t1

    def forward(self, x):
        y = self.c1(enn.GeometricTensor(x, TRIV))
        if self.pw:
            y = enn.GeometricTensor(torch.relu(y.tensor), y.type)
        else:
            y = self.act(y)
        y = self.c2(y)
        return y.tensor


class PlainNet(torch.nn.Module):
    def __init__(self, C=80):
        super().__init__()
        self.c1 = torch.nn.Conv2d(1, C, 7, padding=3, bias=False)
        self.c2 = torch.nn.Conv2d(C, C, 5, padding=2, bias=False)

    def forward(self, x):
        return self.c2(torch.relu(self.c1(x)))


def fig_equivariance_error(img, args):
    # The random weights of the figure are drawn from the stream that follows two 7 x 7 lifting layers (scalar ->
    # one field) created after the seed of figures.common.steerable; they are created and discarded here.
    for _ in range(2):
        enn.R2Conv(TRIV, ONE_FIELD, kernel_size=7, padding=3, bias=False)
    x = torch.tensor(img)[None, None]
    angles = np.arange(0, 361, 5)
    nets = {"steerable conv + norm nonlinearity": SteerNet(pointwise_relu=False),
            "steerable conv + point-wise ReLU": SteerNet(pointwise_relu=True),
            "ordinary CNN (same width)": PlainNet()}
    H, W = img.shape
    mask = disk_mask(H, W)
    res = {k: [] for k in nets}
    floor = []
    with torch.no_grad():
        ys = {k: n(x) for k, n in nets.items()}
        for th in angles:
            xr = rotate_image(x, float(th))
            xb = rotate_image(xr, -float(th))                         # resampling floor: rotate forward and back
            floor.append(float((((xb - x) * mask) ** 2).sum().sqrt() / ((x * mask) ** 2).sum().sqrt()))
            for k, n in nets.items():
                y_rot_in = n(xr)
                y_ref = rotate_image(ys[k], float(th))                # move positions
                if isinstance(n, SteerNet):
                    y_ref = fibre_rotate(y_ref, n.out_type, float(th))  # and transform fibres
                num = (((y_rot_in - y_ref) * mask) ** 2).sum().sqrt()
                den = ((y_ref * mask) ** 2).sum().sqrt() + 1e-12
                res[k].append(float(num / den))
    fig, ax = plt.subplots(figsize=(style.FULL * 0.8, 3.0))
    for (k, v), col in zip(res.items(), ["C0", "C3", "0.4"]):
        ax.plot(angles, v, label=k, color=col)
    ax.plot(angles, floor, label="the image rotated and rotated back", color="0.7", ls="--")
    for a in range(0, 361, 90):
        ax.axvline(a, color="0.9", lw=0.6, zorder=0)
    ax.set_xlabel(r"rotation angle $\theta$ (degrees)")
    ax.set_ylabel(r"relative equivariance error $\varepsilon(r_\theta)$")
    ax.set_xticks(range(0, 361, 45))
    ax.set_ylim(0, None)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=7.5, frameon=False)   # clear of the curves
    ax.annotate("exact at multiples of $90^\\circ$", xy=(180, 0.0), xytext=(180, 0.22), ha="center", fontsize=7.5,
                color="C0", arrowprops=dict(arrowstyle="-", color="C0", lw=0.6))
    fig.tight_layout()
    style.save(fig, "fig-equivariance-error", args)
    print({k: (round(v[0], 4), round(v[18], 4), round(v[9], 3), round(max(v), 3)) for k, v in res.items()},
          "floor@45", round(floor[9], 3))


def main():
    args = style.add_output_args(argparse.ArgumentParser(description=__doc__.split("\n")[0])).parse_args()
    style.setup(args)
    fig_equivariance_error(synthetic_tissue(64), args)


if __name__ == "__main__":
    main()
