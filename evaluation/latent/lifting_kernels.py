"""The learned lifting convolution of the O2-ImmuVis stem (fig:lifting-kernels): numbers for the figure.

The stem's first layer is R2Conv_4(1 trivial -> 16 fields), stride 2, padding 1. For this kernel size the escnn
basis has one Gaussian ring per output component, so the layer has 16 x 5 = 80 weights and 16 biases: for every
field, each of the five non-zero components (trivial, psi1 copy a, psi1 copy b, psi2 copy a, psi2 copy b) is a
fixed template kernel times one learned number. This script

  - fits the coefficient of every field and component (filter = coefficient x template) and records the largest
    relative residual, which shows that the expanded filters are of this form;
  - applies the trained layer to the brightest 32-px window of one marker of an hn patch, enlarged to the 64-px
    model input (the cell-typing regime), prepared as in training (Butterworth denoising, clip at the hn limit 3.4,
    division by it).

    python -m evaluation.latent.lifting_kernels --checkpoint checkpoint-equiv-v3-int64-zs-hn-f256-epoch_199.pth \\
        --crop <patch split>/test/hn/imgs/3028.patch000.npy --marker CD7

The thesis figure used the hn test patch 3028.patch000.npy of the arcsinh patch split used in training.
Output: ``<out-dir>/lifting_kernels_dump.npz`` (C, bias, worst, name, cname, x, y), drawn by
``figures.latent.lifting_kernels``.
"""
import argparse
import os

import numpy as np

from evaluation.latent import common

K = 16                                   # fields produced by the stem
# (label, first channel of the component in a field, width)
COMP = [("trivial", 0, 1), ("$\\psi_{1,1}$, copy a", 2, 2), ("$\\psi_{1,1}$, copy b", 4, 2),
        ("$\\psi_{1,2}$, copy a", 6, 2), ("$\\psi_{1,2}$, copy b", 8, 2)]
S = 64                                   # model input size of the crop
HN_CLIP = 3.4                            # clip limit of the hn panel in the panel configuration
PANEL = os.path.join(common.REPO, "training", "configs", "panels_zs_hn.yaml")
DUMP = "lifting_kernels_dump.npz"


def template_conv():
    """An untrained lifting layer of the stem's shape (scalar -> 16 band-limited regular fields of band limit 2)."""
    from escnn import gspaces
    from escnn import nn as enn
    gs = gspaces.flipRot2dOnR2(N=-1, maximum_frequency=4)
    bl = gs.fibergroup.bl_regular_representation(2)     # trivial + sign + 2 psi1 + 2 psi2 = 10
    triv = enn.FieldType(gs, [gs.trivial_repr])
    return enn.R2Conv(triv, enn.FieldType(gs, [bl] * K), kernel_size=4, stride=2, padding=1, bias=True)


def templates(conv):
    """Unit-weight expansion of each basis element of field 0: {component start channel: (width, 4, 4)}."""
    import torch
    n = conv.basisexpansion.dimension()
    assert n == 5 * K, f"expected one ring per component, got {n} basis elements"
    out = {}
    with torch.no_grad():
        saved = conv.weights.data.clone()
        for i in range(n):
            w = torch.zeros(n)
            w[i] = 1.0
            conv.weights.data = w
            f = conv.expand_parameters()[0][:, 0]
            nz = torch.nonzero(f.abs().amax(dim=(1, 2)) > 0).flatten().tolist()
            for _, start, width in COMP:                     # the element feeding exactly field 0's component
                if nz == list(range(start, start + width)) and start not in out:
                    out[start] = f[start:start + width].clone().numpy()
        conv.weights.data = saved
    assert sorted(out) == [c[1] for c in COMP], sorted(out)
    return out


def coefficients(conv, tmpl):
    """Fit filter[10k+start : +width] = c * template for every field and component; (K, 5) table, biases, residual."""
    import torch
    with torch.no_grad():
        f, b = conv.expand_parameters()
    f = f[:, 0].numpy()
    b = b.numpy()
    C = np.zeros((K, 5))
    worst = 0.0
    for k in range(K):
        for j, (_, start, width) in enumerate(COMP):
            t = tmpl[start]
            x = f[10 * k + start: 10 * k + start + width]
            c = float((x * t).sum() / (t * t).sum())
            C[k, j] = c
            worst = max(worst, float(np.abs(x - c * t).max() / (np.abs(x).max() + 1e-12)))
    bias = np.array([b[10 * k] for k in range(K)])
    assert np.abs(np.delete(b, [10 * k for k in range(K)])).max() == 0.0, "bias on a non-trivial component"
    return C, bias, worst


def load_stem(path):
    from escnn import nn as enn
    model, _ = common.load_checkpoint_model(path)
    conv = model.encoder.marker_agnostic_encoder.poolings[0][0]
    assert isinstance(conv, enn.R2Conv) and conv.kernel_size == 4 and conv.stride == 2, type(conv)
    return conv


def prep_channel(c):
    """Training preprocessing for one stored (arcsinh) channel: Butterworth denoising, clip and scale."""
    import o2immuvis  # noqa: F401  (puts the upstream package on the path)
    from multiplex_model.data.transforms import Denoising
    den = Denoising("butterworth")
    c = den(c[None].astype(np.float32))[0]
    return np.clip(c, 0, HN_CLIP) / HN_CLIP


def best_window(c, w=32):
    """Brightest w x w native window of a channel, enlarged to the model input size S (cell-typing regime)."""
    import torch
    t = torch.tensor(c, dtype=torch.float32)[None, None]
    sums = torch.nn.functional.avg_pool2d(t, w, stride=4)
    i = int(torch.argmax(sums))
    ny = sums.shape[-1]
    y0, x0 = (i // ny) * 4, (i % ny) * 4
    win = t[:, :, y0:y0 + w, x0:x0 + w]
    return torch.nn.functional.interpolate(win, size=(S, S), mode="bilinear", align_corners=False)


def load_crop(path, marker, panel_config):
    a = np.load(path)
    markers = common.load_yaml(panel_config)["markers"]["hn"]
    mi = markers.index(marker)
    return best_window(prep_channel(np.asarray(a[mi], dtype=np.float32)), 32)


def main():
    import torch
    from escnn import nn as enn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=common.CHECKPOINT_O2IMMUVIS_256)
    ap.add_argument("--crop", required=True, help=".npy IMC patch (C, H, W) in the marker order of the hn panel")
    ap.add_argument("--marker", default="CD7")
    ap.add_argument("--panel-config", default=PANEL, help="panel configuration with the hn marker list")
    ap.add_argument("--out-dir", default=common.default_results_dir())
    args = ap.parse_args()

    tmpl = templates(template_conv())
    conv = load_stem(args.checkpoint)
    name = os.path.basename(common.checkpoint(args.checkpoint))
    C, bias, worst = coefficients(conv, tmpl)
    x = load_crop(os.path.expandvars(args.crop), args.marker, os.path.expandvars(args.panel_config))
    with torch.no_grad():
        y = conv(enn.GeometricTensor(x, conv.in_type)).tensor[0].numpy()      # (160, 32, 32)
    os.makedirs(args.out_dir, exist_ok=True)
    dump = os.path.join(args.out_dir, DUMP)
    np.savez_compressed(dump, C=C, bias=bias, worst=worst, name=name, cname=args.marker, x=x.numpy(), y=y)
    print("wrote", dump)
    print(f"[{name}] basis elements: {5 * K}  (5 per field: one ring per component)")
    print(f"[{name}] max relative residual of filter - coefficient x template: {worst:.1e}")
    np.set_printoptions(precision=3, suppress=True, linewidth=150)
    print("coefficients (rows: fields; cols: trivial, psi1a, psi1b, psi2a, psi2b) and bias:")
    print(np.concatenate([C, bias[:, None]], axis=1))


if __name__ == "__main__":
    main()
