"""Invariance of the pooled O2-ImmuVis readout under the eight transformations of D4.

A small O2-ImmuVis encoder with random weights (CPU, float32) encodes a random
multi-marker image and its seven rotated or reflected copies. The pooled readout (per
pixel invariants, then spatial mean) must agree with the one of the original image up to
float32 round-off. The base ImmuVis encoder, pooled by its spatial mean, is run on the
same images as a control and must not pass the same test.

Run from the repository root: ``python -m pytest tests/test_equivariance.py -s``
(``-s`` prints the measured values).
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from o2immuvis.base import MultiplexImageEncoder  # noqa: E402

# Relative tolerance on the pooled readout: max |pooled(g x) - pooled(x)| / max |pooled(x)|.
TOLERANCE = 1e-5
# The control must change by far more than round-off.
CONTROL_MIN_CHANGE = 1e-3

NUM_MARKERS = 10
SIZE = 64


def d4(x):
    """The eight elements of D4 acting on the two spatial axes of x."""
    out = []
    for flip in (False, True):
        y = torch.flip(x, dims=(-1,)) if flip else x
        for k in range(4):
            out.append((f"{'flip+' if flip else ''}rot{90 * k}", torch.rot90(y, k, dims=(-2, -1))))
    return out


def relative_change(pool, x, ids):
    with torch.no_grad():
        ref = pool(x, ids)
        changes = {name: ((pool(gx, ids) - ref).abs().max() / ref.abs().max()).item()
                   for name, gx in d4(x)}
    return ref, changes


@pytest.fixture(scope="module")
def inputs():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 4, SIZE, SIZE, generator=g)
    ids = torch.tensor([[0, 3, 5, 7], [1, 2, 8, 9]])
    return x, ids


def test_o2immuvis_readout_is_d4_invariant(inputs):
    pytest.importorskip("escnn")
    import escnn.nn as e2nn

    from o2immuvis.equivariant import O2MultiplexImageEncoder
    from o2immuvis.readout import per_pixel_invariants

    torch.manual_seed(0)
    encoder = O2MultiplexImageEncoder(
        num_channels=NUM_MARKERS,
        ma_layers_blocks=[1], ma_embedding_dims=[2],
        hyperkernel_config=dict(embedding_dim=4, kernel_size=1, padding=0, stride=1,
                                use_bias=True, intertwiner_basis="full"),
        pm_layers_blocks=[1, 1], pm_embedding_dims=[4, 4],
        maximum_frequency=2, include_stem=True, latent_nonlinearity="none",
        use_gating=True, use_norm=True, use_layerscale=True, layerscale_init=1e-6,
        gate_bias_init=1.0, pool_use_act=True,
        antialiased_downsample=False, antialiased_stem=False,
    ).eval()
    # At initialisation every NormNonLinearity has threshold exp(log_bias) = 1, which
    # zeroes the small random-weight activations and with them the whole readout.
    # A threshold of 0.05 lets the signal through (trained models learn these values).
    with torch.no_grad():
        for m in encoder.modules():
            if isinstance(m, e2nn.NormNonLinearity) and m.log_bias is not None:
                m.log_bias.fill_(math.log(0.05))

    def pool(x, ids):
        z = encoder(x, ids)["output"]
        return per_pixel_invariants(z.tensor, z.type).mean(dim=(2, 3))

    ref, changes = relative_change(pool, *inputs)
    worst = max(changes.values())
    print(f"\nO2-ImmuVis pooled readout {tuple(ref.shape)}, max |readout| {ref.abs().max():.4g}; "
          f"relative change per D4 element: " + ", ".join(f"{k} {v:.2e}" for k, v in changes.items()))
    print(f"O2-ImmuVis: max relative change {worst:.2e} (tolerance {TOLERANCE:.0e})")
    assert ref.abs().max() > 0
    assert worst <= TOLERANCE


def test_base_encoder_readout_is_not_d4_invariant(inputs):
    torch.manual_seed(0)
    encoder = MultiplexImageEncoder(
        num_channels=NUM_MARKERS,
        ma_layers_blocks=[1], ma_embedding_dims=[8],
        hyperkernel_config=dict(kernel_size=1, padding=0, stride=1, use_bias=True),
        pm_layers_blocks=[1, 1], pm_embedding_dims=[16, 32],
    ).eval()

    def pool(x, ids):
        return encoder(x, ids)["output"].mean(dim=(2, 3))

    ref, changes = relative_change(pool, *inputs)
    worst = max(changes.values())
    print(f"\nbase encoder pooled readout {tuple(ref.shape)}; relative change per D4 element: "
          + ", ".join(f"{k} {v:.2e}" for k, v in changes.items()))
    print(f"base encoder: max relative change {worst:.2e} (must exceed {CONTROL_MIN_CHANGE:.0e})")
    assert worst > CONTROL_MIN_CHANGE
