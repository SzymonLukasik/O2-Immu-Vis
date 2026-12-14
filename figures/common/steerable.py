"""escnn set-up and helpers shared by the figures that draw steerable layers of O(2).

The field type of the models is the band-limited regular representation of O(2) up to frequency 2 (10 channels per
field, escnn order (0,0) (1,0) (1,1) (1,1) (1,2) (1,2)); SL gives the channel slices of one field.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F
from escnn import gspaces
from escnn import nn as enn

# Fixed seeds, set on import before any layer exists: the figures that use random layer weights (and the order in
# which they create layers) depend on this state.
torch.manual_seed(0)
np.random.seed(0)

gs = gspaces.flipRot2dOnR2(N=-1, maximum_frequency=4)
G = gs.fibergroup
BL = G.bl_regular_representation(2)          # trivial + sign + 2 psi1 + 2 psi2 = 10 channels
TRIV = enn.FieldType(gs, [gs.trivial_repr])
ONE_FIELD = enn.FieldType(gs, [BL])
SL = dict(triv=slice(0, 1), sign=slice(1, 2), psi1a=slice(2, 4), psi1b=slice(4, 6),
          psi2a=slice(6, 8), psi2b=slice(8, 10))


def rot(theta):
    """Rotation by theta (radians) as an element of O(2)."""
    return G.element((0, theta))


def flip():
    """The reflection of O(2)."""
    return G.element((1, 0.0))


def rotate_image(x, theta_deg):
    """Bilinear rotation of a (B, C, H, W) tensor about its centre (counter-clockwise)."""
    th = math.radians(theta_deg)
    cos, sin = math.cos(th), math.sin(th)
    A = torch.tensor([[cos, -sin, 0.0], [sin, cos, 0.0]], dtype=x.dtype).unsqueeze(0).repeat(x.shape[0], 1, 1)
    grid = F.affine_grid(A, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def disk_mask(h, w, frac=0.42):
    """1 inside the centred disc of radius frac * min(h, w), else 0: the region that stays inside the image under
    any rotation."""
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.sqrt((yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2)
    return torch.tensor(d <= frac * min(h, w), dtype=torch.float32)


def fibre_rotate(y, out_type, theta_deg):
    """Apply the fibre (channel) part of the action of a rotation, field by field."""
    g = rot(math.radians(theta_deg))
    R = torch.tensor(out_type.representation(g), dtype=y.dtype)  # (C, C), block-diagonal
    return torch.einsum("ij,bjhw->bihw", R, y)
