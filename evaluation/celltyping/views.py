"""The D4 views of a crop and the numerical settings shared by every embedding run."""
import random

import numpy as np
import torch

# The eight elements of D4 acting on the last two axes; the composite ones rotate first, then flip horizontally.
TRANSFORMS = {
    "identity": None,
    "rot90": lambda x: torch.rot90(x, k=1, dims=(-2, -1)),
    "rot180": lambda x: torch.rot90(x, k=2, dims=(-2, -1)),
    "rot270": lambda x: torch.rot90(x, k=3, dims=(-2, -1)),
    "hflip": lambda x: torch.flip(x, dims=(-1,)),
    "rot90_hflip": lambda x: torch.flip(torch.rot90(x, k=1, dims=(-2, -1)), dims=(-1,)),
    "rot180_hflip": lambda x: torch.flip(torch.rot90(x, k=2, dims=(-2, -1)), dims=(-1,)),
    "rot270_hflip": lambda x: torch.flip(torch.rot90(x, k=3, dims=(-2, -1)), dims=(-1,)),
}
D4 = list(TRANSFORMS)


def set_determinism():
    """Fixed seeds and deterministic cuDNN, as for every embedding run of the thesis."""
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(0)
    random.seed(0)


def disable_tf32():
    """Convolutions and matrix products in full single precision.

    PyTorch runs cuDNN convolutions in TF32 by default on GPUs that support it; all embeddings behind the
    cell-typing and clinical tables were computed in that default mode.
    """
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
