"""O2-ImmuVis: an O(2)-equivariant ImmuVis masked autoencoder, and the base ImmuVis model.

Importing this package puts ``third_party/immuvis`` (the unmodified upstream ImmuVis
code) at the front of ``sys.path``, so ``import multiplex_model`` resolves to the
upstream package. The modules here that extend upstream files import the unchanged
upstream modules from there.

Main entry points::

    from o2immuvis import load_model, is_equivariant
    model, model_config = load_model(checkpoint_path, device="cpu")

The equivariant model needs escnn; it is imported only when first used, so the base
model can be built without it.
"""

import os
import sys

_UPSTREAM = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party", "immuvis"
)
if _UPSTREAM not in sys.path:
    sys.path.insert(0, _UPSTREAM)

import torch  # noqa: E402

from .base.immuvis import MultiplexAutoencoder  # noqa: E402

EQUIVARIANT_MODEL_TYPE = "fully_equivariant_v3"

__all__ = [
    "EQUIVARIANT_MODEL_TYPE",
    "MultiplexAutoencoder",
    "O2MultiplexAutoencoder",
    "build_model",
    "is_equivariant",
    "load_model",
]


def __getattr__(name):
    if name == "O2MultiplexAutoencoder":
        from .equivariant import O2MultiplexAutoencoder

        return O2MultiplexAutoencoder
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_equivariant(model_config: dict) -> bool:
    """True for the O(2)-equivariant model. Base-model checkpoints carry no ``model_type``."""
    return model_config.get("model_type") == EQUIVARIANT_MODEL_TYPE


def build_model(model_config: dict):
    """Build an untrained model from a checkpoint-style ``model_config``.

    ``model_config`` holds ``num_channels``, ``encoder_config``, ``decoder_config`` and,
    for the equivariant model, ``model_type``; ``model_type`` selects the class and is
    not passed to the constructor.
    """
    cfg = dict(model_config)
    equivariant = is_equivariant(cfg)
    cfg.pop("model_type", None)
    if equivariant:
        from .equivariant import O2MultiplexAutoencoder

        return O2MultiplexAutoencoder(**cfg)
    return MultiplexAutoencoder(**cfg)


def load_model(checkpoint_path, device="cpu", strict: bool = True):
    """Load a trained model from a checkpoint written by ``training/train.py``.

    The architecture is rebuilt from the checkpoint's ``model_config`` and the weights
    are loaded with strict key matching by default. Returns ``(model, model_config)``
    with the model in eval mode on ``device``; ``model_config`` is the checkpoint's
    dictionary, unchanged.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = checkpoint["model_config"]
    model = build_model(model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    return model.to(device).eval(), model_config
