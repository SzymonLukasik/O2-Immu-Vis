"""Base ImmuVis model (upstream ``multiplex_model.modules.immuvis`` with additions)."""

from .immuvis import (
    Hyperkernel,
    MultiplexAutoencoder,
    MultiplexImageDecoder,
    MultiplexImageEncoder,
)

__all__ = ["Hyperkernel", "MultiplexAutoencoder", "MultiplexImageDecoder", "MultiplexImageEncoder"]
