"""The O2-ImmuVis masked autoencoder."""

import copy
from typing import Dict

import escnn.nn as e2nn
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoder import O2MultiplexImageDecoder
from .modules import O2MultiplexImageEncoder


class O2MultiplexAutoencoder(nn.Module):
    """O(2)-equivariant multiplex autoencoder: :class:`O2MultiplexImageEncoder` and
    :class:`O2MultiplexImageDecoder`, with the interface of the base ``MultiplexAutoencoder``.

    * ``encode`` returns the latent as a plain tensor (``z.tensor``) and keeps its escnn
      FieldType in ``self._latent_type``; ``decode`` wraps the tensor again. ``encode``
      must therefore run before ``decode`` for the same batch.
    * When ``encoder_config['internal_image_size']`` is set, the input is bilinearly
      resized to that square size before the encoder and the reconstruction is resized
      back to the input size, so that the loss is computed at the input resolution.
    * ``get_architecture_config`` / ``load_from_checkpoint`` as in ``MultiplexAutoencoder``;
      the stored configuration carries ``model_type = 'fully_equivariant_v3'``.

    The block switches ``use_gating``, ``use_layerscale``, ``use_norm``,
    ``layerscale_init`` and ``gate_bias_init`` of ``encoder_config`` also apply to the
    decoder block.
    """

    MODEL_TYPE = "fully_equivariant_v3"

    def __init__(self, num_channels: int, encoder_config: dict, decoder_config: dict):
        super().__init__()
        encoder_config = dict(encoder_config)
        self._internal_size = encoder_config.pop("internal_image_size", None)

        self._arch = {
            "num_channels": num_channels,
            "encoder_config": copy.deepcopy(
                {**encoder_config, "internal_image_size": self._internal_size}
            ),
            "decoder_config": copy.deepcopy(dict(decoder_config)),
            "model_type": self.MODEL_TYPE,
        }

        self.num_channels = num_channels

        self.encoder = O2MultiplexImageEncoder(
            num_channels=num_channels, **encoder_config,
        )

        gspace = self.encoder._gspace
        bl_repr = self.encoder.marker_agnostic_encoder.bl_repr

        hk_scale = (
            encoder_config['hyperkernel_config'].get('stride', 1)
            * decoder_config['hyperkernel_config'].get('stride', 1)
        )
        scaling_factor = hk_scale * 2 ** len(
            encoder_config['ma_layers_blocks']
            + encoder_config['pm_layers_blocks'][:-1]
        )
        input_field_dim = encoder_config['pm_embedding_dims'][-1]

        block_kwargs = dict(
            use_gating=encoder_config.get('use_gating', True),
            use_layerscale=encoder_config.get('use_layerscale', True),
            use_norm=encoder_config.get('use_norm', True),
            layerscale_init=encoder_config.get('layerscale_init', 1e-6),
            gate_bias_init=encoder_config.get('gate_bias_init', 1.0),
        )

        dec_cfg = dict(decoder_config)
        # The decoder has exactly one block; a num_blocks key of a configuration is ignored.
        dec_cfg.pop('num_blocks', None)

        self.decoder = O2MultiplexImageDecoder(
            input_field_dim=input_field_dim,
            scaling_factor=scaling_factor,
            num_channels=num_channels,
            gspace=gspace,
            bl_repr=bl_repr,
            **block_kwargs,
            **dec_cfg,
        )

        self._latent_type = None   # escnn FieldType of the latent, set by encode()
        self._external_hw = None   # (H, W) of the input before resizing
        self._internal_hw = None   # (H, W) seen by the encoder

    def _downscale(self, x: torch.Tensor) -> torch.Tensor:
        self._external_hw = tuple(x.shape[-2:])
        if self._internal_size is not None and x.shape[-1] != self._internal_size:
            x = F.interpolate(
                x,
                size=(self._internal_size, self._internal_size),
                mode="bilinear",
                align_corners=False,
            )
        self._internal_hw = tuple(x.shape[-2:])
        return x

    def _upscale(self, recon: torch.Tensor) -> torch.Tensor:
        """[B, C, h, w, O] -> [B, C, H, W, O] at the input size of the last encode()."""
        if self._internal_size is None or tuple(recon.shape[2:4]) == self._external_hw:
            return recon
        B, C, h, w, O = recon.shape
        H, W = self._external_hw
        r = recon.permute(0, 1, 4, 2, 3).reshape(B, C * O, h, w)
        r = F.interpolate(r, size=(H, W), mode="bilinear", align_corners=False)
        r = r.reshape(B, C, O, H, W).permute(0, 1, 3, 4, 2).contiguous()
        return r

    def encode(self, x, encoded_indices, spatial_mask=None, return_features=False) -> Dict:
        """Encode ``x [B, C, H, W]`` with marker indices ``[B, C]``; returns ``{'output': latent}``.

        ``spatial_mask`` is accepted for interface parity with the base model and not
        used: the encoder has no mask token, masked pixels are zero in ``x``.
        """
        x = self._downscale(x)
        enc = self.encoder(
            x, encoded_indices=encoded_indices, return_features=return_features
        )
        z = enc["output"]
        self._latent_type = z.type
        outputs = {"output": z.tensor}
        if return_features:
            outputs["features"] = enc["features"]
        return outputs

    def decode(self, latent, decoded_indices):
        """Reconstruct the markers ``decoded_indices [B, C]``: ``[B, C, H, W, 2]`` (mean, log-variance)."""
        if self._latent_type is None:
            raise RuntimeError(
                "decode() was called before encode(); the model needs encode() to "
                "record the latent FieldType and the input resolution."
            )
        z = e2nn.GeometricTensor(latent, self._latent_type)
        recon = self.decoder(z, decoded_indices, output_size=self._internal_hw)
        return self._upscale(recon)

    def forward(
        self,
        x,
        encoded_indices,
        decoded_indices,
        spatial_mask=None,
        return_features=False,
    ):
        enc = self.encode(
            x, encoded_indices, spatial_mask=spatial_mask, return_features=return_features
        )
        outputs = {"output": self.decode(enc["output"], decoded_indices)}
        if return_features:
            outputs["features"] = enc["features"]
        return outputs

    def get_architecture_config(self, by_alias: bool = False) -> dict:
        config = copy.deepcopy(self._arch)
        if by_alias:
            config["encoder"] = config.pop("encoder_config")
            config["decoder"] = config.pop("decoder_config")
        return config

    @classmethod
    def load_from_checkpoint(
        cls, checkpoint, map_location=None, model_config=None, strict=True
    ):
        """Build from the checkpoint's ``model_config`` (or ``model_config`` if it has
        none) and load its weights. ``checkpoint`` is a path or a loaded dictionary."""
        if isinstance(checkpoint, dict):
            data = checkpoint
        else:
            data = torch.load(checkpoint, map_location=map_location)
        cfg = data.get("model_config", model_config)
        if cfg is None:
            raise ValueError(
                "Checkpoint is missing 'model_config'; provide model_config to load the model."
            )
        cfg = dict(cfg)
        cfg.pop("model_type", None)
        model = cls(**cfg)
        model.load_state_dict(data["model_state_dict"], strict=strict)
        return model
