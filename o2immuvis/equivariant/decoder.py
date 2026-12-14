"""Decoder of O2-ImmuVis: one equivariant ConvNeXt block at the latent resolution,
followed by steerable transposed-convolution upsampling with a frequency schedule."""

import math
from typing import Dict, List, Optional, Tuple

import escnn.nn as e2nn
import torch
import torch.nn as nn

from .modules import BLConvNeXtBlock, EquivariantHyperkernel, EquivariantPixelLN


class EquivariantTransposedConvUpsample(nn.Module):
    """Learnable equivariant upsampling: ``escnn.nn.R2ConvTransposed`` with stride A.

    With ``kernel_size=4, padding=1, output_padding=0`` and A = 2 the output is
    exactly twice the input size, (H - 1) * 2 - 2 + 4 = 2 H, with symmetric padding.
    The output field type may differ from the input one (frequency schedule).
    """

    def __init__(
        self,
        in_type: e2nn.FieldType,
        out_type: e2nn.FieldType,
        upscale_factor: int = 2,
        kernel_size: int = 4,
        padding: int = 1,
        output_padding: int = 0,
    ):
        super().__init__()
        self.in_type = in_type
        self.out_type = out_type
        self.A = int(upscale_factor)
        self.up_conv = e2nn.R2ConvTransposed(
            in_type, out_type,
            kernel_size=kernel_size,
            stride=self.A,
            padding=padding,
            output_padding=output_padding,
            bias=True,
            initialize=True,
        )

    def forward(self, x: e2nn.GeometricTensor) -> e2nn.GeometricTensor:
        return self.up_conv(x)


class O2MultiplexImageDecoder(nn.Module):
    """Equivariant decoder of O2-ImmuVis.

    ::

        z (input_field_dim fields, H_lat x W_lat)
          -> EquivariantHyperkernel, decoder mode: per marker, decoded_field_dim fields
          -> BLConvNeXtBlock -> EquivariantPixelLN -> NormNonLinearity
          -> per stage i (log2(scaling_factor) stages, factor 2 each):
                EquivariantTransposedConvUpsample to field_dim_schedule[i] fields of
                maximum frequency max_freq_schedule[i]
                -> EquivariantPixelLN (post_refine_norm) -> NormNonLinearity
          -> 1x1 R2Conv to num_outputs trivial fields (mean, log-variance)
          -> centre crop to output_size
          -> (B, C, H_out, W_out, num_outputs)

    Both schedules default to the bottleneck values at every stage.
    """

    def __init__(
        self,
        input_field_dim: int,
        decoded_field_dim: int,
        scaling_factor: int,
        num_channels: int,
        gspace,
        bl_repr,
        hyperkernel_config: Dict,
        max_freq_schedule: Optional[List[int]] = None,
        field_dim_schedule: Optional[List[int]] = None,
        num_outputs: int = 2,
        use_gating: bool = True,
        use_layerscale: bool = True,
        use_norm: bool = True,
        in_block_norm: bool = True,
        layerscale_init: float = 1e-6,
        gate_bias_init: float = 1.0,
        mean_head_bias_init: float = -2.2,
        post_refine_norm: bool = False,
        refine_norm_type: str = 'pixel_ln',
        upsample_type: str = 'pixel_shuffle',
        upsample_kernel_size: int = 4,
        upsample_padding: int = 1,
        upsample_output_padding: int = 0,
        norm_act_function: str = 'n_relu',
    ):
        """
        Args:
            input_field_dim: fields of the encoder latent.
            decoded_field_dim: fields after the decoder hyperkernel (bottleneck).
            scaling_factor: total upsampling factor, a power of 2.
            num_channels: size of the marker vocabulary.
            gspace, bl_repr: the encoder's gspace and its field representation.
            hyperkernel_config: ``use_bias`` and ``intertwiner_basis`` of the
                decoder hyperkernel.
            max_freq_schedule: maximum frequency of the fields after each stage.
            field_dim_schedule: number of fields after each stage.
            use_norm: EquivariantPixelLN after the bottleneck block.
            in_block_norm: EquivariantPixelLN inside the bottleneck block.
            mean_head_bias_init: initial bias of the mean output.
            post_refine_norm: EquivariantPixelLN after every upsampling stage.
            refine_norm_type: only ``'pixel_ln'`` is available.
            upsample_type: only ``'transposed_conv'`` is available and must be given
                explicitly (the default ``'pixel_shuffle'`` raises an error).
            upsample_kernel_size, upsample_padding, upsample_output_padding: geometry
                of the transposed convolutions.
            norm_act_function: gate function of the escnn NormNonLinearity
                (``'n_relu'``, ``'n_softplus'``, ``'n_sigmoid'``).
        """
        super().__init__()
        self.scaling_factor = scaling_factor
        self.num_outputs = num_outputs
        self.decoded_field_dim = decoded_field_dim
        self.input_field_dim = input_field_dim
        self.repr_dim_bottleneck = bl_repr.size
        self.num_stages = int(math.log2(scaling_factor))
        assert 2 ** self.num_stages == scaling_factor, \
            f"scaling_factor must be a power of 2, got {scaling_factor}"

        bottleneck_max_freq = self._infer_max_freq_from_repr(bl_repr)
        if max_freq_schedule is None:
            max_freq_schedule = [bottleneck_max_freq] * self.num_stages
        if field_dim_schedule is None:
            field_dim_schedule = [decoded_field_dim] * self.num_stages
        assert len(max_freq_schedule) == self.num_stages, \
            f"max_freq_schedule must have num_stages={self.num_stages} entries"
        assert len(field_dim_schedule) == self.num_stages, \
            f"field_dim_schedule must have num_stages={self.num_stages} entries"
        for f in max_freq_schedule:
            assert 0 <= f <= bottleneck_max_freq, \
                f"max_freq_schedule entry {f} must be in [0, {bottleneck_max_freq}]; " \
                f"the gspace was built with max_freq={bottleneck_max_freq} so higher " \
                f"frequencies are not representable in its irrep cache."

        self.max_freq_schedule = max_freq_schedule
        self.field_dim_schedule = field_dim_schedule

        G = gspace.fibergroup
        bl_reprs_per_stage = [
            bl_repr if f == bottleneck_max_freq else G.bl_regular_representation(f)
            for f in max_freq_schedule
        ]

        self.bottleneck_type = e2nn.FieldType(
            gspace, [bl_repr] * decoded_field_dim,
        )
        stage_types = [
            e2nn.FieldType(gspace, [r] * k)
            for r, k in zip(bl_reprs_per_stage, field_dim_schedule)
        ]
        self.stage_types = stage_types

        self.channel_embed = EquivariantHyperkernel(
            num_channels=num_channels,
            input_fields=input_field_dim,
            output_fields=decoded_field_dim,
            gspace=gspace,
            bl_repr=bl_repr,
            use_bias=hyperkernel_config.get('use_bias', True),
            intertwiner_basis=hyperkernel_config.get('intertwiner_basis', 'full'),
            module_type='decoder',
        )

        self.bottleneck_block = BLConvNeXtBlock(
            in_type=self.bottleneck_type,
            use_gating=use_gating,
            use_norm=in_block_norm,
            use_layerscale=use_layerscale,
            layerscale_init=layerscale_init,
            gate_bias_init=gate_bias_init,
        )
        self.bottleneck_norm = (
            EquivariantPixelLN(self.bottleneck_type, eps=1e-6,
                               center_scalar=True, affine=True)
            if use_norm else nn.Identity()
        )
        self.bottleneck_act = e2nn.NormNonLinearity(
            self.bottleneck_type, function=norm_act_function)
        self.norm_act_function = norm_act_function

        if upsample_type != 'transposed_conv':
            raise ValueError(
                f"upsample_type must be 'transposed_conv' (the only upsampling of the "
                f"O2-ImmuVis decoder in this code base), got {upsample_type!r}"
            )
        if post_refine_norm and refine_norm_type != 'pixel_ln':
            raise ValueError(f"unknown refine_norm_type {refine_norm_type!r}")
        self.upsample_type = upsample_type
        self.upsamples = nn.ModuleList()
        self.refine_norms = nn.ModuleList()
        self.refine_acts = nn.ModuleList()
        prev_type = self.bottleneck_type
        for i in range(self.num_stages):
            target_type = stage_types[i]
            self.upsamples.append(
                EquivariantTransposedConvUpsample(
                    in_type=prev_type,
                    out_type=target_type,
                    upscale_factor=2,
                    kernel_size=upsample_kernel_size,
                    padding=upsample_padding,
                    output_padding=upsample_output_padding,
                )
            )
            self.refine_norms.append(
                EquivariantPixelLN(target_type, eps=1e-6, center_scalar=True, affine=True)
                if post_refine_norm else nn.Identity()
            )
            self.refine_acts.append(
                e2nn.NormNonLinearity(target_type, function=norm_act_function))
            prev_type = target_type

        trivial_out_type = e2nn.FieldType(
            gspace, [gspace.trivial_repr] * num_outputs,
        )
        self.regular2output = e2nn.R2Conv(
            stage_types[-1], trivial_out_type,
            kernel_size=1, padding=0, bias=True, initialize=True,
        )

        self._init_mean_head_bias(mean_head_bias_init)

    @staticmethod
    def _infer_max_freq_from_repr(bl_repr) -> int:
        """Maximum frequency of an O(2) band-limited regular representation: size = 2 + 4 M."""
        R = bl_repr.size
        mf = (R - 2) // 4
        assert R == 2 + 4 * mf, (
            f"bl_repr.size={R} is not of the form 2+4·max_freq; "
            f"is this an O(2) BL-regular representation?"
        )
        return mf

    def _init_mean_head_bias(self, mean_bias: float) -> None:
        """Set the bias of the mean output to ``mean_bias`` and that of the log-variance to 0.

        escnn's R2Conv stores one bias per trivial output field, so the bias has
        ``num_outputs`` entries (0: mean, 1: log-variance).
        """
        bias = getattr(self.regular2output, 'bias', None)
        if bias is None:
            return
        with torch.no_grad():
            bias.zero_()
            bias[0] = float(mean_bias)

    def forward(
        self,
        z,
        indices: torch.Tensor,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """
        z: latent, a tensor ``(B, K_in * R, H, W)`` or a GeometricTensor of it.
        indices: ``(B, C)`` markers to reconstruct.
        output_size: ``(H_out, W_out)``; the output is centre-cropped to it.

        Returns ``(B, C, H_out, W_out, num_outputs)``.
        """
        if isinstance(z, e2nn.GeometricTensor):
            z = z.tensor
        B = z.shape[0]
        C = indices.shape[1]
        K_bn = self.decoded_field_dim
        R_bn = self.repr_dim_bottleneck

        x = self.channel_embed(z, indices)
        _, _, _, H_lat, W_lat = x.shape
        N = B * C
        x = x.reshape(N, K_bn * R_bn, H_lat, W_lat)
        x = e2nn.GeometricTensor(x, self.bottleneck_type)

        x = self.bottleneck_block(x)
        x = self.bottleneck_norm(x)
        x = self.bottleneck_act(x)

        for i in range(self.num_stages):
            x = self.upsamples[i](x)
            x = self.refine_norms[i](x)
            x = self.refine_acts[i](x)

        x = self.regular2output(x).tensor    # (N, num_outputs, H_full, W_full)

        # H_lat * 2**num_stages can exceed the input size; centre-crop to it.
        if output_size is not None:
            _, _, H_full, W_full = x.shape
            H_target, W_target = int(output_size[0]), int(output_size[1])
            if H_full > H_target:
                top = (H_full - H_target) // 2
                x = x[:, :, top:top + H_target, :]
            if W_full > W_target:
                left = (W_full - W_target) // 2
                x = x[:, :, :, left:left + W_target]

        _, _, H_out, W_out = x.shape
        x = x.reshape(B, C, self.num_outputs, H_out, W_out)
        x = x.permute(0, 1, 3, 4, 2)
        return x
