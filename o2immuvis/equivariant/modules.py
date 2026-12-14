"""Building blocks of the O2-ImmuVis encoder (escnn, group O(2)).

Features are stacks of band-limited regular fields of O(2) (``bl_regular_representation``
of maximum frequency M: one trivial, one sign and two copies of every ``psi_k``,
k = 1..M, stored in the irrep basis). The encoder mirrors the ImmuVis encoder: a
marker-agnostic stem applied to every marker image separately, a marker-conditioned
hyperkernel that merges the markers, and a pan-marker ConvNeXt encoder.
"""

from typing import Dict

import escnn
import escnn.nn as e2nn
import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint

# Tensor assignment with a uint8 mask ("t[mask] = v") raises in recent PyTorch. The
# models were trained and evaluated with uint8 masks accepted as boolean masks, so the
# same conversion is installed whenever this module is imported.
_orig_setitem = torch.Tensor.__setitem__


def _safe_setitem(self, key, value):
    if isinstance(key, torch.Tensor) and key.dtype is torch.uint8:
        key = key.to(torch.bool)
    return _orig_setitem(self, key, value)


torch.Tensor.__setitem__ = _safe_setitem


class EquivariantPixelLN(nn.Module):
    """Per-pixel normalisation of a stack of identical band-limited regular fields.

    At each position independently:
    1. the trivial (frequency-0) component of every field is centred by the mean of
       the trivial components over all fields; other components are left unchanged;
    2. all fields are divided by the mean per-field L2 norm (RMSNorm-like);
    3. affine: one learned scale per field and one learned shift on the trivial
       component of each field.
    Every step commutes with the group action.
    """

    def __init__(
        self,
        in_type: e2nn.FieldType,
        eps: float = 1e-6,
        center_scalar: bool = True,
        affine: bool = True,
    ):
        super().__init__()
        self.in_type = in_type
        self.out_type = in_type
        self.eps = eps
        self.center_scalar = center_scalar
        self.affine = affine

        sizes = [r.size for r in in_type.representations]
        assert len(set(sizes)) == 1, (
            f"EquivariantPixelLN requires uniform field size, got {set(sizes)}"
        )
        self.repr_dim = sizes[0]
        self.n_fields = len(in_type.representations)
        total_channels = self.n_fields * self.repr_dim

        field_indices = torch.arange(self.n_fields).repeat_interleave(self.repr_dim)
        self.register_buffer("field_indices", field_indices)

        # True for the first (trivial) component of each field
        scalar_mask = torch.zeros(total_channels, dtype=torch.bool)
        scalar_mask[::self.repr_dim] = True
        self.register_buffer("scalar_mask", scalar_mask)

        scalar_indices = torch.where(scalar_mask)[0]
        self.register_buffer("scalar_indices", scalar_indices)

        if affine:
            self.gamma = nn.Parameter(torch.ones(self.n_fields))
            if center_scalar:
                self.beta = nn.Parameter(torch.zeros(self.n_fields))
            else:
                self.beta = None

    def forward(self, x: e2nn.GeometricTensor) -> e2nn.GeometricTensor:
        t = x.tensor
        B, C, H, W = t.shape

        if self.center_scalar:
            scalars = t[:, self.scalar_mask, :, :]
            scalar_mean = scalars.mean(dim=1, keepdim=True)
            t = t.clone()
            t[:, self.scalar_mask, :, :] = scalars - scalar_mean

        t_fields = t.view(B, self.n_fields, self.repr_dim, H, W)
        magnitudes = torch.linalg.vector_norm(t_fields, ord=2, dim=2)
        s = magnitudes.mean(dim=1, keepdim=True)
        denom = s + self.eps
        out = t_fields / denom.unsqueeze(2)

        if self.affine:
            gamma = self.gamma.view(1, self.n_fields, 1, 1, 1)
            out = out * gamma

            if self.beta is not None:
                beta = self.beta.view(1, self.n_fields, 1, 1)
                out[:, :, 0, :, :] = out[:, :, 0, :, :] + beta

        out = out.reshape(B, C, H, W)
        return e2nn.GeometricTensor(out, self.out_type)


class EquivariantHyperkernel(nn.Module):
    """Marker-conditioned 1x1 channel mixer acting field-wise on band-limited regular fields.

    For every marker, an embedding table gives the weights of an equivariant linear map
    between field stacks. Two parameterisations of that map are available:

    * ``intertwiner_basis="scalar"``: one weight per (input field, output field) pair,
      acting as ``c * I`` on the field;
    * ``intertwiner_basis="full"``: the full space of O(2) intertwiners. Per pair of
      fields, each irrep type with multiplicity ``m`` in the field gets an ``m x m``
      block of weights that mixes its copies and leaves the irrep axis untouched, so
      ``2 + 4 M`` weights per pair (End(irrep) = R for O(2)).

    Both commute with the group action.

    ``module_type='encoder'``: input ``(B, C * input_fields * R, H, W)``, laid out as
    ``[marker][field][component]``; the map sums over all markers and input fields and
    returns a GeometricTensor of ``output_fields`` fields.

    ``module_type='decoder'``: input is the latent ``(B, input_fields * R, H, W)``; the
    map is applied once per requested marker and returns a plain tensor
    ``(B, C, output_fields * R, H, W)``.

    The optional bias is added only to the trivial component of each output field, the
    only component on which a constant is invariant.
    """

    def __init__(
        self,
        num_channels: int,
        input_fields: int,
        output_fields: int,
        gspace,
        bl_repr,
        use_bias: bool = True,
        intertwiner_basis: str = "scalar",
        module_type: str = "encoder",
    ):
        super().__init__()
        if module_type not in ("encoder", "decoder"):
            raise ValueError(f"module_type must be 'encoder' or 'decoder', got {module_type!r}")
        self.module_type = module_type
        self.num_channels = num_channels
        self.input_fields = input_fields
        self.output_fields = output_fields
        self.repr_dim = bl_repr.size
        self.use_bias = use_bias
        self.intertwiner_basis = intertwiner_basis

        self.out_type = e2nn.FieldType(gspace, [bl_repr] * output_fields)

        if intertwiner_basis == "scalar":
            self.params_per_pair = 1
            self._irrep_groups = None
        elif intertwiner_basis == "full":
            # Group consecutive identical irreps of the field: (offset, multiplicity, irrep dim).
            G = gspace.fibergroup
            groups = []
            i = 0
            offset = 0
            while i < len(bl_repr.irreps):
                irr_id = bl_repr.irreps[i]
                irrep_dim = G.irrep(*irr_id).size
                mult = 1
                while (
                    i + mult < len(bl_repr.irreps)
                    and bl_repr.irreps[i + mult] == irr_id
                ):
                    mult += 1
                groups.append((offset, mult, irrep_dim))
                offset += mult * irrep_dim
                i += mult
            assert offset == self.repr_dim, (
                f"Irrep grouping consumed {offset} channels, expected {self.repr_dim}"
            )
            self._irrep_groups = groups
            self.params_per_pair = sum(m * m for (_, m, _) in groups)
        else:
            raise ValueError(
                f"intertwiner_basis must be 'scalar' or 'full', got {intertwiner_basis!r}"
            )

        self.weights = nn.Embedding(
            num_channels,
            input_fields * output_fields * self.params_per_pair,
        )
        nn.init.normal_(self.weights.weight, std=input_fields ** -0.5)

        if use_bias:
            self.bias = nn.Parameter(torch.zeros(output_fields))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor, indices: torch.Tensor):
        if self.module_type == "encoder":
            return self._forward_encoder(x, indices)
        return self._forward_decoder(x, indices)

    def _forward_encoder(self, x: torch.Tensor, indices: torch.Tensor) -> e2nn.GeometricTensor:
        B, total_c, H, W = x.shape
        C = indices.shape[1]
        K_in = self.input_fields
        K_out = self.output_fields
        R = self.repr_dim
        P = self.params_per_pair

        assert total_c == C * K_in * R, (
            f"EquivariantHyperkernel(encoder) expected {C * K_in * R} channels "
            f"(C={C}, K_in={K_in}, R={R}), got {total_c}"
        )

        x_f = x.view(B, C * K_in, R, H, W)
        F = C * K_in

        w = self.weights(indices).to(x.dtype)                  # (B, C, K_in*K_out*P)
        w = w.view(B, C, K_in, K_out, P)
        w = w.permute(0, 3, 1, 2, 4).reshape(B, K_out, F, P)

        out = self._apply_intertwiner_aggregate(x_f, w, B, K_out, R, H, W)

        if self.use_bias:
            add = out.new_zeros(1, K_out, R, 1, 1)
            add[0, :, 0, 0, 0] = self.bias.to(out.dtype)
            out = out + add

        out = out.reshape(B, K_out * R, H, W)
        return e2nn.GeometricTensor(out, self.out_type)

    def _forward_decoder(self, x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        B, total_c, H, W = x.shape
        C = indices.shape[1]
        K_in = self.input_fields
        K_out = self.output_fields
        R = self.repr_dim
        P = self.params_per_pair

        assert total_c == K_in * R, (
            f"EquivariantHyperkernel(decoder) expected {K_in * R} channels "
            f"(K_in={K_in}, R={R}), got {total_c}"
        )

        x_f = x.view(B, K_in, R, H, W)
        w = self.weights(indices).to(x.dtype)
        w = w.view(B, C, K_in, K_out, P)

        out = self._apply_intertwiner_broadcast(x_f, w, B, C, K_out, R, H, W)

        if self.use_bias:
            add = out.new_zeros(1, 1, K_out, R, 1, 1)
            add[0, 0, :, 0, 0, 0] = self.bias.to(out.dtype)
            out = out + add

        return out.reshape(B, C, K_out * R, H, W)

    def _apply_intertwiner_aggregate(self, x_f, w, B, K_out, R, H, W):
        """Encoder contraction over all F = C * K_in input fields -> (B, K_out, R, H, W)."""
        if self.intertwiner_basis == "scalar":
            return torch.einsum("bfrhw,bef->berhw", x_f, w[..., 0])
        F = x_f.shape[1]
        out = x_f.new_empty(B, K_out, R, H, W)
        param_offset = 0
        for (offset, mult, irrep_dim) in self._irrep_groups:
            length = mult * irrep_dim
            x_grp = x_f[:, :, offset:offset + length].view(B, F, mult, irrep_dim, H, W)
            w_grp = w[:, :, :, param_offset:param_offset + mult * mult].view(
                B, K_out, F, mult, mult,
            )
            out_grp = torch.einsum("befnm,bfmdhw->bendhw", w_grp, x_grp)
            out[:, :, offset:offset + length] = out_grp.reshape(B, K_out, length, H, W)
            param_offset += mult * mult
        return out

    def _apply_intertwiner_broadcast(self, x_f, w, B, C, K_out, R, H, W):
        """Decoder contraction, per marker, over the K_in latent fields.

        x_f: (B, K_in, R, H, W); w: (B, C, K_in, K_out, P); returns (B, C, K_out, R, H, W).
        """
        if self.intertwiner_basis == "scalar":
            return torch.einsum("bkrhw,bcke->bcerhw", x_f, w[..., 0])

        out = x_f.new_empty(B, C, K_out, R, H, W)
        param_offset = 0
        for (offset, mult, irrep_dim) in self._irrep_groups:
            length = mult * irrep_dim
            x_grp = x_f[:, :, offset:offset + length].view(
                B, self.input_fields, mult, irrep_dim, H, W,
            )
            w_grp = w[:, :, :, :, param_offset:param_offset + mult * mult].view(
                B, C, self.input_fields, K_out, mult, mult,
            )
            out_grp = torch.einsum("bckenm,bkmdhw->bcendhw", w_grp, x_grp)
            out[:, :, :, offset:offset + length] = out_grp.reshape(
                B, C, K_out, length, H, W,
            )
            param_offset += mult * mult
        return out


class O2MultiplexImageEncoder(nn.Module):
    """O(2)-equivariant encoder of multiplex images.

    Each marker image passes the marker-agnostic stem (an
    :class:`EquivariantConvNeXtEncoder` on one trivial input channel); the
    :class:`EquivariantHyperkernel` merges the markers field-wise; a non-linearity
    follows; the pan-marker :class:`EquivariantConvNeXtEncoder` gives the latent, a
    GeometricTensor of ``pm_embedding_dims[-1]`` band-limited regular fields.
    """

    def __init__(
            self,
            num_channels: int,
            ma_layers_blocks,
            ma_embedding_dims,
            hyperkernel_config,
            pm_layers_blocks,
            pm_embedding_dims,
            maximum_frequency,
            include_stem,
            latent_nonlinearity,
            use_gating: bool = True,
            use_norm: bool = False,
            use_layerscale: bool = True,
            layerscale_init: float = 1e-6,
            gate_bias_init: float = 1.0,
            pool_use_act: bool = True,
            antialiased_downsample: bool = True,
            antialiased_stem: bool | None = None,
            nonlinearity: str = "norm",
            fourier_N: int = 8,
            ma_grad_checkpoint: bool = False,
            use_hyperkernel_act: bool = True,
    ):
        """
        Args:
            num_channels: number of all markers (size of the marker vocabulary).
            ma_layers_blocks, ma_embedding_dims: blocks and fields per stage of the
                marker-agnostic stem.
            hyperkernel_config: ``embedding_dim`` (output fields), ``use_bias``,
                ``intertwiner_basis``; ``kernel_size``/``stride`` must be 1 and
                ``padding`` 0.
            pm_layers_blocks, pm_embedding_dims: blocks and fields per pan-marker stage.
            maximum_frequency: maximum frequency M of the band-limited regular fields.
            latent_nonlinearity: stored in the configuration; the encoder applies no
                non-linearity to the latent.
            pool_use_act: non-linearity after each downsampling / stage-entry
                convolution (off in the ``no_transition_act`` ablation).
            nonlinearity: ``'norm'`` (escnn NormNonLinearity) or ``'fourier_elu'``.
            ma_grad_checkpoint: activation checkpointing of the stem blocks during
                training (memory only; no parameters, no effect in evaluation).
            use_hyperkernel_act: non-linearity after the hyperkernel (off in the
                ``no_transition_act`` ablation).
        """
        super().__init__()
        self.latent_nonlinearity = latent_nonlinearity

        # One gspace shared by every module: escnn compares field types by the identity
        # of their gspace. Its frequency cap is 2 M, because the kernel bases of R2Conv
        # between fields of maximum frequency M contain irreps up to 2 M.
        self._gspace = escnn.gspaces.flipRot2dOnR2(
            N=-1, maximum_frequency=2 * maximum_frequency
        )

        self.marker_agnostic_encoder = EquivariantConvNeXtEncoder(
            input_channels=1,
            layers_blocks=ma_layers_blocks,
            embedding_dims=ma_embedding_dims,
            maximum_frequency=maximum_frequency,
            use_gating=use_gating,
            use_norm=use_norm,
            use_layerscale=use_layerscale,
            layerscale_init=layerscale_init,
            gate_bias_init=gate_bias_init,
            pool_use_act=pool_use_act,
            antialiased_downsample=antialiased_downsample,
            antialiased_stem=antialiased_stem,
            gspace=self._gspace,
            nonlinearity=nonlinearity,
            fourier_N=fourier_N,
            grad_checkpoint=ma_grad_checkpoint,
        )

        for k in ("kernel_size", "stride"):
            if k in hyperkernel_config and hyperkernel_config[k] != 1:
                raise ValueError(
                    f"EquivariantHyperkernel is pointwise; got {k}={hyperkernel_config[k]}"
                )
        if hyperkernel_config.get("padding", 0) not in (0, None):
            raise ValueError(
                f"EquivariantHyperkernel is pointwise; got padding={hyperkernel_config['padding']}"
            )

        bl_repr = self._gspace.fibergroup.bl_regular_representation(maximum_frequency)

        K_out = hyperkernel_config["embedding_dim"]
        self.hyperkernel = EquivariantHyperkernel(
            num_channels=num_channels,
            input_fields=ma_embedding_dims[-1],
            output_fields=K_out,
            gspace=self._gspace,
            bl_repr=bl_repr,
            use_bias=hyperkernel_config.get("use_bias", True),
            intertwiner_basis=hyperkernel_config.get("intertwiner_basis", "scalar"),
        )

        # The base ImmuVis encoder has only a LayerNorm after its hyperkernel.
        self.use_hyperkernel_act = use_hyperkernel_act
        self.act = (
            make_act(self.hyperkernel.out_type, nonlinearity, fourier_N)
            if use_hyperkernel_act else e2nn.IdentityModule(self.hyperkernel.out_type)
        )

        self.pan_marker_encoder = EquivariantConvNeXtEncoder(
            input_channels=K_out,
            layers_blocks=pm_layers_blocks,
            embedding_dims=pm_embedding_dims,
            include_stem=False,
            maximum_frequency=maximum_frequency,
            use_gating=use_gating,
            use_norm=use_norm,
            use_layerscale=use_layerscale,
            layerscale_init=layerscale_init,
            gate_bias_init=gate_bias_init,
            pool_use_act=pool_use_act,
            antialiased_downsample=antialiased_downsample,
            input_field_type=self.hyperkernel.out_type,
            gspace=self._gspace,
            nonlinearity=nonlinearity,
            fourier_N=fourier_N,
        )

    def forward(self, x: torch.Tensor, encoded_indices: torch.Tensor, return_features: bool = False) -> Dict:
        """
        Args:
            x: multiplex images ``[B, C, H, W]``.
            encoded_indices: marker indices of the channels ``[B, C]``.
            return_features: also return the output of every stage.

        Returns:
            ``{'output': GeometricTensor}`` and, on request, ``'features'``.
        """
        outputs = {}
        features = []

        B, C, H, W = x.shape
        x = x.reshape(B * C, 1, H, W)
        x = self.marker_agnostic_encoder(x, return_features=return_features)
        if return_features:
            features += x['features']
        x = x['output']

        t = x.tensor
        _, CR, H_ma, W_ma = t.shape
        # Move the marker axis into the field axis; every field stays a contiguous block.
        t = t.view(B, C, CR, H_ma, W_ma).reshape(B, C * CR, H_ma, W_ma)

        x = self.hyperkernel(t, encoded_indices)
        x = self.act(x)

        x = self.pan_marker_encoder(x, return_features=return_features)
        if return_features:
            features += x['features']
        x = x['output']

        outputs['output'] = x
        if return_features:
            outputs['features'] = features
        return outputs


def apply_bank_gate(mid_feat: e2nn.GeometricTensor, gate: torch.Tensor, repr_dim: int) -> e2nn.GeometricTensor:
    """Multiply every field of ``mid_feat`` by the sigmoid of its own invariant gate.

    mid_feat: fields ``[bl_repr] * n``, tensor ``[B, n * repr_dim, H, W]``;
    gate: plain tensor ``[B, n, H, W]`` (trivial scalars).
    """
    ft = mid_feat.tensor
    B, C, H, W = ft.shape
    assert C % repr_dim == 0
    n_banks = C // repr_dim

    g = torch.sigmoid(gate).view(B, n_banks, 1, H, W)
    ft = ft.view(B, n_banks, repr_dim, H, W) * g
    ft = ft.view(B, n_banks * repr_dim, H, W)

    return e2nn.GeometricTensor(ft, mid_feat.type)


class FieldLayerScale(nn.Module):
    """Equivariant LayerScale: one learned scalar per field, shared by its components."""

    def __init__(self, ftype: e2nn.FieldType, init_value: float = 1e-6):
        super().__init__()
        self.ftype = ftype

        start = 0
        fields = []
        for r in ftype:
            size = r.size
            fields.append((slice(start, start+size), size))
            start += size

        field_indices = torch.empty(start, dtype=torch.long)
        for idx, (sl, _) in enumerate(fields):
            field_indices[sl] = idx
        self.register_buffer("field_indices", field_indices)
        self.n_fields = len(fields)

        self.gamma = nn.Parameter(init_value * torch.ones(1, self.n_fields, 1, 1))

    def forward(self, x: e2nn.GeometricTensor) -> e2nn.GeometricTensor:
        t = x.tensor
        B, C, H, W = t.shape

        idx = self.field_indices.view(1, C, 1, 1).expand(B, -1, -1, -1)
        gamma = self.gamma.expand(B, -1, -1, -1)
        gamma_per_channel = torch.gather(gamma, 1, idx)

        return e2nn.GeometricTensor(t * gamma_per_channel, x.type)


class FourierNormAct(nn.Module):
    """Fourier pointwise ELU on a field type of K copies of bl_regular(max_freq).

    Replaces ``e2nn.NormNonLinearity`` in the ``fourier_elu`` ablation. escnn's
    ``FourierELU`` samples each field on a grid of the group (N rotations x 2 flips),
    applies ELU pointwise and transforms back. Its input representation is the
    spectral regular representation over the same irreps as bl_regular, which is
    checked numerically at construction, so the tensor is only re-wrapped.
    """

    def __init__(self, field_type: e2nn.FieldType, N: int = 8):
        super().__init__()
        gspace = field_type.gspace
        rep = field_type.representations[0]
        assert all(r == rep for r in field_type.representations), \
            "FourierNormAct expects K identical bl_regular fields"
        irreps = list(rep.irreps)
        irreps = [ir for i, ir in enumerate(irreps) if ir not in irreps[:i]]
        self.act = e2nn.FourierELU(gspace, len(field_type), irreps, type="regular", N=N)
        act_rep = self.act.in_type.representations[0]
        assert act_rep.size == rep.size, (act_rep.size, rep.size)
        for _ in range(5):
            g = gspace.fibergroup.sample()
            assert np.allclose(rep(g), act_rep(g), atol=1e-6), \
                "FourierELU input representation differs from bl_regular"
        self.in_type = self.out_type = field_type

    def forward(self, x: e2nn.GeometricTensor) -> e2nn.GeometricTensor:
        y = self.act(e2nn.GeometricTensor(x.tensor, self.act.in_type))
        return e2nn.GeometricTensor(y.tensor, x.type)


def make_act(field_type: e2nn.FieldType, kind: str = "norm", N: int = 8) -> nn.Module:
    """Equivariant non-linearity of the encoder: ``'norm'`` (default) or ``'fourier_elu'``."""
    if kind == "norm":
        return e2nn.NormNonLinearity(field_type)
    if kind == "fourier_elu":
        return FourierNormAct(field_type, N)
    raise ValueError(f"Unknown encoder nonlinearity: {kind!r}")


class BLConvNeXtBlock(nn.Module):
    """Equivariant ConvNeXt block on a stack of band-limited regular fields.

    Field-wise 7x7 steerable convolution, optional :class:`EquivariantPixelLN`, 1x1
    expansion to ``expansion`` times as many fields, equivariant non-linearity, gating
    of every expanded field by an invariant sigmoid gate, 1x1 projection back,
    LayerScale and residual connection.
    """

    def __init__(
        self,
        in_type: e2nn.FieldType,
        expansion: int = 4,
        ksize: int = 7,
        use_gating: bool = True,
        use_norm: bool = False,
        use_layerscale: bool = True,
        layerscale_init: float = 1e-6,
        gate_bias_init: float = 1.0,
        nonlinearity: str = "norm",
        fourier_N: int = 8,
    ):
        super().__init__()

        self.use_gating = use_gating
        self.use_norm = use_norm
        self.use_layerscale = use_layerscale

        gspace = in_type.gspace
        K = len(in_type)
        repr_dim = in_type.representations[0].size
        self._repr_dim = repr_dim

        # groups=K: one steerable kernel per field, no mixing between fields
        self.depthwise = e2nn.R2Conv(
            in_type, in_type,
            kernel_size=ksize, padding=ksize//2, bias=True,
            groups=K,
            initialize=True,
        )

        if use_norm:
            self.norm = EquivariantPixelLN(in_type, eps=1e-6, center_scalar=True, affine=True)

        mid_feat_type = e2nn.FieldType(gspace, list(in_type.representations) * expansion)
        self.mid_feat_type = mid_feat_type

        assert len({r.size for r in in_type.representations}) == 1
        assert len({r.size for r in self.mid_feat_type.representations}) == 1

        self.pw_up_feat = e2nn.R2Conv(in_type, mid_feat_type, kernel_size=1, bias=True, initialize=True)
        self.act = make_act(mid_feat_type, nonlinearity, fourier_N)

        if use_gating:
            # one trivial scalar per expanded field
            gate_type = e2nn.FieldType(gspace, [gspace.trivial_repr] * (expansion * K))
            self.pw_up_gate = e2nn.R2Conv(in_type, gate_type, kernel_size=1, bias=True, initialize=True)

            # gates start mostly open
            if getattr(self.pw_up_gate, "bias", None) is not None and self.pw_up_gate.bias is not None:
                with torch.no_grad():
                    self.pw_up_gate.bias.fill_(gate_bias_init)

        self.pw_down = e2nn.R2Conv(mid_feat_type, in_type, kernel_size=1, bias=True, initialize=True)

        if use_layerscale:
            self.ls = FieldLayerScale(in_type, init_value=layerscale_init)
        self.in_type = in_type
        self.out_type = in_type

    def forward(self, x: e2nn.GeometricTensor):
        y = self.depthwise(x)
        if self.use_norm:
            y = self.norm(y)

        feat = self.pw_up_feat(y)
        feat = self.act(feat)

        if self.use_gating:
            gate = self.pw_up_gate(y).tensor
            feat = apply_bank_gate(feat, gate, repr_dim=self._repr_dim)

        y = self.pw_down(feat)

        if self.use_layerscale:
            y = self.ls(y)

        return x + y


class EscnnConvNeXtBlocks(nn.Module):
    """``num_blocks`` :class:`BLConvNeXtBlock` on one field type."""

    def __init__(
        self,
        in_type: e2nn.FieldType,
        num_blocks: int = 1,
        ksize: int = 7,
        expansion: int = 4,
        use_gating: bool = True,
        use_norm: bool = False,
        use_layerscale: bool = True,
        layerscale_init: float = 1e-6,
        gate_bias_init: float = 1.0,
        nonlinearity: str = "norm",
        fourier_N: int = 8,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                BLConvNeXtBlock(
                    in_type=in_type,
                    ksize=ksize,
                    expansion=expansion,
                    use_gating=use_gating,
                    use_norm=use_norm,
                    use_layerscale=use_layerscale,
                    layerscale_init=layerscale_init,
                    gate_bias_init=gate_bias_init,
                    nonlinearity=nonlinearity,
                    fourier_N=fourier_N,
                )
                for _ in range(num_blocks)
            ]
        )
        self.in_type = self.out_type = in_type
        # Activation checkpointing per block during training: only each block's input
        # is kept and its internals are recomputed in the backward pass. Same values
        # and gradients, one extra forward pass of these blocks.
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x: e2nn.GeometricTensor):
        if self.grad_checkpoint and self.training and torch.is_grad_enabled():
            t = x.tensor
            for blk in self.blocks:
                t = torch.utils.checkpoint.checkpoint(
                    lambda tt, b=blk: b(e2nn.GeometricTensor(tt, self.in_type)).tensor,
                    t, use_reentrant=False,
                )
            return e2nn.GeometricTensor(t, self.in_type)
        for blk in self.blocks:
            x = blk(x)
        return x


class EquivariantConvNeXtEncoder(nn.Module):
    """Equivariant ConvNeXt encoder: per stage a downsampling (or, for the first
    pan-marker stage, a 1x1 type change), optional :class:`EquivariantPixelLN`, optional
    non-linearity, and a stack of :class:`BLConvNeXtBlock`.

    Input: plain tensor ``B x input_channels x H x W`` (trivial fields) or a
    GeometricTensor of ``input_field_type``. Output: ``{'output': GeometricTensor}`` of
    ``embedding_dims[-1]`` band-limited regular fields.
    """

    def __init__(
        self,
        input_channels,
        layers_blocks,
        embedding_dims,
        include_stem: bool = True,
        maximum_frequency: int = 3,
        use_gating: bool = True,
        use_norm: bool = False,
        use_layerscale: bool = True,
        layerscale_init: float = 1e-6,
        gate_bias_init: float = 1.0,
        pool_use_act: bool = True,
        antialiased_downsample: bool = True,
        antialiased_stem: bool | None = None,
        input_field_type=None,
        gspace=None,
        nonlinearity: str = "norm",
        fourier_N: int = 8,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.pool_use_act = pool_use_act
        self.use_norm = use_norm
        self.antialiased_downsample = antialiased_downsample
        # None: the stem follows antialiased_downsample
        self.antialiased_stem = (
            antialiased_downsample if antialiased_stem is None else antialiased_stem
        )

        self.max_freq = maximum_frequency
        self.r2_act = gspace
        self.G = self.r2_act.fibergroup
        bl_repr = self.G.bl_regular_representation(self.max_freq)
        self.bl_repr = bl_repr

        if input_field_type is not None:
            self.input_type = input_field_type
        else:
            self.input_type = e2nn.FieldType(
                self.r2_act, [self.r2_act.trivial_repr] * input_channels
            )

        # embedding_dims counts fields (copies of bl_repr), not channels
        stage_types = [e2nn.FieldType(self.r2_act, [bl_repr] * d) for d in embedding_dims]

        self.poolings = nn.ModuleList()
        prev_type = self.input_type
        for idx, out_type in enumerate(stage_types):
            if idx == 0 and not include_stem:
                # No downsampling: a 1x1 convolution changes the field type only.
                self.poolings.append(
                    nn.Sequential(
                        e2nn.R2Conv(
                            prev_type, out_type,
                            kernel_size=1, stride=1, padding=0,
                            bias=True, initialize=True,
                        ),
                    )
                )
            else:
                is_stem = (idx == 0 and include_stem)
                use_antialiased = self.antialiased_stem if is_stem else antialiased_downsample
                if use_antialiased:
                    # Gaussian blur with stride 2, then a 1x1 convolution.
                    downsample = nn.Sequential(
                        e2nn.PointwiseAvgPoolAntialiased(
                            prev_type, sigma=0.66, stride=2,
                        ),
                        e2nn.R2Conv(
                            prev_type, out_type,
                            kernel_size=1, stride=1, padding=0,
                            bias=True, initialize=True,
                        ),
                    )
                else:
                    downsample = nn.Sequential(
                        e2nn.R2Conv(
                            prev_type, out_type,
                            kernel_size=4, stride=2, padding=1,
                            bias=True, initialize=True,
                        ),
                    )
                self.poolings.append(downsample)
            prev_type = out_type

        if use_norm:
            self.pool_norms = nn.ModuleList(
                [EquivariantPixelLN(t, eps=1e-6, center_scalar=True, affine=True) for t in stage_types]
            )

        if self.pool_use_act:
            self.acts = nn.ModuleList(
                [make_act(t, nonlinearity, fourier_N) for t in stage_types]
            )

        self.blocks = nn.ModuleList(
            [
                EscnnConvNeXtBlocks(
                    in_type=t,
                    num_blocks=n,
                    use_gating=use_gating,
                    use_norm=use_norm,
                    use_layerscale=use_layerscale,
                    layerscale_init=layerscale_init,
                    gate_bias_init=gate_bias_init,
                    nonlinearity=nonlinearity,
                    fourier_N=fourier_N,
                    grad_checkpoint=grad_checkpoint,
                )
                for t, n in zip(stage_types, layers_blocks)
            ]
        )

        self.out_type = self.blocks[-1].out_type

    def forward(self, x, return_features: bool = False) -> Dict:
        outputs = {}
        features = []

        if isinstance(x, e2nn.GeometricTensor):
            assert x.type == self.input_type, (
                "EquivariantConvNeXtEncoder received a GeometricTensor whose "
                "FieldType does not match self.input_type"
            )
            g = x
        else:
            g = e2nn.GeometricTensor(x, self.input_type)

        for i, (pool, blk) in enumerate(zip(self.poolings, self.blocks)):
            g = pool(g)
            if self.use_norm:
                g = self.pool_norms[i](g)
            if self.pool_use_act:
                g = self.acts[i](g)
            g = blk(g)
            if return_features:
                features.append(g)

        outputs["output"] = g
        if return_features:
            outputs["features"] = features
        return outputs
