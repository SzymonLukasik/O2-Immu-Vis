"""Per-pixel D4-invariant readout of the O2-ImmuVis latent.

The latent is a stack of band-limited regular fields of O(2), each stored in its irrep
basis as ``[trivial, sign, psi_1, psi_1, psi_2, psi_2]`` (maximum frequency 2: 10
channels per field). A spatial mean of these channels is not invariant to rotations and
reflections of the input. Per pixel, the readout keeps the trivial component, the
absolute value of the sign component and the Euclidean norm of every two-dimensional
``psi_k`` block, so that 6 invariants per field remain. Their spatial mean is the pooled
invariant embedding used for cell typing and clinical prediction.
"""

from typing import List, Sequence, Tuple, Union

import torch

_IRREP_OPS = {"trivial": (1, lambda b: b), "sign": (1, lambda b: b.abs())}

Spec = Sequence[Tuple[str, int]]


def invariant_spec(field_type) -> List[Tuple[str, int]]:
    """Flat ``(irrep name, multiplicity)`` list of a latent FieldType, field by field.

    It is read off the encoder's output FieldType, so it follows the field type of the
    latent and not the one of the marker-agnostic stem. The list is the pattern of one
    field repeated once per field; grouping by irrep type would keep the channel count
    but slice every field wrongly.
    """
    group = field_type.gspace.fibergroup
    reprs = field_type.representations
    per_field: List[Tuple[str, int]] = []
    for irrep_id in reprs[0].irreps:
        dim = group.irrep(*irrep_id).size
        if dim == 1:
            per_field.append(("trivial" if tuple(irrep_id) == (0, 0) else "sign", 1))
        elif dim == 2:
            per_field.append((f"psi_{irrep_id[-1]}", 1))
        else:
            raise ValueError(f"irrep {irrep_id} has dim {dim}; no defined invariant")
    return per_field * len(reprs)


def per_pixel_invariants(latent: torch.Tensor, field_type: Union[Spec, object]) -> torch.Tensor:
    """``(B, C, H, W)`` latent -> ``(B, C_inv, H, W)`` D4-invariant features.

    ``field_type`` is the escnn FieldType of the latent (``model._latent_type`` after
    ``model.encode``) or a spec returned by :func:`invariant_spec`.
    """
    spec = field_type if isinstance(field_type, (list, tuple)) else invariant_spec(field_type)
    B, _, H, W = latent.shape
    parts, offset = [], 0
    for name, mult in spec:
        if name in _IRREP_OPS:
            d, op = _IRREP_OPS[name]
            parts.append(op(latent[:, offset:offset + mult * d]))
        elif name.startswith("psi_"):
            d = 2
            block = latent[:, offset:offset + mult * d].view(B, mult, 2, H, W)
            parts.append(block.norm(dim=2))
        else:
            raise ValueError(f"unknown irrep {name!r}")
        offset += mult * d
    assert offset == latent.shape[1], (
        f"spec consumed {offset} channels, latent has {latent.shape[1]}")
    return torch.cat(parts, dim=1)
