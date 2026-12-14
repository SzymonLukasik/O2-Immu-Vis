"""Encoder hook that turns a cell crop into a cell embedding, for O2-ImmuVis and the base ImmuVis models.

The hook follows the contract of the upstream cell-typing runner, a tuple
``(model, prepare_fn, get_channels, compute_fn, device)`` consumed by
:func:`evaluation.celltyping.patch.generate_embeddings_patch`:

* ``prepare_fn`` applies the ImmuVis preprocessing to one raw ``(C, 32, 32)`` crop;
* ``get_channels`` returns the token ids of the cohort's markers;
* ``compute_fn`` brings a batch of crops to the training scale, encodes it and pools the latent into one
  embedding per cell.

Training scale (``input_format="downpad64"``): the models were trained on 128 px inputs that the encoder
reduces to 64 px (``internal_image_size``). A 32 px cell crop is therefore reduced 2x to 16 px with the same
bilinear resize (``align_corners=False``; for a factor of two this is the 2 x 2 mean) and placed in the
centre of an empty 64 px input, so the encoder's own resize does nothing and a cell is seen at the scale of
training. Zero is the background: crops are masked to the cell and the preprocessing maps 0 to 0. The padding
is symmetric, so it commutes with every D4 transform of the crop.

Pooling: ``spatial_mean`` averages the latent over the 8 x 8 grid (base models). The latent of O2-ImmuVis
is a stack of O(2) fields in their irrep basis, whose spatial mean is not invariant; ``irrep_invariant``
takes the per-pixel invariants of :func:`o2immuvis.readout.per_pixel_invariants` and averages them over the
grid.
"""
import numpy as np
import torch
import yaml
from skimage.filters import butterworth

from o2immuvis import is_equivariant, load_model
from o2immuvis.readout import invariant_spec, per_pixel_invariants

INPUT_FORMATS = ("downpad64",)
POOLINGS = ("spatial_mean", "irrep_invariant")
_TRAINING_INPUT = 64       # internal_image_size of every checkpoint used here
_DOWNSCALE = 2             # downpad64: 32 px crop -> 16 px


def preprocess(img: torch.Tensor, dataset_name: str, clip_limits: dict | None,
               clip_upper_bound: float = 5.0) -> torch.Tensor:
    """ImmuVis preprocessing of one ``(C, H, W)`` crop: arcsinh(x / 5), Butterworth low-pass, clip to [0, ub] / ub.

    ``ub`` is the cohort's clip limit from the panel config (``clip_upper_bound`` if the cohort has none).
    Median denoising is off, as in training.
    """
    arr = img.float().cpu().numpy()
    arr = np.arcsinh(arr / 5.0)
    arr = np.stack(
        [butterworth(arr[c], cutoff_frequency_ratio=0.2, high_pass=False)
         for c in range(arr.shape[0])]
    )
    if clip_limits is not None and dataset_name in clip_limits:
        ub = float(clip_limits[dataset_name])
    else:
        ub = clip_upper_bound
    arr = np.clip(arr, 0, ub) / ub
    return torch.from_numpy(arr).float()


def to_training_scale(x: torch.Tensor, target: int = _TRAINING_INPUT) -> torch.Tensor:
    """``(B, C, 32, 32)`` preprocessed crops -> ``(B, C, 64, 64)``: reduced 2x, centred on a zero input."""
    h, w = x.shape[-2] // _DOWNSCALE, x.shape[-1] // _DOWNSCALE
    x = torch.nn.functional.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    ph, pw = target - x.shape[-2], target - x.shape[-1]
    if ph < 0 or pw < 0 or ph % 2 or pw % 2:
        raise ValueError(f"cannot centre-pad {tuple(x.shape[-2:])} to {target}")
    return torch.nn.functional.pad(x, (pw // 2, pw // 2, ph // 2, ph // 2), value=0.0)


def setup_model(dataset_name: str, checkpoint_path: str, panel_conf_path: str, tokenizer_path: str,
                pooling: str = "spatial_mean", input_format: str = "downpad64", device=None):
    """Load a checkpoint and return ``(model, prepare_fn, get_channels, compute_fn, device)``.

    All markers of the cohort's panel are used, DNA1 and DNA2 included (the models were trained on them).
    """
    if pooling not in POOLINGS:
        raise ValueError(f"pooling={pooling!r}; expected one of {POOLINGS}")
    if input_format not in INPUT_FORMATS:
        raise ValueError(f"input_format={input_format!r}; expected one of {INPUT_FORMATS}")
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(panel_conf_path) as f:
        panel_config = yaml.safe_load(f)
    with open(tokenizer_path) as f:
        tokenizer = yaml.safe_load(f)
    clip_limits = panel_config.get("clip_limits")
    markers = list(panel_config["markers"][dataset_name])
    channel_ids = torch.tensor([tokenizer[m] for m in markers], dtype=torch.long)
    print(f"[hook] {dataset_name}: {len(markers)} markers -> channel ids {channel_ids.tolist()}")

    model, model_config = load_model(checkpoint_path, device=device)
    if model_config["num_channels"] != len(tokenizer):
        raise ValueError(f"checkpoint has num_channels={model_config['num_channels']}, "
                         f"{tokenizer_path} has {len(tokenizer)} markers")
    if model_config["encoder_config"].get("internal_image_size") != _TRAINING_INPUT:
        raise ValueError("the training-scale input assumes the checkpoint's internal_image_size is 64")
    equivariant = is_equivariant(model_config)
    if pooling == "irrep_invariant" and not equivariant:
        raise ValueError("irrep_invariant pooling needs the O2-ImmuVis latent; use spatial_mean")
    print(f"[hook] loaded {'O2-ImmuVis' if equivariant else 'ImmuVis'} from {checkpoint_path}")

    spec = None     # irrep layout of the latent, read from the encoder's output field type on the first batch

    def get_channels(tid, dataset):
        return channel_ids

    def prepare_fn(x_raw, mask_raw, tid, dataset):
        return preprocess(x_raw, dataset_name, clip_limits), mask_raw

    def compute_fn(model, x, channels, mask, device, batch_size):
        nonlocal spec
        if isinstance(x, (list, tuple)):
            x_list = [item.to(device, dtype=torch.float32) for item in x]
            channels_list = [ch.to(device) for ch in channels]
        else:
            x_list = [x.to(device, dtype=torch.float32)]
            channels_list = [channels.to(device)]
        crops = to_training_scale(torch.stack(x_list))
        ids = torch.stack(channels_list)

        with torch.no_grad():
            latent = model.encode(crops, ids)["output"]
            if pooling == "spatial_mean":
                tokens = latent.mean(dim=(2, 3))
            else:
                if spec is None:
                    spec = invariant_spec(model._latent_type)
                tokens = per_pixel_invariants(latent, spec).mean(dim=(2, 3))
        return None, tokens, None, None

    return model, prepare_fn, get_channels, compute_fn, device
