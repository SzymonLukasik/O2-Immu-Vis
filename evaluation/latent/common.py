"""Data, model and geometry helpers shared by the latent analyses.

Images are read and prepared as for the clinical embeddings: whole raw .tiff images of the split, arcsinh,
Butterworth denoising, then clipping at the cohort's limit of the panel configuration and division by it.

Paths (each can also be given on the command line of the analyses):
  THESIS_DATA         directory holding the raw split (``train/`` and ``test/`` as read by the clinical code);
                      replaces the ``paths`` entry of the panel configuration
  THESIS_CHECKPOINTS  directory of the checkpoints
  THESIS_RESULTS      results root; the latent analyses write to ``$THESIS_RESULTS/latent``
"""
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PANEL_CONFIG = os.path.join(REPO, "third_party", "immuvis_downstream", "clinical", "archive",
                            "all_panels_config_embeds.yaml")
TOKENIZER = os.path.join(REPO, "third_party", "immuvis", "configs", "all_markers_tokenizer.yaml")

# Checkpoint file names of the models analysed here (in THESIS_CHECKPOINTS).
CHECKPOINT_O2IMMUVIS_256 = "checkpoint-equiv-v3-int64-zs-hn-f256-epoch_199.pth"
CHECKPOINT_IMMUVIS_768 = "checkpoint-vanilla-wide-zs-hn-epoch_199.pth"

# Preprocessing of the clinical embeddings (data_overrides of the clinical generation configs).
DATA_OVERRIDES = dict(file_extension="tiff", preprocessing_func="arcsinh", scaling_func="percentile",
                      denoising_func="butterworth", normalization_func=None)

PATCH = 128          # tile side in pixels
STRIDE = 16          # pixels per latent position (128-px tile -> 8 x 8 latent)


def env_path(name, *parts):
    """``$name/parts`` if the variable is set, else None."""
    root = os.environ.get(name)
    return os.path.join(root, *parts) if root else None


def default_results_dir():
    return env_path("THESIS_RESULTS", "latent") or "results/latent"


def checkpoint(path_or_name):
    """A checkpoint path; a bare file name is looked up in THESIS_CHECKPOINTS."""
    if os.path.dirname(path_or_name) or os.path.exists(path_or_name):
        return path_or_name
    root = os.environ.get("THESIS_CHECKPOINTS")
    if not root:
        raise SystemExit(f"{path_or_name}: give a path or set THESIS_CHECKPOINTS")
    return os.path.join(root, path_or_name)


def add_data_arguments(ap):
    ap.add_argument("--panel-config", default=PANEL_CONFIG, help="panel configuration (markers, clip limits)")
    ap.add_argument("--tokenizer", default=TOKENIZER, help="marker tokenizer (265 markers)")
    ap.add_argument("--data-root", default=os.environ.get("THESIS_DATA"),
                    help="directory with the raw split train/ and test/ (default: $THESIS_DATA)")


def load_yaml(path):
    from ruamel.yaml import YAML
    with open(path) as f:
        payload = YAML(typ="safe").load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"YAML must contain a mapping: {path}")
    return payload


def panel_and_tokenizer(args):
    panel = load_yaml(os.path.expandvars(args.panel_config))
    if args.data_root:
        root = os.path.expandvars(args.data_root)
        panel = {**panel, "paths": {"train": os.path.join(root, "train"), "test": os.path.join(root, "test")}}
    return panel, load_yaml(os.path.expandvars(args.tokenizer))


def cohort_dataset(panel, tokenizer, cohort, split):
    """Whole images of one cohort and split, prepared as the clinical embeddings."""
    from o2immuvis.data import MultiplexDataset
    do = DATA_OVERRIDES
    return MultiplexDataset(panels_config={**panel, "datasets": [cohort]}, split=split, marker_tokenizer=tokenizer,
                            transform=None, preprocessing_func=do["preprocessing_func"],
                            scaling_func=do["scaling_func"], denoising_func=do["denoising_func"],
                            normalization_func=do["normalization_func"],
                            operation_order=["transform", "preprocessing", "denoising", "scaling"],
                            unsupported_marker_behavior="error", file_extension=do["file_extension"])


def load_checkpoint_model(path, device="cpu"):
    """Model of a checkpoint, built from its model_config and loaded strictly, in evaluation mode."""
    from o2immuvis import load_model
    model, model_config = load_model(checkpoint(path), device=device, strict=True)
    return model.eval(), model_config


def block_geometry(ch, stride=STRIDE):
    """Per-block gradient and structure tensor of one channel.

    ch (H, W) float -> g, o, anisotropy, intensity on the (H // stride, W // stride) grid, where g is the mean
    gradient (complex, row + i col), o the double-angle vector of the structure tensor (complex; it holds the
    orientation of the gradient, a fibre is perpendicular to it), anisotropy = |o| / trace and intensity the
    block mean of the smoothed channel.
    """
    import torch
    import torch.nn.functional as F
    x = torch.as_tensor(ch, dtype=torch.float32)[None, None]
    for _ in range(3):                                   # three box passes, close to a Gaussian
        x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    ky = torch.tensor([[[[-1., -2, -1], [0, 0, 0], [1, 2, 1]]]]) / 8
    kx = torch.tensor([[[[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]]]) / 8
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gy, gx = F.conv2d(xp, ky), F.conv2d(xp, kx)
    H, W = ch.shape
    h, w = H // stride, W // stride

    def blk(t):
        return F.avg_pool2d(t[..., :h * stride, :w * stride], stride, stride)[0, 0].numpy()

    g = blk(gy) + 1j * blk(gx)
    Jyy, Jxx, Jyx = blk(gy * gy), blk(gx * gx), blk(gy * gx)
    o = (Jyy - Jxx) + 1j * (2 * Jyx)
    tr = Jyy + Jxx
    aniso = np.abs(o) / (tr + 1e-12)                      # (l1 - l2) / (l1 + l2)
    inten = blk(x)
    return g, o, aniso, inten
