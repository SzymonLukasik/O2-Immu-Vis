"""Patch embeddings of the clinical images (stage 1 of the clinical evaluation).

Every image is tiled from the top-left corner into 128 x 128 patches (``get_all_patches`` of the
upstream code; a remainder at the right or bottom edge is dropped), and each patch is encoded by the
frozen encoder. The checkpoint's ``internal_image_size`` of 64 reduces each patch 2x inside the
model, the scale of training.

Readout:
  O2-ImmuVis   per-pixel invariants of the latent (``o2immuvis.readout.per_pixel_invariants``),
               shape (C_inv, h, w). A spatial mean over the raw latent would not be invariant; the
               mean over (h, w) that the evaluation loader takes (``batch_agg: mean``) of the
               per-pixel invariants is.
  base model   the latent itself, (C, h, w).
With ``tta: true`` every patch is encoded in the eight D4 views in one batch; each latent is
averaged over (h, w) and the eight vectors are averaged, saved as (C, 1, 1). The pooled identity
view is written as well, to ``<output_dir>_identity``, to check it against a single-view run.

Output, per split and per ``save_every`` images of the data loader:
  <output_dir>/<name>_<split>_image_patches_embeddings_batch_<i>.npy
  <output_dir>/<name>_<split>_image_patches_metadata_batch_<i>.csv   (img_path, panel, coords0, coords1)
This is the format read by the ``immuvis`` loader of the evaluation stage, which finds the files by
``<name>``.
"""
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from core.utils import load_yaml
from models.immuvis import get_all_patches

# The eight elements of D4 acting on the last two axes; hflip flips the last axis, and
# rotK_hflip is hflip applied after rotK. The order is the order of the TTA mean.
D4 = {
    "identity": lambda t: t,
    "rot90": lambda t: torch.rot90(t, 1, (-2, -1)),
    "rot180": lambda t: torch.rot90(t, 2, (-2, -1)),
    "rot270": lambda t: torch.rot90(t, 3, (-2, -1)),
    "hflip": lambda t: torch.flip(t, (-1,)),
    "rot90_hflip": lambda t: torch.flip(torch.rot90(t, 1, (-2, -1)), (-1,)),
    "rot180_hflip": lambda t: torch.flip(torch.rot90(t, 2, (-2, -1)), (-1,)),
    "rot270_hflip": lambda t: torch.flip(torch.rot90(t, 3, (-2, -1)), (-1,)),
}

# Data pipeline of the clinical images: raw tiff -> arcsinh -> Butterworth denoising -> percentile
# clipping by the per-dataset clip limits of the panel config. Training read patches with arcsinh
# already applied; the clinical split is raw, so arcsinh is applied here.
DATA_DEFAULTS = {
    "file_extension": "tiff",
    "preprocessing_func": "arcsinh",
    "scaling_func": "percentile",
    "denoising_func": "butterworth",
    "normalization_func": None,
    "operation_order": ["transform", "preprocessing", "denoising", "scaling"],
    "unsupported_marker_behavior": "error",
}


class BatchWriter:
    """Collects patch embeddings and writes them in the batch format of the loader."""

    def __init__(self, outpath, prefix, split):
        self.outpath, self.prefix, self.split = outpath, prefix, split
        self.embeddings, self.metadata, self.index = [], [], 0
        os.makedirs(outpath, exist_ok=True)

    def add(self, embedding, metadata):
        self.embeddings.append(embedding)
        self.metadata.append(metadata)

    def flush(self):
        if not self.embeddings:
            return
        stem = os.path.join(self.outpath, f"{self.prefix}_{self.split}_image_patches")
        np.save(f"{stem}_embeddings_batch_{self.index}.npy", np.stack(self.embeddings))
        pd.DataFrame(self.metadata, columns=["img_path", "panel", "coords0", "coords1"]).to_csv(
            f"{stem}_metadata_batch_{self.index}.csv", index=False)
        self.embeddings, self.metadata, self.index = [], [], self.index + 1


def load_encoder(cfg, tokenizer, device):
    """Model from the checkpoint's ``model_config`` (strict load unless ``strict_loading: false``)."""
    from o2immuvis import is_equivariant, load_model

    model, model_config = load_model(cfg["checkpoint_path"], device=device,
                                     strict=cfg.get("strict_loading", True))
    if model_config["num_channels"] != len(tokenizer):
        raise ValueError(f"checkpoint num_channels={model_config['num_channels']} but "
                         f"{cfg['tokenizer_config']} has {len(tokenizer)} markers")
    model = model.to(device).eval()
    print(f"Model loaded from {cfg['checkpoint_path']} (internal_image_size="
          f"{model_config['encoder_config'].get('internal_image_size')}, "
          f"{'O(2)-equivariant' if is_equivariant(model_config) else 'base model'})")
    return model, is_equivariant(model_config)


def make_readout(model, equivariant):
    """Map from the encoder latent (B, C, h, w) to the saved per-pixel features."""
    if not equivariant:
        return lambda latent: latent
    from o2immuvis.readout import per_pixel_invariants
    return lambda latent: per_pixel_invariants(latent, model._latent_type)


def make_dataloader(cfg, tokenizer, split):
    from o2immuvis.data import MultiplexDataset, PanelBatchSampler

    panels = load_yaml(cfg["panel_config"])
    if cfg.get("datasets"):
        panels = {**panels, "datasets": cfg["datasets"]}
    if cfg.get("data_root"):
        panels = {**panels, "paths": {s: os.path.join(cfg["data_root"], s) for s in ("train", "test")}}
    data = {**DATA_DEFAULTS, **cfg.get("data_overrides", {})}
    dataset = MultiplexDataset(
        panels_config=panels, split=split, marker_tokenizer=tokenizer, transform=None,
        preprocessing_func=data["preprocessing_func"], scaling_func=data["scaling_func"],
        denoising_func=data["denoising_func"], normalization_func=data["normalization_func"],
        operation_order=data["operation_order"],
        unsupported_marker_behavior=data["unsupported_marker_behavior"],
        file_extension=data["file_extension"])
    loader = DataLoader(dataset, batch_sampler=PanelBatchSampler(dataset, cfg["batch_size"], shuffle=False),
                        num_workers=cfg["num_workers"])
    print(f"\nEmbedding {split} ({len(dataset)} images)...")
    return loader


def run_split(dataloader, device, patch_size, save_every, embed_image, writers, max_images=None,
              desc=""):
    """Calls ``embed_image(x, ids, img_path, panel)`` for every image at least one patch large.

    ``max_images`` (optional) stops after that many images, for checks on a sample.
    """
    n_img = 0
    for i, (img, channel_ids, panel_idx, img_path) in enumerate(tqdm(dataloader, desc=desc)):
        B, C, H, W = img.shape
        if H < patch_size or W < patch_size:
            print(f"Image smaller than patch size: {img.shape} at {img_path[0]}")
            continue
        if max_images is not None and n_img >= max_images:
            break
        n_img += B
        channel_ids = channel_ids.to(device=device, dtype=torch.long)
        for b in range(B):
            x = img[b:b + 1].to(torch.float32).to(device)
            embed_image(x, channel_ids[b:b + 1], os.path.realpath(img_path[b]), str(panel_idx[b]))
        if (i + 1) % save_every == 0:
            for w in writers:
                w.flush()
    for w in writers:
        w.flush()


def generate(cfg: dict) -> None:
    """Patch embeddings of one model (one entry of a generation config)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_yaml(cfg["tokenizer_config"])
    model, equivariant = load_encoder(cfg, tokenizer, device)
    readout = make_readout(model, equivariant)
    ps, tta = cfg["patch_size"], cfg.get("tta", False)
    views = list(D4.values())

    for split in cfg["splits"]:
        loader = make_dataloader(cfg, tokenizer, split)
        out = BatchWriter(cfg["output_dir"], cfg["name"], split)
        writers = [out]
        if tta:
            ident = BatchWriter(cfg["output_dir"].rstrip("/") + "_identity", cfg["name"], split)
            writers.append(ident)

        def embed_image(x, ids, path, panel):
            ids8 = ids.repeat(len(views), 1)
            for patch, (c0, c1) in zip(*get_all_patches(x, ps)):
                meta = (path, panel, c0, c1)
                with torch.no_grad():
                    if tta:
                        batch = torch.cat([f(patch) for f in views], 0)
                        pooled = readout(model.encode(batch, ids8)["output"]).float().mean((2, 3))
                        out.add(pooled.mean(0)[:, None, None].cpu().numpy(), meta)
                        ident.add(pooled[0][:, None, None].cpu().numpy(), meta)
                    else:
                        latent = readout(model.encode(patch, ids)["output"])
                        out.add(latent.cpu().numpy().squeeze(0), meta)

        run_split(loader, device, ps, cfg["save_every"], embed_image, writers,
                  cfg.get("max_images"), f"Embedding {split} images" + (" (TTA x8)" if tta else ""))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
