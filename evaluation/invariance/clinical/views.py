"""Clinical patch embeddings of every image in the D4 views, fixed frame (input of ``evaluate.py``).

The tiling is fixed on the original image (the 128 x 128 grid of the clinical pipeline, from the
top-left corner), and each transform is applied to every tile in place, so the set of tiles of an
image is the same in every view and only the model's own dependence on the orientation is measured.
Every view of every tile is encoded (nothing is reused, also not for the invariant models). The
latent is read out as in ``evaluation.clinical.embed`` (per-pixel invariants for O2-ImmuVis, the
latent for a base model), averaged over (h, w) and saved as (C, 1, 1), one directory per view:

    <output_dir>/T_<view>/<name>_<split>_image_patches_{embeddings,metadata}_batch_<i>.{npy,csv}

Config keys besides those of ``embed.generate``:
  views          the views to encode (default: all eight, names as in ``embed.D4``)
  model_source   ``checkpoint`` (default; ``o2immuvis.load_model``) or ``published`` (the published
                 ImmuVis Conv; needs ``model_repo``, ``model_conf``, see ``published.py``)
  max_images     optional, number of images per split (checks on a sample)
"""
import os

import torch

from core.utils import load_yaml
from models.immuvis import get_all_patches

from evaluation.clinical.embed import D4, BatchWriter, load_encoder, make_dataloader, make_readout, run_split
from evaluation.invariance.clinical.published import load_published_model


def generate(cfg: dict) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_yaml(cfg["tokenizer_config"])
    views = cfg.get("views", list(D4))
    if set(views) - set(D4):
        raise ValueError(f"unknown views {sorted(set(views) - set(D4))}")
    if cfg.get("model_source", "checkpoint") == "published":
        model, equivariant = load_published_model(cfg, tokenizer, device), False
    else:
        model, equivariant = load_encoder(cfg, tokenizer, device)
    readout = make_readout(model, equivariant)
    ps = cfg["patch_size"]
    print(f"views: {views}", flush=True)

    for split in cfg["splits"]:
        loader = make_dataloader(cfg, tokenizer, split)
        writers = {T: BatchWriter(os.path.join(cfg["output_dir"], f"T_{T}"), cfg["name"], split)
                   for T in views}

        def embed_image(x, ids, path, panel):
            for patch, (c0, c1) in zip(*get_all_patches(x, ps)):
                for T in views:
                    with torch.no_grad():
                        latent = readout(model.encode(D4[T](patch), ids)["output"])
                    pooled = latent.float().mean((2, 3)).squeeze(0)
                    writers[T].add(pooled[:, None, None].cpu().numpy(), (path, panel, c0, c1))

        run_split(loader, device, ps, cfg["save_every"], embed_image, list(writers.values()),
                  cfg.get("max_images"), f"{split}, {len(views)} views")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
