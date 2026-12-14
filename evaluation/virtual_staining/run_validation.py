"""Leave-one-marker-out virtual staining on a held-out panel.

Every channel of every test image is held out once: the model receives the other C - 1 channels, fully dense,
and predicts the held-out one. One row per (image, held-out channel) is written with the per-image MSE,
Pearson correlation and mean predicted log-variance, the same metrics restricted to dark and bright pixels, and
the sufficient statistics (sums of prediction, target, their squares and product, squared error, pixel count)
from which the pooled per-marker Pearson correlation is computed by ``aggregate.py``.

The architecture is always taken from the checkpoint's ``model_config``; the training config given with
``--config`` only supplies the data pipeline (tokenizer, crop size, preprocessing). The models take a 128 px
input, work at their internal resolution and upscale the reconstruction back to 128 px, so the reconstruction is
scored at the input resolution against the unmodified target.

Usage (from the repository root):

    python -m evaluation.virtual_staining.run_validation \\
        --config training/configs/o2immuvis_256.yaml \\
        --panel-config evaluation/virtual_staining/configs/panels_hn.yaml \\
        --checkpoint "$THESIS_CHECKPOINTS/checkpoint-equiv-v3-int64-zs-hn-f256-epoch_199.pth" \\
        --output-dir "$THESIS_RESULTS/virtual_staining/loo_hn_o2immuvis_256_e199" \\
        --save-maps-path "$THESIS_RESULTS/loo_maps/loo_hn_o2immuvis_256_e199.npz"
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from ruamel.yaml import YAML
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from o2immuvis import load_model
from o2immuvis.configuration import TrainingConfig
from o2immuvis.data import MultiplexDataset, TestCrop


def parse_args():
    parser = argparse.ArgumentParser(
        description="Leave-one-marker-out virtual staining on a held-out panel.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, required=True,
                        help="Training config YAML (data pipeline only; the architecture comes from the "
                             "checkpoint).")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to the model checkpoint (.pth).")
    parser.add_argument("--panel-config", type=str, default=None,
                        help="Panel config that replaces the config's panel_config, e.g. the panel of the "
                             "held-out cohort only. ${VAR} references in its data paths are expanded.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="validation_results")
    parser.add_argument("--dark-threshold", type=float, default=0.05,
                        help="Threshold on the normalised mean intensity that separates dark from bright "
                             "pixels.")
    parser.add_argument("--forward-batch-size", type=int, default=4,
                        help="Number of leave-one-out variants per forward pass. Bounds the GPU memory; the "
                             "escnn layers of the equivariant model need a small value.")
    parser.add_argument("--limit-images", type=int, default=None,
                        help="Evaluate only the first N test images (smoke test).")
    parser.add_argument("--save-maps-path", type=str, default=None,
                        help="If set, write the per-pixel predicted mean (after the sigmoid), predicted "
                             "log-variance and target of every held-out prediction to this .npz. These maps are "
                             "the input of the calibration analysis (evaluation/calibration/extract.py).")
    return parser.parse_args()


def read_panel_config(path):
    """Load a panel config YAML and expand environment variables in its data paths."""
    yaml = YAML(typ="safe")
    with open(os.path.expandvars(path), "r") as f:
        panel = yaml.load(f)
    panel["paths"] = {split: os.path.expandvars(p) for split, p in panel["paths"].items()}
    return panel


def create_leave_one_out_batch(img, channel_ids):
    """One variant per channel, with that channel held out."""
    C, H, W = img.shape
    masked_indices = torch.arange(C, device=img.device, dtype=torch.long).unsqueeze(1)  # [C, 1]

    keep_mask = torch.ones((C, C), dtype=torch.bool, device=img.device)
    keep_mask.scatter_(1, masked_indices, False)  # row i keeps every channel but i

    img_expanded = img.unsqueeze(0).expand(C, -1, -1, -1)
    channel_ids_expanded = channel_ids.unsqueeze(0).expand(C, -1)

    perturbed_batch = img_expanded[keep_mask].view(C, C - 1, H, W)
    input_channel_ids = channel_ids_expanded[keep_mask].view(C, C - 1)
    output_channel_ids = channel_ids[masked_indices]      # [C, 1]
    target_channels = img[masked_indices]                 # [C, 1, H, W]
    return perturbed_batch, input_channel_ids, output_channel_ids, masked_indices, target_channels


def compute_dark_bright_metrics(mi, target, dark_mask, bright_mask):
    """MSE and Pearson restricted to dark and to bright pixels."""
    metrics = {}

    for label, mask in (("dark", dark_mask), ("bright", bright_mask)):
        if not mask.any():
            continue
        mi_r = mi[:, :, mask]
        target_r = target[:, :, mask]

        mse_r = (mi_r - target_r).pow(2).mean()
        mi_mean_r = mi_r.mean(dim=-1, keepdim=True)
        target_mean_r = target_r.mean(dim=-1, keepdim=True)

        if target_r.std() > 1e-8 and mi_r.std() > 1e-8:
            pearson_r = ((mi_r - mi_mean_r) * (target_r - target_mean_r)).mean(dim=-1) / (
                mi_r.std(dim=-1) * target_r.std(dim=-1) + 1e-8
            )
        else:
            pearson_r = torch.full((mi.shape[0],), np.nan, device=mi.device)

        metrics[label] = {"mse": mse_r.item(), "pearson": pearson_r.mean().item()}

    return metrics


def load_eval_model(checkpoint_path, num_channels, device):
    """Build the model from the checkpoint's model_config and load its weights strictly."""
    epoch = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True).get("epoch", "unknown")
    print(f"Checkpoint epoch: {epoch}")

    model, model_config = load_model(checkpoint_path, device=device, strict=True)
    if model_config["num_channels"] != num_channels:
        raise ValueError(
            f"Tokenizer has {num_channels} markers but the checkpoint was trained with "
            f"{model_config['num_channels']}. Wrong tokenizer_config for this checkpoint."
        )
    model_type = model_config.get("model_type", "vanilla")
    print(f"Model type: {model_type}")
    model.eval()
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    return model, model_type, epoch


def main():
    args = parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    yaml = YAML(typ="safe")
    with open(args.config, "r") as f:
        raw_config = yaml.load(f)
    if args.panel_config is not None:
        print(f"Panel config overridden: {args.panel_config}")
        raw_config["panel_config"] = read_panel_config(args.panel_config)
    config = TrainingConfig(**raw_config)

    tokenizer = config.tokenizer_config
    inv_tokenizer = {v: k for k, v in tokenizer.items()}
    num_channels = len(tokenizer)
    crop_size = config.input_image_size[0]

    print(f"Number of markers in tokenizer: {num_channels}")
    print(f"Input crop size: {crop_size}")
    print(f"Dark threshold: {args.dark_threshold * 100:.1f}%")
    if args.save_maps_path:
        print(f"Saving per-pixel mean/logvar/target maps to: {args.save_maps_path}")

    model, model_type, ckpt_epoch = load_eval_model(args.checkpoint, num_channels, device)

    test_dataset = MultiplexDataset(
        panels_config=config.panel_config,
        split="test",
        marker_tokenizer=tokenizer,
        transform=TestCrop(crop_size),
        **config.data_config.model_dump(),
    )
    print(f"Test dataset size: {len(test_dataset)} images")

    # batch_size=1: every image is expanded into its own leave-one-out batch, so no panel-homogeneous sampler
    # is needed.
    dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    torch.manual_seed(args.seed)

    os.makedirs(args.output_dir, exist_ok=True)

    all_results = []
    save_maps = args.save_maps_path is not None
    map_store = ({"pred_mean": [], "pred_logvar": [], "target": [],
                  "marker": [], "channel_id": [], "dataset_name": [], "image_path": []}
                 if save_maps else None)

    with torch.no_grad():
        for n_done, (img, channel_ids, ds_name, img_path) in enumerate(
            tqdm(dataloader, desc="Evaluating on test set")
        ):
            if args.limit_images is not None and n_done >= args.limit_images:
                print(f"Stopping after --limit-images {args.limit_images} images")
                break
            img = img.squeeze(0).to(device, dtype=torch.float32)
            channel_ids = channel_ids.squeeze(0).to(device, dtype=torch.long)

            # Dark/bright stratification by the mean intensity over all channels, min-max normalised per image.
            intensity_map = img.mean(dim=0)  # [h, w]
            intensity_min, intensity_max = intensity_map.min(), intensity_map.max()
            normalized_intensity = (intensity_map - intensity_min) / (intensity_max - intensity_min + 1e-8)
            dark_mask = normalized_intensity < args.dark_threshold
            bright_mask = normalized_intensity >= args.dark_threshold

            (
                perturbed_batch,
                input_channel_ids,
                output_channel_ids,
                masked_indices,
                target_channels,
            ) = create_leave_one_out_batch(img, channel_ids)

            chunk = max(1, args.forward_batch_size)
            output_chunks = []
            for start in range(0, perturbed_batch.shape[0], chunk):
                end = start + chunk
                out_chunk = model(
                    perturbed_batch[start:end],
                    input_channel_ids[start:end],
                    output_channel_ids[start:end],
                )["output"]
                output_chunks.append(out_chunk)
            output = torch.cat(output_chunks, dim=0)

            mi, logvar = output.unbind(dim=-1)
            mi = torch.sigmoid(mi)

            if mi.shape != target_channels.shape:
                raise RuntimeError(
                    f"Output shape {tuple(mi.shape)} != target shape "
                    f"{tuple(target_channels.shape)} for model_type={model_type}."
                )

            mse_overall = (mi - target_channels).pow(2).mean(dim=(2, 3))
            mi_mean = mi.mean(dim=(2, 3), keepdim=True)
            target_mean = target_channels.mean(dim=(2, 3), keepdim=True)
            pearson_overall = ((mi - mi_mean) * (target_channels - target_mean)).mean(dim=(2, 3)) / (
                mi.std(dim=(2, 3)) * target_channels.std(dim=(2, 3)) + 1e-8
            )
            logsigma_overall = logvar.mean(dim=(2, 3))

            # Sufficient statistics for the pooled per-marker metrics: pooling the pixels of a marker over all
            # images needs additive sums, not per-image averages.
            n_pix = mi.shape[2] * mi.shape[3]
            sum_pred = mi.sum(dim=(2, 3))
            sum_gt = target_channels.sum(dim=(2, 3))
            sum_pred2 = (mi * mi).sum(dim=(2, 3))
            sum_gt2 = (target_channels * target_channels).sum(dim=(2, 3))
            sum_predgt = (mi * target_channels).sum(dim=(2, 3))
            sum_se = (mi - target_channels).pow(2).sum(dim=(2, 3))

            region_metrics = compute_dark_bright_metrics(
                mi, target_channels, dark_mask, bright_mask
            )

            num_observations = masked_indices.numel()
            for i in range(num_observations):
                cid = channel_ids[masked_indices[i]].item()
                result = {
                    "mse": mse_overall[i].item(),
                    "logsigma": logsigma_overall[i].item(),
                    "pearson": pearson_overall[i].item(),
                    "Channel_ID": cid,
                    "marker": inv_tokenizer.get(cid, "Unknown"),
                    "masked_count": 1,
                    "dataset_name": ds_name[0],
                    "image_path": img_path[0],
                    "dark_fraction": dark_mask.sum().item() / dark_mask.numel(),
                    "sum_pred": sum_pred[i].item(),
                    "sum_gt": sum_gt[i].item(),
                    "sum_pred2": sum_pred2[i].item(),
                    "sum_gt2": sum_gt2[i].item(),
                    "sum_predgt": sum_predgt[i].item(),
                    "sum_se": sum_se[i].item(),
                    "n_pix": n_pix,
                }
                for region, metrics in region_metrics.items():
                    result[f"mse_{region}"] = metrics["mse"]
                    result[f"pearson_{region}"] = metrics["pearson"]

                all_results.append(result)

                if save_maps:
                    map_store["pred_mean"].append(mi[i, 0].detach().cpu().numpy().astype(np.float32))
                    map_store["pred_logvar"].append(logvar[i, 0].detach().cpu().numpy().astype(np.float32))
                    map_store["target"].append(target_channels[i, 0].detach().cpu().numpy().astype(np.float32))
                    map_store["marker"].append(inv_tokenizer.get(cid, "Unknown"))
                    map_store["channel_id"].append(cid)
                    map_store["dataset_name"].append(ds_name[0])
                    map_store["image_path"].append(img_path[0])

    df = pd.DataFrame(all_results)

    # The constant columns keep the schema of the stored per-patch tables (leave-one-out with one held-out
    # channel, dense input, scored at the input resolution).
    checkpoint_name_clean = os.path.splitext(os.path.basename(args.checkpoint))[0]
    df["model"] = checkpoint_name_clean
    df["masked"] = "masked"
    df["ckpt_epoch"] = ckpt_epoch
    df["patch_mask_ratio"] = 0.0
    df["crop_size"] = crop_size
    df["eval_size"] = crop_size
    df["scored_at"] = "input"

    cols = ["mse", "logsigma", "pearson", "Channel_ID", "marker", "masked", "masked_count",
            "dataset_name", "image_path", "model", "ckpt_epoch", "patch_mask_ratio",
            "crop_size", "eval_size", "scored_at", "dark_fraction"]
    cols = [c for c in cols if c in df.columns]
    cols += [c for c in df.columns
             if (c.startswith("mse_") or c.startswith("pearson_")) and c not in cols]
    cols += [c for c in ["sum_pred", "sum_gt", "sum_pred2", "sum_gt2",
                         "sum_predgt", "sum_se", "n_pix"] if c in df.columns]
    df = df[cols]

    output_file = os.path.join(args.output_dir, f"{checkpoint_name_clean}_full.csv")
    print(f"Saving results to: {output_file}")
    df.to_csv(output_file, index=False)
    print(f"Results shape: {df.shape}")

    if not df.empty:
        print(f"Mean Pearson: {df['pearson'].mean():.4f} | Mean MSE: {df['mse'].mean():.6f}")

    if save_maps and map_store["pred_mean"]:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_maps_path)), exist_ok=True)
        arrs = {k: np.stack(map_store[k]) for k in ("pred_mean", "pred_logvar", "target")}
        meta = {k: np.array(map_store[k]) for k in ("marker", "channel_id", "dataset_name", "image_path")}
        np.savez_compressed(args.save_maps_path, **arrs, **meta)
        print(f"Saved prediction maps: {args.save_maps_path}  "
              f"(pred_mean {arrs['pred_mean'].shape}, {len(meta['marker'])} held-out predictions)")


if __name__ == "__main__":
    main()
