"""Cell embeddings of one cohort with one model, in one D4 view.

Reads the processed cohort directory (``crop_index.csv``, ``tissue_index.csv``, ``crops/<tissue>_<cell>.npy``
of shape ``(C, 32, 32)``, ``sce_annotations.csv``), built by the upstream data preparation
(``third_party/immuvis_downstream/celltyping``: ``gold_standard/data.py``, ``cords/data.py``,
``danenberg/data.py``). Only the tissues of the ``test`` split are embedded. For every tissue it writes
``<tissue>_embeddings.npy``, ``<tissue>_labels.npy`` and ``<tissue>_cell_ids.npy`` to::

    <base_path>/embeddings/<model>_patch[_pool_irrep_invariant]_fmt_downpad64[_T_<transform>]

Usage (from the repository root)::

    python -m evaluation.celltyping.inference --config evaluation/celltyping/configs/cords.yaml \\
        --model o2immuvis_256 --pooling irrep_invariant
    python -m evaluation.celltyping.inference --config evaluation/celltyping/configs/cords.yaml \\
        --model immuvis_768 --transform rot90
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from evaluation.celltyping import DEFAULT_REGISTRY, load_config, load_registry_entry
from evaluation.celltyping.hook import INPUT_FORMATS, POOLINGS, setup_model
from evaluation.celltyping.patch import generate_embeddings_patch
from evaluation.celltyping.views import TRANSFORMS, disable_tf32, set_determinism


class ProcessedCellDataset:
    """Crops of the processed cohort directory, restricted to the tissues of one split."""

    def __init__(self, processed_dir: str, split: str | None = "test"):
        self.processed_dir = processed_dir
        self.crops_dir = os.path.join(processed_dir, "crops")
        self.crop_index = pd.read_csv(os.path.join(processed_dir, "crop_index.csv"))
        self.tissue_index = pd.read_csv(os.path.join(processed_dir, "tissue_index.csv"))
        if split is not None and "split" in self.tissue_index.columns:
            keep = self.tissue_index[self.tissue_index["split"] == split]["tissue_id"].unique()
            self.tissue_index = self.tissue_index[self.tissue_index["tissue_id"].isin(keep)].reset_index(drop=True)
            self.crop_index = self.crop_index[self.crop_index["tissue_id"].isin(keep)].reset_index(drop=True)

    def limit_tissues(self, n: int):
        """Keep the first ``n`` tissues in the order of the tissue index."""
        keep = self.tissue_index["tissue_id"].unique()[:n]
        self.tissue_index = self.tissue_index[self.tissue_index["tissue_id"].isin(keep)].reset_index(drop=True)
        self.crop_index = self.crop_index[self.crop_index["tissue_id"].isin(keep)].reset_index(drop=True)
        return list(keep)

    def get_crop(self, tissue_id, crop_id, preprocess=False):
        # preprocessing is done by the hook's prepare_fn
        return torch.from_numpy(np.load(os.path.join(self.crops_dir, f"{tissue_id}_{crop_id}.npy"))).float()


def embedding_dir_name(model: str, pooling: str, input_format: str, transform: str = "identity") -> str:
    pool = "" if pooling == "spatial_mean" else f"_pool_{pooling}"
    view = "" if transform == "identity" else f"_T_{transform}"
    return f"{model}_patch{pool}_fmt_{input_format}{view}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="cohort config (evaluation/celltyping/configs/<cohort>.yaml)")
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY), help="model registry")
    ap.add_argument("--model", required=True, help="model key in the registry")
    ap.add_argument("--pooling", choices=POOLINGS, default="spatial_mean",
                    help="spatial_mean for the base models, irrep_invariant for O2-ImmuVis")
    ap.add_argument("--input-format", dest="input_format", choices=INPUT_FORMATS, default="downpad64",
                    help="downpad64: the crop at the training scale (see evaluation.celltyping.hook)")
    ap.add_argument("--transform", choices=list(TRANSFORMS), default="identity",
                    help="D4 view applied to every preprocessed crop before encoding")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit-tiles", dest="limit_tiles", type=int, default=None,
                    help="embed only the first N tissues (the invariance check of the embeddings uses 2)")
    ap.add_argument("--no-tf32", dest="no_tf32", action="store_true",
                    help="run convolutions in full single precision instead of the default TF32")
    args = ap.parse_args()

    set_determinism()
    if args.no_tf32:
        disable_tf32()
    conf = load_config(args.config)
    entry = load_registry_entry(args.registry, args.model)
    processed_dir = conf["processed_dir"]
    out_dir = os.path.join(conf["base_path"], "embeddings",
                           embedding_dir_name(args.model, args.pooling, args.input_format, args.transform))
    os.makedirs(out_dir, exist_ok=True)

    dataset = ProcessedCellDataset(processed_dir, split="test")
    if args.limit_tiles is not None:
        print(f"[inference] first {args.limit_tiles} tissues: {dataset.limit_tissues(args.limit_tiles)}")
    print(f"[inference] {len(dataset.tissue_index)} tissues / {len(dataset.crop_index)} crops")

    model, prepare_fn, get_channels, compute_fn, device = setup_model(
        dataset_name=conf["dataset_name"], pooling=args.pooling, input_format=args.input_format, **entry)

    generate_embeddings_patch(
        dataset=dataset,
        model=model,
        prepare_fn=prepare_fn,
        get_channels=get_channels,
        compute_fn=compute_fn,
        annotations_path=os.path.join(processed_dir, "sce_annotations.csv"),
        out_dir=out_dir,
        device=device,
        batch_size=args.batch_size,
        transform_fn=TRANSFORMS[args.transform],
    )
    print(f"[inference] embeddings written to {out_dir}")


if __name__ == "__main__":
    main()
