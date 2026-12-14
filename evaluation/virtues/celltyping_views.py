"""VirTues cell embeddings (patch scheme) of one cohort in the D4 views.

The dataset is the ``MultiplexDataset`` of the VirTues code, built from the processed cohort directory as the
upstream runner ``core/embeddings/inference.py`` builds it; channels without an ESM-2 marker embedding (DNA1 and
DNA2) are not fed to the model. The model hook is the registry's setup function (upstream
``core.models.virtuesours_arcsinh``: ImmuVis preprocessing, fp16 autocast, mean of the patch summary tokens). The
views are those of :data:`evaluation.celltyping.views.TRANSFORMS`, applied to each preprocessed crop by
:func:`evaluation.celltyping.patch.generate_embeddings_patch`, as for the ImmuVis models. Output:
``<base_path>/embeddings/<model>_patch[_T_<transform>]``; complete view directories are skipped.

The 8-view mean is then written by ``evaluation.celltyping.tta --source virtuesours_arcsinh_patch`` and both are
probed with ``evaluation.celltyping.probe``.

Usage (from the repository root, in an environment with the VirTues dependencies)::

    VIRTUES_REPO=/path/to/virtues python -m evaluation.virtues.celltyping_views \\
        --config evaluation/virtues/configs/cords.yaml
"""
import argparse
import importlib
import inspect
import os
import sys
import time

from evaluation.celltyping import REPO_ROOT, load_config
from evaluation.celltyping.patch import generate_embeddings_patch
from evaluation.celltyping.views import D4, TRANSFORMS, set_determinism

DEFAULT_REGISTRY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "registry.yaml")


def _abs(path):
    return path if os.path.isabs(path) else str(REPO_ROOT / path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="cohort config (evaluation/virtues/configs/<cohort>.yaml)")
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    ap.add_argument("--model", default="virtuesours_arcsinh")
    ap.add_argument("--transforms", nargs="+", default=D4, choices=D4)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    set_determinism()
    conf = load_config(args.config)
    kw = load_config(args.registry)["models"][args.model]
    for k in ("repo_path", "panel_conf_path", "ckpt_path"):
        kw[k] = _abs(kw[k])

    repo = os.path.abspath(kw["repo_path"])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from omegaconf import OmegaConf
    from datasets.multiplex_dataset import MultiplexDataset
    from utils.utils import load_marker_embeddings

    virtues_conf = OmegaConf.load(_abs(conf["virtues_config_path"]))
    processed_dir = conf["processed_dir"]
    marker_emb = os.path.join(conf["virtues_embeddings_dir"], "esm2_t30_150M_UR50D")
    dataset = MultiplexDataset(
        tissue_dir=os.path.join(processed_dir, "images"),
        crop_dir=os.path.join(processed_dir, "crops"),
        mask_dir=os.path.join(processed_dir, "masks"),
        tissue_index=os.path.join(processed_dir, "tissue_index.csv"),
        crop_index=os.path.join(processed_dir, "crop_index.csv"),
        channels_file=os.path.join(processed_dir, "channels.csv"),
        quantiles_file=os.path.join(processed_dir, "quantiles.csv"),
        means_file=os.path.join(processed_dir, "means.csv"),
        stds_file=os.path.join(processed_dir, "stds.csv"),
        marker_embedding_dir=marker_emb,
        split="test",
        crop_size=virtues_conf.data.crop_size,
        patch_size=virtues_conf.model.patch_size,
        masking_ratio=virtues_conf.data.masking_ratio,
        channel_fraction=virtues_conf.data.channel_fraction,
    )
    n_tiles = dataset.tissue_index["tissue_id"].nunique()
    print(f"[virtues] {conf['dataset_name']}: {n_tiles} tissues, {len(dataset.crop_index)} crops, "
          f"channels fed {int(dataset.channel_mask.sum())}/{len(dataset.channel_mask)}", flush=True)

    module_name, func_name = kw.pop("setup_func").rsplit(".", 1)
    setup = getattr(importlib.import_module(module_name), func_name)
    kw["scheme"] = "patch"
    kw["batch_size"] = args.batch_size
    sig = inspect.signature(setup)
    if "dataset_name" in sig.parameters:
        kw["dataset_name"] = conf["dataset_name"]
    if "marker_embeddings" in sig.parameters:
        kw["marker_embeddings"] = load_marker_embeddings(marker_emb)
    if "virtues_conf" in sig.parameters:
        kw["virtues_conf"] = virtues_conf
    model, prepare_fn, get_channels, compute_fn, device = setup(**kw)

    for t in args.transforms:
        out_dir = os.path.join(conf["base_path"], "embeddings",
                               f"{args.model}_patch" + ("" if t == "identity" else f"_T_{t}"))
        have = (len([f for f in os.listdir(out_dir) if f.endswith("_embeddings.npy")])
                if os.path.isdir(out_dir) else 0)
        if have >= n_tiles:
            print(f"[virtues] skip {t}: {have}/{n_tiles} tissues in {out_dir}", flush=True)
            continue
        os.makedirs(out_dir, exist_ok=True)
        t0 = time.time()
        generate_embeddings_patch(
            dataset=dataset, model=model, prepare_fn=prepare_fn, get_channels=get_channels,
            compute_fn=compute_fn, annotations_path=os.path.join(processed_dir, "sce_annotations.csv"),
            out_dir=out_dir, device=device, batch_size=args.batch_size, transform_fn=TRANSFORMS[t],
        )
        print(f"[virtues] {conf['dataset_name']} {t}: {(time.time() - t0) / 60:.1f} min -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
