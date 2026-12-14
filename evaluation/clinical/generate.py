#!/usr/bin/env python3
"""Stage 1 of the clinical evaluation: patch embeddings of the clinical images.

A generation config has shared top-level fields and a list ``generation`` of entries; each entry is
merged with the shared fields and passed to the generator of its ``family``:

  patch_embeddings     one embedding per 128 x 128 patch (``embed.generate``; ``tta: true`` for the
                       8-view D4 mean)
  rotation_views       pooled patch embeddings in the D4 views, fixed frame
                       (``evaluation.invariance.clinical.views.generate``)

    python -m evaluation.clinical.generate --config evaluation/clinical/configs/generate/o2immuvis_256.yaml
"""
import argparse

from evaluation.clinical.config import load_generation_entries


def _generator(family):
    if family == "patch_embeddings":
        from evaluation.clinical.embed import generate
    elif family == "rotation_views":
        from evaluation.invariance.clinical.views import generate
    else:
        raise KeyError(f"unknown family {family!r}; known: patch_embeddings, rotation_views")
    return generate


def main() -> None:
    p = argparse.ArgumentParser(description="Generate clinical patch embeddings.")
    p.add_argument("--config", required=True, help="YAML generation config")
    p.add_argument("--max-images", type=int, default=None,
                   help="stop after this many images per split (checks on a sample)")
    p.add_argument("--output-dir", default=None, help="override output_dir of every entry")
    args = p.parse_args()

    for entry in load_generation_entries(args.config):
        if args.max_images is not None:
            entry["max_images"] = args.max_images
        if args.output_dir is not None:
            entry["output_dir"] = args.output_dir
        print(f"\nGenerating embeddings for: {entry['name']} (family: {entry['family']})")
        _generator(entry["family"])(entry)
        print(f"Finished: {entry['name']}\n")


if __name__ == "__main__":
    main()
