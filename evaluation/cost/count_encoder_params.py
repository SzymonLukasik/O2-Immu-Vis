"""Trainable parameters per top-level module (encoder, decoder, ...) of a model, built from the model_config of a
checkpoint (encoder parameters of tab:config and tab:exp-models). No weights are loaded.

    python -m evaluation.cost.count_encoder_params CHECKPOINT [CHECKPOINT ...]
    python -m evaluation.cost.count_encoder_params --model-config model_config.json [...]
"""
import argparse
import json


def counts(model_config):
    from o2immuvis import build_model
    m = build_model(dict(model_config))
    tot = sum(x.numel() for x in m.parameters() if x.requires_grad)
    parts = {n: sum(x.numel() for x in c.parameters() if x.requires_grad) for n, c in m.named_children()}
    return tot, parts


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="*")
    ap.add_argument("--model-config", nargs="*", default=[], help="model_config stored as JSON instead of a checkpoint")
    args = ap.parse_args()
    sources = [(p, lambda p=p: torch.load(p, map_location="cpu", weights_only=True)["model_config"]) for p in args.checkpoints]
    sources += [(p, lambda p=p: json.load(open(p))) for p in args.model_config]
    for p, get in sources:
        tot, parts = counts(get())
        print(p.split("/")[-1], f"total {tot / 1e6:.1f}M", {k: f"{v / 1e6:.1f}M" for k, v in parts.items()})


if __name__ == "__main__":
    main()
