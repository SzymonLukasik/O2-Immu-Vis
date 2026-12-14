"""Trainable parameter counts of training checkpoints (tab:config, tab:exp-models).

The count is taken from the Adam state of the checkpoint (one exp_avg per trainable parameter), so escnn buffers
are not counted. The second number is the encoder share of the state_dict (floating-point tensors under
``encoder``, running statistics excluded); it is exact for the base models only, because escnn stores buffers
(expanded filters and bases) in the state_dict.

    python -m evaluation.cost.count_params CHECKPOINT [CHECKPOINT ...]
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+")
    for p in ap.parse_args().checkpoints:
        ck = torch.load(p, map_location="cpu", weights_only=True)
        opt = ck.get("optimizer_state_dict", {}).get("state", {})
        n = sum(s["exp_avg"].numel() for s in opt.values() if "exp_avg" in s)
        sd = ck["model_state_dict"]
        enc = sum(v.numel() for k, v in sd.items() if v.dtype.is_floating_point
                  and k.replace("module.", "").startswith("encoder") and "running" not in k)
        print(f"{p.split('/')[-1]:62s} trainable {n / 1e6:6.1f}M  encoder(state_dict) {enc / 1e6:6.1f}M")


if __name__ == "__main__":
    main()
