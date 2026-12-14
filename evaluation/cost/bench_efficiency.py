"""Inference cost of the thesis models (tab:efficiency), following the protocol of the ImmuVis paper.

Protocol of the paper: one forward pass on an IMC image of shape [40, 128, 128], 100 random inputs, one RTX 5000
Ada; parameters, GFLOPs, mean +- SD time in ms and peak activation memory. In addition, per model, the encoder-only
pass (what the downstream tasks pay) and the cost of 8-view D4 test-time augmentation (eight full passes). Models
are rebuilt from the architecture stored in their checkpoint (model_config).

    python -m evaluation.cost.bench_efficiency --models o2immuvis_256 o2immuvis_512 immuvis_768 immuvis_1536

tab:efficiency reports the fp32 run (PyTorch defaults, TF32 convolutions on Ada); --dtype bf16 runs under autocast.
Checkpoints are looked up in THESIS_CHECKPOINTS by the file names below, or given as --checkpoint NAME=PATH.
Output: <out-dir>/efficiency_<tag>.csv and .md.
"""
import argparse
import csv
import os
import statistics
import time

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOKENIZER = os.path.join(REPO, "third_party", "immuvis", "configs", "all_markers_tokenizer.yaml")
MODELS = {
    # name: (label, checkpoint file name)
    "o2immuvis_256": ("O2-ImmuVis-256", "checkpoint-equiv-v3-int64-zs-hn-f256-epoch_199.pth"),
    "o2immuvis_512": ("O2-ImmuVis-512", "checkpoint-equiv-v3-int64-zs-hn-epoch_199.pth"),
    "immuvis_768": ("ImmuVis-768", "checkpoint-vanilla-wide-zs-hn-epoch_199.pth"),
    "immuvis_1536": ("ImmuVis-1536", "checkpoint-vanilla-1536-pxshuf-zs-hn-epoch_199.pth"),
}


def num_markers(tokenizer_yaml):
    from ruamel.yaml import YAML
    return len(YAML(typ="safe").load(open(tokenizer_yaml)))


def checkpoint_path(name, overrides):
    if name in overrides:
        return overrides[name]
    root = os.environ.get("THESIS_CHECKPOINTS")
    if not root:
        raise SystemExit(f"{name}: give --checkpoint {name}=PATH or set THESIS_CHECKPOINTS")
    return os.path.join(root, MODELS[name][1])


def load(name, path, device):
    from o2immuvis import load_model
    label = MODELS[name][0]
    model, model_config = load_model(path, device="cpu", strict=True)
    model = model.to(device).eval()
    internal = getattr(model, "_internal_size", None)
    print(f"[{name}] {label}: {os.path.basename(path)}, model_type {model_config.get('model_type', 'vanilla')}, "
          f"internal size {internal}")
    return model, label


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def time_fn(fn, n, warmup, device):
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        sync(device)
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.mean(times), (statistics.stdev(times) if n > 1 else 0.0)


@torch.no_grad()
def gflops(fn, device):
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 1e9


@torch.no_grad()
def peak_activation_gb(fn, device):
    """Peak memory of one call above what is resident before it (weights and input), and the absolute peak."""
    if device.type != "cuda":
        return float("nan"), float("nan")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    fn()
    sync(device)
    peak = torch.cuda.max_memory_allocated(device)
    return (peak - base) / 1e9, peak / 1e9


def d4_views(x):
    """The eight rotations / flips of a [B, C, H, W] batch, identity first."""
    out = []
    for flip in (False, True):
        xf = torch.flip(x, dims=[-1]) if flip else x
        for k in range(4):
            out.append(torch.rot90(xf, k, dims=(-2, -1)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--checkpoint", nargs="*", default=[], metavar="NAME=PATH", help="checkpoint of a model")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--channels", type=int, default=40)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32",
                    help="fp32 keeps PyTorch's defaults (TF32 convolutions on Ada); bf16 = autocast")
    ap.add_argument("--tokenizer", default=TOKENIZER, help="marker tokenizer; the marker ids are drawn from it")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-dir", default=os.path.join(os.environ.get("THESIS_RESULTS", "results"), "efficiency"))
    args = ap.parse_args()
    overrides = dict(s.split("=", 1) for s in args.checkpoint)

    device = torch.device(args.device)
    tag = args.tag or f"{args.channels}x{args.size}_{args.dtype}"
    os.makedirs(args.out_dir, exist_ok=True)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device), "| torch", torch.__version__,
              "| TF32 conv:", torch.backends.cudnn.allow_tf32)
    autocast = torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(args.dtype == "bf16"))
    n_markers = num_markers(args.tokenizer)

    rows = []
    for name in args.models:
        model, label = load(name, checkpoint_path(name, overrides), device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        g = torch.Generator().manual_seed(0)
        # 40 distinct marker ids, the same for encoding and decoding, as in the LOO protocol
        ids = torch.randperm(n_markers, generator=g)[: args.channels].unsqueeze(0).repeat(args.batch, 1).to(device)
        x = torch.rand(args.batch, args.channels, args.size, args.size, generator=g).to(device)

        def full():
            with autocast:
                return model(x, ids, ids)["output"]

        def encoder():
            with autocast:
                return model.encode(x, ids)["output"]

        def tta():
            with autocast:
                return [model(v, ids, ids)["output"] for v in d4_views(x)]

        full()  # build the escnn caches and cudnn plans once before anything is measured
        res = {"name": name, "label": label, "params_M": n_params / 1e6}
        for key, fn in (("full", full), ("encoder", encoder)):
            res[f"{key}_gflops"] = gflops(fn, device)
            res[f"{key}_act_gb"], res[f"{key}_peak_gb"] = peak_activation_gb(fn, device)
            res[f"{key}_ms"], res[f"{key}_ms_sd"] = time_fn(fn, args.n, args.warmup, device)
        res["tta8_ms"], res["tta8_ms_sd"] = time_fn(tta, max(1, args.n // 8), max(1, args.warmup // 4), device)
        rows.append(res)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    base = os.path.join(args.out_dir, f"efficiency_{tag}")
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(base + ".md", "w") as f:
        f.write(f"Input [{args.batch}, {args.channels}, {args.size}, {args.size}], {args.n} runs after {args.warmup} warm-up, "
                f"{args.dtype}, device {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else "") + "\n\n")
        f.write("| Model | Param. [M] | GFLOPs | Time [ms] | Act. mem [GB] | Peak mem [GB] | Encoder GFLOPs | Encoder ms | 8-view TTA ms |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['label']} | {r['params_M']:.1f} | {r['full_gflops']:.1f} | {r['full_ms']:.1f} ± {r['full_ms_sd']:.1f} | "
                    f"{r['full_act_gb']:.2f} | {r['full_peak_gb']:.2f} | {r['encoder_gflops']:.1f} | "
                    f"{r['encoder_ms']:.1f} ± {r['encoder_ms_sd']:.1f} | {r['tta8_ms']:.1f} ± {r['tta8_ms_sd']:.1f} |\n")
    print("wrote", base + ".csv", "and .md")


if __name__ == "__main__":
    main()
