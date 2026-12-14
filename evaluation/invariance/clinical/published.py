"""The published ImmuVis Conv checkpoint, built from the code of the paper's model repository.

The published checkpoint comes with a training config in the format of the paper-era code base and
is not loadable by ``o2immuvis.load_model``. The model class is imported from a checkout of that code
(``model_repo``), the architecture is read from its config (``model_conf``), and the state dict is
loaded strictly. Afterwards the checkout is taken off ``sys.path`` again, so that the data pipeline
of this repository is used for its input.
"""
import sys

import torch

from core.utils import load_yaml


def _purge_multiplex_model():
    for name in list(sys.modules):
        if name.startswith("multiplex_model"):
            del sys.modules[name]


def build_model_config(yaml_cfg, tokenizer, config_name=""):
    """Constructor arguments of ``MultiplexAutoencoder`` from a paper-era training config."""
    def hk(c):
        for key in ("hyperkernel", "hyperkernel_config"):
            if key in c:
                return c[key]
        raise KeyError(list(c))
    enc, dec = yaml_cfg["encoder"], yaml_cfg["decoder"]
    e = {k: enc[k] for k in ("ma_layers_blocks", "ma_embedding_dims", "pm_layers_blocks", "pm_embedding_dims")}
    e["hyperkernel_config"] = hk(enc)
    for key in ("use_mask_token", "mask_token_init", "use_hyperkernel_act", "encoder_type"):
        if key in enc:
            e[key] = enc[key]
    # The configs of the "beta" checkpoints predate the key; those models use the latent norm.
    if "use_latent_norm" in enc:
        e["use_latent_norm"] = enc["use_latent_norm"]
    elif "beta" in config_name.lower():
        e["use_latent_norm"] = True
    d = {"decoded_embed_dim": dec["decoded_embed_dim"], "num_blocks": dec["num_blocks"],
         "hyperkernel_config": hk(dec)}
    if "block_type" in dec:
        d["block_type"] = dec["block_type"]
    return {"num_channels": len(tokenizer), "encoder_config": e, "decoder_config": d}


def load_published_model(cfg, tokenizer, device):
    """Strictly loaded published model; ``cfg`` holds ``model_repo``, ``model_conf``, ``checkpoint_path``."""
    _purge_multiplex_model()
    sys.path.insert(0, cfg["model_repo"])
    try:
        from multiplex_model.modules import MultiplexAutoencoder as PublishedAutoencoder
        model_config = build_model_config(load_yaml(cfg["model_conf"]), tokenizer, cfg["model_conf"])
        model = PublishedAutoencoder(**model_config)
    finally:
        sys.path.remove(cfg["model_repo"])
        _purge_multiplex_model()
    ckpt = torch.load(cfg["checkpoint_path"], map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)
    print(f"Published model loaded strictly from {cfg['checkpoint_path']}", flush=True)
    return model.to(device).eval()
