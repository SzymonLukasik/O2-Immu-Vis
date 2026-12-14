"""Loading of the generation and evaluation configs, with environment variables expanded.

Configs refer to the data, checkpoint and result roots as ``${THESIS_DATA}``, ``${THESIS_CHECKPOINTS}``
and ``${THESIS_RESULTS}``. A relative path in a generation config is taken relative to the repository
root.
"""
import os
import re

from core.config import EvalConfig, load_generation_config

from evaluation.clinical import REPO_ROOT

_UNSET = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

# Generation-config keys whose values are file system paths.
PATH_KEYS = ("output_dir", "panel_config", "tokenizer_config", "checkpoint_path", "data_root",
             "model_repo", "model_conf")


def expand(text: str) -> str:
    """Expand ``$VAR`` / ``${VAR}``; raise if a ``${VAR}`` is left because the variable is not set."""
    out = os.path.expandvars(text)
    missing = sorted(set(_UNSET.findall(out)))
    if missing:
        raise KeyError(f"environment variable(s) not set: {', '.join(missing)}")
    return out


def _expand_values(value):
    if isinstance(value, str):
        return expand(value)
    if isinstance(value, dict):
        return {k: _expand_values(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_values(v) for v in value]
    return value


def load_generation_entries(path: str) -> list[dict]:
    """Entries of a generation config, each merged with the shared top-level fields."""
    entries = []
    for entry in load_generation_config(path)["entries"]:
        entry = _expand_values(entry)
        for key in PATH_KEYS:
            if entry.get(key) and not os.path.isabs(entry[key]):
                entry[key] = str(REPO_ROOT / entry[key])
        entries.append(entry)
    return entries


def load_evaluation_config(path: str):
    """As ``core.config.load_evaluation_config``, with environment variables expanded first."""
    from omegaconf import OmegaConf

    with open(path) as f:
        text = expand(f.read())
    merged = OmegaConf.merge(OmegaConf.structured(EvalConfig), OmegaConf.create(text))
    OmegaConf.resolve(merged)
    return merged
