"""Cell typing with frozen cell embeddings: embedding inference, D4 test-time augmentation and the linear probe.

Importing this package puts the upstream cell-typing code (``third_party/immuvis_downstream/celltyping``) on
``sys.path``, so that its top-level package ``core`` (label mapping, data preparation, the VirTues hooks)
resolves. The upstream clinical tree has a package of the same name ``core``; the two are never imported in the
same process.

Configs refer to the data and result roots as ``${THESIS_DATA}``, ``${THESIS_CHECKPOINTS}`` and
``${THESIS_RESULTS}``; :func:`load_config` expands them. A relative path in the model registry is taken
relative to the repository root.
"""
import os
import re
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_CELLTYPING = REPO_ROOT / "third_party" / "immuvis_downstream" / "celltyping"
DEFAULT_REGISTRY = Path(__file__).resolve().parent / "registry.yaml"

if str(UPSTREAM_CELLTYPING) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_CELLTYPING))

_UNSET = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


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


def load_config(path) -> dict:
    """A cohort config (``base_path``, ``dataset_name``, ``processed_dir``) with variables expanded."""
    with open(path) as f:
        return _expand_values(yaml.safe_load(f))


def load_registry_entry(registry_path, key: str) -> dict:
    """One model entry of the registry, variables expanded, relative paths resolved against the repository."""
    with open(registry_path) as f:
        models = yaml.safe_load(f)["models"]
    if key not in models:
        raise KeyError(f"model {key!r} not in {registry_path}; known: {sorted(models)}")
    entry = _expand_values(dict(models[key]))
    for k in ("checkpoint_path", "panel_conf_path", "tokenizer_path"):
        if not os.path.isabs(entry[k]):
            entry[k] = str(REPO_ROOT / entry[k])
    return entry


def label_mapping_path(conf: dict) -> str:
    """``celltypes_map.json`` of the cohort: in ``base_path`` if present there, else in ``processed_dir``."""
    path = os.path.join(conf["base_path"], "celltypes_map.json")
    return path if os.path.exists(path) else os.path.join(conf["processed_dir"], "celltypes_map.json")
