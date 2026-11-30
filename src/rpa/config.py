"""Load the project config: one YAML file plus environment-variable overrides.

Overrides use the form ``RPA__SECTION__KEY=value`` (double underscore separates
nesting levels, keys are case-insensitive). Values are parsed as YAML scalars, so
``RPA__RERANK__TOP_K=10`` gives the int 10 and ``RPA__RERANK__ENABLED=false`` a bool.
"""

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

ENV_PREFIX = "RPA__"
CONFIG_ENV_VAR = "RPA_CONFIG"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(path: str | Path | None = None, env: dict[str, str] | None = None) -> dict:
    """Load the YAML config and apply environment overrides.

    Input: ``path`` to a YAML file (default: ``$RPA_CONFIG`` or configs/config.yaml);
    ``env`` mapping to read overrides from (default: ``os.environ``).
    Output: the config as a plain nested dict.
    Side effects: none.
    """
    env = dict(os.environ) if env is None else env
    config_path = Path(path or env.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH)
    with config_path.open() as f:
        cfg = yaml.safe_load(f) or {}
    return apply_env_overrides(cfg, env)


def apply_env_overrides(cfg: dict, env: dict[str, str]) -> dict:
    """Return a copy of ``cfg`` with every ``RPA__A__B=value`` env var set at ``cfg[a][b]``.

    Unknown keys are added (with a warning) so new settings can be tried without
    editing the YAML.
    """
    out = json.loads(json.dumps(cfg))  # deep copy of plain data
    for name, raw in env.items():
        if not name.startswith(ENV_PREFIX):
            continue
        keys = [k.lower() for k in name[len(ENV_PREFIX) :].split("__") if k]
        if keys:
            set_nested(out, keys, yaml.safe_load(raw))
    return out


def set_nested(cfg: dict, keys: list[str], value: Any) -> None:
    """Set ``cfg[k1][k2]...[kn] = value`` in place, creating dicts as needed."""
    node = cfg
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            node[key] = {}
        node = node[key]
    if keys[-1] not in node:
        logger.warning("Config override adds a new key: %s", ".".join(keys))
    node[keys[-1]] = value


def config_hash(cfg: dict) -> str:
    """Return a short, stable hash of the config (for manifests and run ids)."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def resolve_path(cfg: dict, relative: str | Path) -> Path:
    """Resolve a config path against the project root (absolute paths pass through)."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p


def apply_cache_env(cfg: dict) -> Path:
    """Point the Hugging Face cache (``HF_HOME``) at ``paths.hf_cache`` inside the project.

    Side effect: sets ``os.environ["HF_HOME"]`` unless the user already set it. Call once at
    program start (the CLI does), before any model is loaded. Returns the cache path in use.
    """
    path = resolve_path(cfg, cfg["paths"]["hf_cache"])
    os.environ.setdefault("HF_HOME", str(path))
    return Path(os.environ["HF_HOME"])
