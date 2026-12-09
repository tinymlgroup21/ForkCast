"""Load and validate the YAML configs, resolve defaults, hash the config.

Spec sections 11 and 12. Relative paths in a config are resolved against the
repo root, which is the parent of the directory that holds the config file.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .util import compact_json, sha256_text

# Defaults for every key a module reads. configs/default.yaml overrides them.
DEFAULTS: dict[str, Any] = {
    "repo_root": ".",
    "results_root": "results",
    "seed": 0,
    "data": {
        "root": "data/forkcast_db",
        "sealed_root": "data/forkcast_db_sealed",
    },
    "labels": {"version": "v2"},
    "registry": {
        "allow_hash_mismatch": False,
        "allow_count_drift": False,
        "expected_counts": "configs/expected_counts.yaml",
    },
    "sealed": {"unseal": False},
    "include_cpt": False,
    "history": {
        "published_totals": False,
        "schedules": {},
        "published_total_tokens": {},
        "eta0": [],
    },
    "intervals": {"conformal": False},
    "splits": {"config": "configs/splits.yaml"},
}

PATH_KEYS = [
    ("results_root",),
    ("data", "root"),
    ("data", "sealed_root"),
    ("registry", "expected_counts"),
    ("splits", "config"),
]


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _get(config: dict, keys: tuple[str, ...]) -> Any:
    node: Any = config
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _set(config: dict, keys: tuple[str, ...], value: Any) -> None:
    node = config
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def resolve_paths(config: dict) -> dict:
    """Make every path key absolute, relative to `repo_root`."""
    config = copy.deepcopy(config)
    repo_root = Path(config.get("repo_root", ".")).resolve()
    config["repo_root"] = str(repo_root)
    for keys in PATH_KEYS:
        value = _get(config, keys)
        if value is None:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = repo_root / path
        _set(config, keys, str(path))
    return config


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Read a YAML config, merge it over the defaults and resolve paths."""
    path = Path(path).resolve()
    with open(path) as f:
        loaded = yaml.safe_load(f) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"config {path} is not a mapping")
    config = _deep_merge(DEFAULTS, loaded)
    if overrides:
        config = _deep_merge(config, overrides)
    if "repo_root" not in loaded:
        config["repo_root"] = str(path.parent.parent)
    config = resolve_paths(config)
    config["config_path"] = str(path)
    validate_config(config)
    return config


def make_config(overrides: dict) -> dict:
    """Build a config from a dict instead of a file. Used by the tests."""
    config = _deep_merge(DEFAULTS, overrides)
    config = resolve_paths(config)
    config["config_path"] = ""
    validate_config(config)
    return config


def validate_config(config: dict, cli: bool = False) -> None:
    """Check the few invariants every module relies on.

    `cli` is true when the config was given to the command line. The command
    line refuses a data root under a `tests` folder (spec section 10.2).
    """
    version = config["labels"]["version"]
    if version == "v1":
        raise ValueError("label version v1 is never read (spec rule 1)")
    if not isinstance(config["seed"], int):
        raise ValueError("seed must be an integer")
    root = Path(config["data"]["root"])
    if cli and "tests" in root.parts:
        raise ValueError(
            f"the command line refuses a data root under tests/: {root}"
        )


def config_hash(config: dict) -> str:
    """SHA256 of the resolved config without the run-specific path keys."""
    stripped = {k: v for k, v in config.items() if k not in ("config_path", "repo_root")}
    return sha256_text(compact_json(stripped))


def data_root(config: dict) -> Path:
    return Path(config["data"]["root"])


def nodes_root(config: dict) -> Path:
    return data_root(config) / config["labels"]["version"] / "nodes"


def results_root(config: dict) -> Path:
    return Path(config["results_root"])
