"""The only module that may touch the sealed copy of the data.

Spec section 2.5. The sealed folder is opened only when the environment variable
FORKCAST_UNSEAL is "1" and the config has `sealed.unseal: true`. Both are
required. Every unseal appends one line to results/logs/unseal.log.

The sealed layout is the visible layout plus `manifest.csv`. Its columns are
unknown until unsealed. The only check is that every row names a parent and a
node id.
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

from .config import config_hash, results_root
from .loader import FolderRecord
from .util import git_commit, utc_now

UNSEAL_ENV = "FORKCAST_UNSEAL"
MANIFEST_FILE = "manifest.csv"
PARENT_COLUMNS = ("parent",)
NODE_COLUMNS = ("node", "node_id", "unit")


class SealedAccessError(RuntimeError):
    pass


def unseal_allowed(config: dict) -> bool:
    env_ok = os.environ.get(UNSEAL_ENV, "") == "1"
    config_ok = config.get("sealed", {}).get("unseal") is True
    return env_ok and config_ok


def _log_unseal(config: dict, splits: list[str]) -> Path:
    log_path = results_root(config) / "logs" / "unseal.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(
        {
            "utc": utc_now(),
            "git_commit": git_commit(config.get("repo_root")),
            "config_hash": config_hash(config),
            "user": os.environ.get("USER", "unknown"),
            "splits": sorted(splits),
        },
        sort_keys=True,
    )
    with open(log_path, "a") as f:
        f.write(line + "\n")
    return log_path


@dataclass
class SealedStore:
    """Read access to the sealed copy after a logged unseal."""

    root: Path
    label_version: str
    splits: list[str]

    def manifest(self) -> list[dict]:
        path = self.root / MANIFEST_FILE
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        for i, row in enumerate(rows):
            if not any(row.get(c) for c in PARENT_COLUMNS):
                raise SealedAccessError(f"manifest row {i} names no parent")
            if not any(row.get(c) for c in NODE_COLUMNS):
                raise SealedAccessError(f"manifest row {i} names no node id")
        return rows

    def folder(self, parent: str, node_id: str) -> FolderRecord | None:
        folder = self.root / self.label_version / "nodes" / parent / node_id
        labels_path = folder / "labels.json"
        if not labels_path.is_file():
            return None
        with open(labels_path) as f:
            labels = json.load(f)
        node_path = folder / "node.json"
        node = None
        if node_path.is_file():
            with open(node_path) as f:
                node = json.load(f)
        return FolderRecord(parent=parent, name=node_id, path=folder, labels=labels, node=node)


def open_sealed(config: dict, splits: list[str]) -> SealedStore:
    """Open the sealed copy for the given splits. Refuses without both switches."""
    if not unseal_allowed(config):
        raise SealedAccessError(
            f"sealed data is closed: set {UNSEAL_ENV}=1 and sealed.unseal: true"
        )
    root = Path(config["data"]["sealed_root"])
    if not root.is_dir():
        raise SealedAccessError(f"sealed root {root} does not exist")
    _log_unseal(config, splits)
    return SealedStore(root=root, label_version=config["labels"]["version"], splits=list(splits))
