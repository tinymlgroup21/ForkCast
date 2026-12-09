"""Read the label folders of one label version: labels.json, node.json,
nll_rows_*.npy and probe_per_block.json.

Spec section 2.2 (schemas) and 2.3 (loader rules). Every file is opened read
only. Replicate folders (names ending in `r`) are returned by `replicate` only,
which the noise module calls. Sealed nodes (`visible` false) are never returned
by `node`. The sealed copy of the data is handled by `forkcast_eval.sealed` and
this module never builds a path into it.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import nodes_root
from .registry import Registry

log = logging.getLogger(__name__)

# Short name -> file key (spec section 1.4, "Text set").
TEXT_SETS: dict[str, str] = {
    "c4": "heldout_c4",
    "fwe": "heldout_fwe",
    "wiki26": "heldout_wiki26",
    "wikitext": "wikitext_val",
}
TEXT_SET_NAMES: tuple[str, ...] = tuple(TEXT_SETS)

TASKS: tuple[str, ...] = (
    "arc_easy", "arc_challenge", "piqa", "hellaswag", "winogrande", "lambada_openai",
)

GLOBAL_STATE_FIELDS: tuple[str, ...] = (
    "probe_nll", "probe_nll_q0.1", "probe_nll_q0.5", "probe_nll_q0.9", "probe_nll_q0.99",
    "logit_entropy", "logit_margin", "attn_entropy",
)
BLOCK_SLOTS: tuple[str, ...] = ("attn_in", "attn_out", "mlp_in", "mlp_out")
BLOCK_STATS: tuple[str, ...] = (
    "w_rms", "w_max_over_rms", "w_kurtosis", "w_outlier_frac", "w_top_sv_ratio",
    "sparsity", "act_rms", "act_outlier_ch_frac", "grad_ratio",
)
BLOCK_KEYS: tuple[str, ...] = tuple(f"{s}.{st}" for s in BLOCK_SLOTS for st in BLOCK_STATS)
BLOCK_STATE_FIELDS: tuple[str, ...] = tuple(
    f"{key}.{agg}" for key in BLOCK_KEYS for agg in ("mean", "sd")
)
STATE_FIELDS: tuple[str, ...] = GLOBAL_STATE_FIELDS + BLOCK_STATE_FIELDS
assert len(STATE_FIELDS) == 80

RUNTIME_FIELDS: tuple[str, ...] = ("throughput_tok_s", "latency_ms_tok", "peak_mem_gb")

MODEL_FIELDS: tuple[str, ...] = (
    "family", "params", "layers", "width", "heads", "kv_heads", "mlp_type", "vocab",
    "linear_attn_layers",
)

# Fixed dictionary of spec section 3.1. The fixture adds 10m and 20m.
SIZE_LABELS: dict[float, str] = {
    7.0e7: "70m",
    1.62e8: "160m",
    4.05e8: "410m",
    1.35e8: "135m",
    3.62e8: "360m",
    6.0e8: "600m",
    1.0e7: "10m",
    2.0e7: "20m",
}

LABELS_FILE = "labels.json"
NODE_FILE = "node.json"
PROBE_FILE = "probe_per_block.json"


class LoaderError(RuntimeError):
    pass


def size_label(params_nominal: float) -> str:
    """The fixed dictionary of section 3.1, then a derived label for the parents
    of later label versions: `560m` below one billion, `1b1` for 1.1 billion."""
    p = float(params_nominal)
    for value, label in SIZE_LABELS.items():
        if math.isclose(p, value, rel_tol=1e-9):
            return label
    if not math.isfinite(p) or p <= 0:
        raise LoaderError(f"params_nominal {params_nominal!r} is not a positive number")
    if p < 1e9:
        return f"{int(round(p / 1e6))}m"
    whole, tenth = divmod(int(round(p / 1e8)), 10)
    return f"{whole}b{tenth}"


def is_replicate_name(name: str) -> bool:
    return name != "root" and name.endswith("r")


def _read_json(path: Path) -> Any:
    with open(path, "r") as f:
        return json.load(f)


@dataclass
class FolderRecord:
    """The files of one folder. Values are read as found, never imputed."""

    parent: str
    name: str
    path: Path
    labels: dict
    node: dict | None
    _rows: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    _probe: list[dict] | None = field(default=None, repr=False)

    @property
    def is_root(self) -> bool:
        return self.name == "root"

    @property
    def has_state(self) -> bool:
        return isinstance(self.labels.get("state"), dict)

    @property
    def has_downstream(self) -> bool:
        return isinstance(self.labels.get("downstream"), dict)

    @property
    def has_runtime(self) -> bool:
        return isinstance(self.labels.get("runtime"), dict)

    @property
    def model(self) -> dict:
        return self.labels["model"]

    def nll_mean(self, text_set: str) -> float:
        entry = self.labels.get("nll", {}).get(TEXT_SETS[text_set])
        if not entry or entry.get("mean") is None:
            return float("nan")
        return float(entry["mean"])

    def nll_tokens(self, text_set: str) -> int | None:
        entry = self.labels.get("nll", {}).get(TEXT_SETS[text_set])
        return None if not entry else entry.get("tokens")

    def state(self, field_name: str) -> float:
        if not self.has_state:
            return float("nan")
        value = self.labels["state"].get(field_name)
        return float("nan") if value is None else float(value)

    def state_vector(self) -> list[float]:
        return [self.state(f) for f in STATE_FIELDS]

    def acc(self, task: str) -> float:
        if not self.has_downstream:
            return float("nan")
        entry = self.labels["downstream"].get(task)
        if not entry or entry.get("acc") is None:
            return float("nan")
        return float(entry["acc"])

    def runtime(self, field_name: str) -> float:
        if not self.has_runtime:
            return float("nan")
        value = self.labels["runtime"].get(field_name)
        return float("nan") if value is None else float(value)

    def gpu_seconds(self) -> dict[str, float]:
        source = self.node if self.node is not None else self.labels
        return dict(source.get("gpu_seconds", {}))

    def nll_rows(self, text_set: str) -> np.ndarray:
        if text_set not in self._rows:
            path = self.path / f"nll_rows_{TEXT_SETS[text_set]}.npy"
            with open(path, "rb") as f:
                self._rows[text_set] = np.load(f).astype(np.float64)
        return self._rows[text_set]

    def probe_per_block(self) -> list[dict] | None:
        if self._probe is None:
            path = self.path / PROBE_FILE
            if not path.is_file():
                return None
            self._probe = _read_json(path)
        return self._probe

    def state_field_order_ok(self) -> bool:
        return self.has_state and tuple(self.labels["state"].keys()) == STATE_FIELDS


class Loader:
    """Access to the folders of one label version for one dataset root."""

    def __init__(self, config: dict, registry: Registry):
        self.config = config
        self.registry = registry
        self.nodes_root: Path = nodes_root(config)
        if not self.nodes_root.is_dir():
            raise LoaderError(f"label folder {self.nodes_root} does not exist")
        self._folder_names: dict[str, frozenset[str]] = {}
        self._records: dict[tuple[str, str], FolderRecord] = {}
        self.parents_with_folder: list[str] = sorted(
            name
            for name in os.listdir(self.nodes_root)
            if name in registry.parents and (self.nodes_root / name).is_dir()
        )
        self.unknown_parent_folders: list[str] = sorted(
            name
            for name in os.listdir(self.nodes_root)
            if name not in registry.parents and (self.nodes_root / name).is_dir()
        )

    # Folder listing ------------------------------------------------------

    def folder_names(self, parent: str) -> frozenset[str]:
        if parent not in self._folder_names:
            parent_dir = self.nodes_root / parent
            if parent_dir.is_dir():
                names = frozenset(
                    n for n in os.listdir(parent_dir) if (parent_dir / n).is_dir()
                )
            else:
                names = frozenset()
            self._folder_names[parent] = names
        return self._folder_names[parent]

    def has_folder(self, parent: str, name: str) -> bool:
        return name in self.folder_names(parent)

    def folder_has_labels(self, parent: str, name: str) -> bool:
        return self.has_folder(parent, name) and (
            self.nodes_root / parent / name / LABELS_FILE
        ).is_file()

    # Records ---------------------------------------------------------------

    def _record(self, parent: str, name: str) -> FolderRecord | None:
        key = (parent, name)
        if key in self._records:
            return self._records[key]
        folder = self.nodes_root / parent / name
        labels_path = folder / LABELS_FILE
        if not labels_path.is_file():
            return None
        labels = _read_json(labels_path)
        node_path = folder / NODE_FILE
        node = _read_json(node_path) if node_path.is_file() else None
        record = FolderRecord(parent=parent, name=name, path=folder, labels=labels, node=node)
        self._records[key] = record
        return record

    def root(self, parent: str) -> FolderRecord:
        record = self._record(parent, "root")
        if record is None:
            raise LoaderError(f"parent {parent} has no root folder with labels")
        return record

    def node(self, parent: str, node_id: str) -> FolderRecord | None:
        """Labels of a visible node. None when the folder or labels.json is absent.

        Raises on a replicate name or a sealed node (rules 4 and 5).
        """
        if is_replicate_name(node_id):
            raise LoaderError(f"replicate folder {node_id} requested through node()")
        if node_id == "root":
            return self.root(parent)
        if node_id not in self.registry.nodes:
            raise LoaderError(f"node {node_id} is not in the registry")
        if self.registry.is_sealed_node(node_id):
            raise LoaderError(f"node {node_id} is sealed and its labels are never read")
        return self._record(parent, node_id)

    def replicate(self, parent: str, node_id: str) -> FolderRecord | None:
        """Labels of the replicate twin `<node_id>r`. For the noise module only.

        Returns None when the twin is sealed or the folder is absent.
        """
        if node_id == "root" or node_id not in self.registry.nodes:
            return None
        if self.registry.is_sealed_node(node_id):
            return None
        return self._record(parent, node_id + "r")

    # Structural inventory --------------------------------------------------

    def inventory(self, parent: str, name: str) -> dict[str, Any]:
        """Which files and label groups a folder has. Values are not returned.

        This scan is used by the dataset summary only. It reads the key names of
        labels.json, so it may touch sealed leftovers in the visible copy, but it
        never exposes a label value.
        """
        folder = self.nodes_root / parent / name
        out: dict[str, Any] = {
            "parent": parent,
            "name": name,
            "kind": "root" if name == "root" else ("replicate" if is_replicate_name(name) else "node"),
            "has_labels": (folder / LABELS_FILE).is_file(),
            "has_node_json": (folder / NODE_FILE).is_file(),
            "has_probe": (folder / PROBE_FILE).is_file(),
            "n_nll_files": sum(
                (folder / f"nll_rows_{key}.npy").is_file() for key in TEXT_SETS.values()
            ),
            "has_state": False,
            "has_downstream": False,
            "has_runtime": False,
        }
        if out["has_labels"]:
            keys = set(_read_json(folder / LABELS_FILE).keys())
            out["has_state"] = "state" in keys
            out["has_downstream"] = "downstream" in keys
            out["has_runtime"] = "runtime" in keys
        return out

    def parent_inventory(self, parent: str) -> list[dict[str, Any]]:
        return [self.inventory(parent, name) for name in sorted(self.folder_names(parent))]
