"""Read parents.json, units.jsonl and nodes.jsonl and check their SHA256.

Spec sections 2.1, 2.2 and the test plan of section 14 (registry area).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from .config import data_root
from .util import program_json, sha256_file

log = logging.getLogger(__name__)

SPLITS = ("train", "val", "test_A", "test_B", "test_C", "test_D", "test_E", "test_F")
DEV_SPLITS = ("train", "val")


@dataclass
class Unit:
    unit_id: str
    parent: str
    path: list[str]
    program: list[dict]
    split: str

    @property
    def program_json(self) -> str:
        return program_json(self.program)

    @property
    def n_actions(self) -> int:
        return len(self.program)

    @property
    def is_sealed(self) -> bool:
        return self.split not in DEV_SPLITS


@dataclass
class Registry:
    parents: dict[str, dict]
    units: list[Unit]
    nodes: dict[str, dict]
    hashes_observed: dict[str, str]
    hashes_expected: dict[str, str]
    hash_ok: bool
    units_by_parent: dict[str, list[Unit]] = field(default_factory=dict)
    unit_by_id: dict[str, Unit] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.units_by_parent = {}
        self.unit_by_id = {}
        for unit in self.units:
            self.units_by_parent.setdefault(unit.parent, []).append(unit)
            self.unit_by_id[unit.unit_id] = unit

    def visible(self, node_id: str) -> bool:
        """`visible` of nodes.jsonl. The root is always visible."""
        if node_id == "root":
            return True
        return bool(self.nodes[node_id]["visible"])

    def is_sealed_node(self, node_id: str) -> bool:
        return not self.visible(node_id)

    @property
    def registry_sha256(self) -> dict[str, str]:
        return dict(self.hashes_observed)


class RegistryError(RuntimeError):
    pass


def read_sha256_file(path: Path) -> dict[str, str]:
    """Parse a `sha256sum` style file: hash, two spaces, file name."""
    out: dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2 or len(parts[0]) != 64:
                raise RegistryError(f"malformed line in {path}: {line!r}")
            out[parts[1].strip()] = parts[0].lower()
    return out


def check_hashes(splits_dir: Path, allow_mismatch: bool) -> tuple[dict, dict, bool]:
    expected = read_sha256_file(splits_dir / "SHA256")
    observed = {
        name: sha256_file(splits_dir / name) for name in ("units.jsonl", "nodes.jsonl")
    }
    ok = all(expected.get(name) == observed[name] for name in observed)
    if not ok:
        message = (
            f"registry hash mismatch in {splits_dir}: expected {expected}, observed {observed}"
        )
        if not allow_mismatch:
            raise RegistryError(message)
        log.warning(message)
    return observed, expected, ok


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_registry(config: dict) -> Registry:
    """Load the three registry files and run the structural checks."""
    root = data_root(config)
    splits_dir = root / "splits"
    observed, expected, ok = check_hashes(
        splits_dir, bool(config["registry"]["allow_hash_mismatch"])
    )

    with open(root / "plan" / "parents.json") as f:
        parent_list = json.load(f)
    parents: dict[str, dict] = {}
    for entry in parent_list:
        if entry["id"] in parents:
            raise RegistryError(f"duplicate parent id {entry['id']}")
        parents[entry["id"]] = entry

    nodes: dict[str, dict] = {}
    for row in _read_jsonl(splits_dir / "nodes.jsonl"):
        if row["node"] in nodes:
            raise RegistryError(f"duplicate node id {row['node']}")
        nodes[row["node"]] = row

    units: list[Unit] = []
    seen_units: set[str] = set()
    for row in _read_jsonl(splits_dir / "units.jsonl"):
        unit = Unit(
            unit_id=row["unit"],
            parent=row["parent"],
            path=list(row["path"]),
            program=list(row["program"]),
            split=row["split"],
        )
        if unit.unit_id != unit.path[-1]:
            raise RegistryError(f"unit {unit.unit_id} is not the last path element")
        if unit.unit_id in seen_units:
            raise RegistryError(f"duplicate unit id {unit.unit_id}")
        if len(unit.path) != len(unit.program):
            raise RegistryError(f"unit {unit.unit_id}: path and program lengths differ")
        if unit.split not in SPLITS:
            raise RegistryError(f"unit {unit.unit_id}: unknown split {unit.split}")
        if unit.parent not in parents:
            raise RegistryError(f"unit {unit.unit_id}: unknown parent {unit.parent}")
        for node_id in unit.path:
            node = nodes.get(node_id)
            if node is None:
                raise RegistryError(f"unit {unit.unit_id}: path node {node_id} not in nodes.jsonl")
            if node["parent"] != unit.parent:
                raise RegistryError(
                    f"unit {unit.unit_id}: path node {node_id} belongs to {node['parent']}"
                )
        seen_units.add(unit.unit_id)
        units.append(unit)

    return Registry(
        parents=parents,
        units=units,
        nodes=nodes,
        hashes_observed=observed,
        hashes_expected=expected,
        hash_ok=ok,
    )
