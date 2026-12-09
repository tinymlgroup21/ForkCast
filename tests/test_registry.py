"""Registry tests (spec section 14, registry area)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

import make_synthetic as S
from conftest import fixture_config_dict
from forkcast_eval.registry import RegistryError, load_registry, read_sha256_file


def _copy_fixture(fixture_root: Path, tmp_path: Path) -> Path:
    dst = tmp_path / "copy"
    shutil.copytree(fixture_root, dst, ignore=shutil.ignore_patterns("sealed"))
    return dst


def test_hash_check_passes_on_fixture(registry):
    assert registry.hash_ok
    assert set(registry.hashes_observed) == {"units.jsonl", "nodes.jsonl"}
    assert registry.hashes_observed == registry.hashes_expected


def test_hash_check_fails_on_modified_copy(fixture_root, tmp_path):
    root = _copy_fixture(fixture_root, tmp_path)
    with open(root / "splits" / "units.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(RegistryError, match="hash mismatch"):
        load_registry(fixture_config_dict(root, tmp_path / "r"))
    cfg = fixture_config_dict(root, tmp_path / "r", registry={"allow_hash_mismatch": True, "expected_counts": None})
    reg = load_registry(cfg)
    assert not reg.hash_ok


def test_sha256_file_format(fixture_root):
    parsed = read_sha256_file(fixture_root / "splits" / "SHA256")
    assert set(parsed) == {"units.jsonl", "nodes.jsonl"}
    assert all(len(v) == 64 for v in parsed.values())


def test_counts_match_generator(registry):
    parents = S.parent_records()
    assert len(registry.parents) == len(parents) == 9
    n_units = sum(len(S.programs_for(p["id"])) for p in parents)
    assert len(registry.units) == n_units
    assert len(registry.nodes) == len({n for u in registry.units for n in u.path})


def test_unit_equals_last_path_element_and_ids_unique(registry):
    ids = [u.unit_id for u in registry.units]
    assert len(ids) == len(set(ids))
    for unit in registry.units:
        assert unit.unit_id == unit.path[-1]
        assert len(unit.path) == len(unit.program)
        for node in unit.path:
            assert registry.nodes[node]["parent"] == unit.parent


def test_visibility_rule(registry):
    """Visible iff a train or val unit passes through and it is not a test endpoint."""
    passes_dev = set()
    test_endpoints = set()
    for unit in registry.units:
        if unit.split in ("train", "val"):
            passes_dev.update(unit.path)
        else:
            test_endpoints.add(unit.unit_id)
    for node_id, rec in registry.nodes.items():
        assert rec["visible"] == (node_id in passes_dev and node_id not in test_endpoints)


def test_corrupted_path_parent_is_rejected(fixture_root, tmp_path):
    root = _copy_fixture(fixture_root, tmp_path)
    lines = (root / "splits" / "nodes.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first["parent"] = "someone-else"
    lines[0] = json.dumps(first)
    (root / "splits" / "nodes.jsonl").write_text("\n".join(lines) + "\n")
    cfg = fixture_config_dict(root, tmp_path / "r", registry={"allow_hash_mismatch": True, "expected_counts": None})
    with pytest.raises(RegistryError, match="belongs to"):
        load_registry(cfg)


def test_duplicate_unit_is_rejected(fixture_root, tmp_path):
    root = _copy_fixture(fixture_root, tmp_path)
    path = root / "splits" / "units.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines + [lines[0]]) + "\n")
    cfg = fixture_config_dict(root, tmp_path / "r", registry={"allow_hash_mismatch": True, "expected_counts": None})
    with pytest.raises(RegistryError, match="duplicate unit"):
        load_registry(cfg)
