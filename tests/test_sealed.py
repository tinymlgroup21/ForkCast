"""Sealed data tests (spec sections 2.5 and 14)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import make_synthetic as S
from conftest import REPO_ROOT, fixture_config_dict
from forkcast_eval import sealed
from forkcast_eval.sealed import SealedAccessError, open_sealed, unseal_allowed


def test_refused_without_both_switches(monkeypatch, fixture_config):
    monkeypatch.delenv(sealed.UNSEAL_ENV, raising=False)
    assert not unseal_allowed(fixture_config)
    with pytest.raises(SealedAccessError):
        open_sealed(fixture_config, ["test_A"])
    monkeypatch.setenv(sealed.UNSEAL_ENV, "1")
    assert not unseal_allowed(fixture_config), "the environment variable alone is not enough"
    with pytest.raises(SealedAccessError):
        open_sealed(fixture_config, ["test_A"])
    monkeypatch.delenv(sealed.UNSEAL_ENV)
    cfg = dict(fixture_config, sealed={"unseal": True})
    assert not unseal_allowed(cfg), "the config flag alone is not enough"
    with pytest.raises(SealedAccessError):
        open_sealed(cfg, ["test_A"])


def test_unseal_reads_and_logs(monkeypatch, fixture_root, tmp_path):
    cfg = fixture_config_dict(fixture_root, tmp_path / "results", sealed={"unseal": True})
    monkeypatch.setenv(sealed.UNSEAL_ENV, "1")
    store = open_sealed(cfg, ["test_A"])
    rows = store.manifest()
    assert rows and all(r["parent"] and r["node"] for r in rows)
    parent = "fakeia-10m-seed2@step100"
    nid = S.node_id(parent, ["sgpt50"])
    rec = store.folder(parent, nid)
    assert rec is not None and rec.has_state
    assert abs(rec.nll_mean("c4") - S.root_nll(parent)["c4"] - S.effect_c4(parent, ["sgpt50"])) < 1e-9
    log = tmp_path / "results" / "logs" / "unseal.log"
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and '"splits": ["test_A"]' in lines[0]


def test_sealed_units_have_nan_labels_although_folder_exists(unit_table, loader, registry):
    sealed_units = unit_table[unit_table["is_sealed"]]
    assert len(sealed_units) == 2 * 9
    label_cols = [c for c in unit_table.columns if c.startswith(("y_", "d_", "acc_", "dacc_", "sn."))]
    assert sealed_units[label_cols].isna().all().all()
    assert not sealed_units["labelled"].any()
    leftovers = sealed_units[sealed_units["parent"].str.contains("seed1") & (sealed_units["split"] == "test_A")]
    assert len(leftovers) == 4
    for _, row in leftovers.iterrows():
        assert loader.has_folder(row["parent"], row["unit_id"])
        assert registry.is_sealed_node(row["unit_id"])


def test_no_module_names_the_sealed_folder_except_sealed_and_config():
    pattern = re.compile(r"forkcast_db_sealed")
    offenders = []
    for path in (REPO_ROOT / "forkcast_eval").rglob("*.py"):
        if path.name in ("sealed.py", "config.py"):
            continue
        if pattern.search(path.read_text()):
            offenders.append(str(path))
    assert offenders == []
