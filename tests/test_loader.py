"""Loader tests (spec section 14, loader area) and the read-only rules."""

from __future__ import annotations

import builtins
import math
from pathlib import Path

import numpy as np
import pytest

import make_synthetic as S
from forkcast_eval.loader import (
    STATE_FIELDS, FolderRecord, Loader, LoaderError, is_replicate_name, size_label,
)
from forkcast_eval.tables_build import build_tables


def _parent_and_unit(registry, parent, keys):
    nid = S.node_id(parent, keys)
    return parent, nid


def test_state_field_list():
    assert len(STATE_FIELDS) == 80
    assert STATE_FIELDS[0] == "probe_nll"
    assert STATE_FIELDS[8] == "attn_in.w_rms.mean"
    assert STATE_FIELDS[9] == "attn_in.w_rms.sd"
    assert STATE_FIELDS[-1] == "mlp_out.grad_ratio.sd"


def test_size_label_dictionary_and_derived_labels():
    assert size_label(7.0e7) == "70m" and size_label(1.62e8) == "160m" and size_label(4.05e8) == "410m"
    assert size_label(1.0e7) == "10m"
    # parents of later label versions get a derived label
    assert size_label(5.6e8) == "560m" and size_label(1.25e8) == "125m" and size_label(4.94e8) == "494m"
    assert size_label(1.1e9) == "1b1" and size_label(1.71e9) == "1b7" and size_label(1.0e9) == "1b0" and size_label(3.22e10) == "32b2"
    with pytest.raises(LoaderError):
        size_label(0.0)


def test_root_folder(loader):
    root = loader.root(S.SET_PARENT)
    assert root.is_root and root.has_state and root.has_downstream
    assert root.state_field_order_ok()
    assert math.isclose(root.nll_mean("c4"), S.root_nll(S.SET_PARENT)["c4"])
    rows = root.nll_rows("c4")
    assert rows.shape == (S.N_ROWS,)
    assert abs(rows.mean() - root.nll_mean("c4")) < 1e-6
    assert root.nll_tokens("c4") == S.N_ROWS * S.TOKENS_PER_ROW


def test_prune_and_train_nodes(loader):
    parent = S.SET_PARENT
    prune = loader.node(parent, S.node_id(parent, ["wanda50"]))
    assert prune is not None and prune.has_state and prune.node["action"]["op"] == "prune"
    assert prune.probe_per_block() is not None
    train = loader.node(parent, S.node_id(parent, ["wanda50", "lora16"]))
    assert train.node["steps"] == 256
    assert train.node["action"]["keep_mask"] is True


def test_state_equals_probe_block_statistics(loader):
    parent = S.SET_PARENT
    rec = loader.node(parent, S.node_id(parent, ["wanda50"]))
    blocks = rec.probe_per_block()
    for key in ("attn_in.w_rms", "mlp_out.sparsity"):
        col = np.array([b[key] for b in blocks], dtype=float)
        assert math.isclose(rec.state(f"{key}.mean"), col.mean(), rel_tol=1e-12)
        assert math.isclose(rec.state(f"{key}.sd"), col.std(ddof=0), rel_tol=1e-12, abs_tol=1e-15)


def test_record_without_state_is_unavailable():
    rec = FolderRecord(parent="p", name="n", path=Path("."), labels={"model": {}, "nll": {}}, node=None)
    assert not rec.has_state and not rec.has_downstream and not rec.has_runtime
    assert math.isnan(rec.state("probe_nll"))
    assert math.isnan(rec.acc("piqa"))
    assert math.isnan(rec.nll_mean("c4"))


def test_replicates_only_through_replicate(loader):
    parent = S.SET_PARENT
    nid = S.node_id(parent, ["wanda50"])
    assert is_replicate_name(nid + "r") and not is_replicate_name("root")
    with pytest.raises(LoaderError, match="replicate"):
        loader.node(parent, nid + "r")
    rep = loader.replicate(parent, nid)
    assert rep is not None and rep.name == nid + "r"
    assert rep.node["action"]["calib"] == "calib2"
    assert math.isclose(rep.nll_mean("c4") - loader.root(parent).nll_mean("c4"),
                        S.replicate_effect(parent, ["wanda50"], "c4"), rel_tol=1e-9)
    # seed-2 parents have no replicates
    other = "fakeia-10m-seed2@step100"
    assert loader.replicate(other, S.node_id(other, ["wanda50"])) is None


def test_sealed_node_is_refused(loader, registry):
    parent = S.SET_PARENT
    sealed = S.node_id(parent, ["sgpt50"])
    assert registry.is_sealed_node(sealed)
    assert loader.has_folder(parent, sealed), "leftover folder exists in the visible copy"
    with pytest.raises(LoaderError, match="sealed"):
        loader.node(parent, sealed)
    assert loader.replicate(parent, sealed) is None, "twin of a sealed node is not used"


def test_missing_folder_returns_none(loader, registry):
    parent = S.SET_PARENT
    mag = S.node_id(parent, ["mag50"])
    assert registry.visible(mag)
    assert not loader.has_folder(parent, mag)
    assert loader.node(parent, mag) is None


def test_inventory_is_structural(loader):
    inv = loader.inventory(S.SET_PARENT, "root")
    assert inv["kind"] == "root" and inv["has_state"] and inv["has_downstream"] and inv["n_nll_files"] == 4
    assert "labels" not in inv


class _OpenRecorder:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def __call__(self, real_open):
        def wrapped(file, mode="r", *args, **kwargs):
            if isinstance(file, (str, Path)):
                self.calls.append((str(file), str(mode)))
            return real_open(file, mode, *args, **kwargs)
        return wrapped


def test_data_opened_read_only_and_never_v1_or_sealed(monkeypatch, fixture_config, fixture_root):
    recorder = _OpenRecorder()
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", recorder(real_open))
    import io
    monkeypatch.setattr(io, "open", recorder(real_open))
    build_tables(fixture_config)
    data_root = str(fixture_root.resolve())
    sealed_root = str((fixture_root / "sealed").resolve())
    under_data = [(p, m) for p, m in recorder.calls if p.startswith(data_root)]
    assert under_data, "the build must read the data"
    for path, mode in under_data:
        assert not any(c in mode for c in "wax+"), f"write mode on {path}"
        assert "/v1/" not in path, f"v1 opened: {path}"
        assert not path.startswith(sealed_root), f"sealed folder opened: {path}"


def test_sealed_folder_never_listed(monkeypatch, fixture_config, fixture_root):
    import os

    listed: list[str] = []
    real_listdir = os.listdir

    def spy(path="."):
        listed.append(str(path))
        return real_listdir(path)

    monkeypatch.setattr(os, "listdir", spy)
    build_tables(fixture_config)
    sealed_root = str((fixture_root / "sealed").resolve())
    assert listed
    assert not any(p.startswith(sealed_root) for p in listed)
