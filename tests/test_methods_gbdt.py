"""GBDT tests on the fixture (spec sections 6.4 and 14, GBDT area)."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from forkcast_eval import predictions as P
from forkcast_eval.methods.base import run_method

SMALL_GRID = [{"num_leaves": 7, "learning_rate": 0.1, "min_child_samples": 5, "lambda_l2": 0},
              {"num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 5, "lambda_l2": 1}]


@pytest.fixture(scope="module")
def gbdt_cfg(pipeline):
    cfg = dict(pipeline)
    cfg["methods"] = {"gbdt": {"grid": SMALL_GRID, "max_rounds": 200, "early_stopping": 20}}
    return cfg


def test_fit_predict_fast_and_deterministic(gbdt_cfg):
    t0 = time.time()
    run_method(gbdt_cfg, "gbdt", "heldout_seed", "all")
    elapsed = time.time() - t0
    assert elapsed < 30, elapsed
    path = P.prediction_path(gbdt_cfg, "heldout_seed", "gbdt", "all")
    first = path.read_bytes()
    meta = P.read_sidecar(P.sidecar_path(gbdt_cfg, "heldout_seed", "gbdt", "all"))
    assert meta["selected_hyperparameters"]["one_shot"]["grid_point"] in SMALL_GRID
    assert meta["selected_hyperparameters"]["one_shot"]["backend"] == "lightgbm"
    assert set(meta["selected_hyperparameters"]["one_shot"]["targets"]) == set(P.EFFECT_TARGETS)
    assert meta["residual_q10"]["d_c4"] <= meta["residual_q90"]["d_c4"]
    run_method(gbdt_cfg, "gbdt", "heldout_seed", "all")
    assert path.read_bytes() == first, "byte-identical on two runs"
    frame = P.read_predictions(path)
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot")]
    assert d["available"].all() and (d["q10"] <= d["pred"]).all() and (d["pred"] <= d["q90"]).all()
    assert set(frame["mode"]) == {"one_shot"} and set(frame["target"]) == set(P.EFFECT_TARGETS)


def test_thread_count_does_not_change_the_file(gbdt_cfg, tmp_path):
    """With deterministic true, LightGBM builds the same trees for any thread count."""
    import shutil

    files = {}
    for threads in (1, 8):
        cfg = dict(gbdt_cfg, results_root=str(tmp_path / f"t{threads}"))
        shutil.copytree(f"{gbdt_cfg['results_root']}/data", tmp_path / f"t{threads}" / "data")
        cfg["methods"] = {"gbdt": {**gbdt_cfg["methods"]["gbdt"], "num_threads": threads}}
        run_method(cfg, "gbdt", "heldout_seed", "all")
        files[threads] = P.prediction_path(cfg, "heldout_seed", "gbdt", "all").read_bytes()
        meta = P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", "gbdt", "all"))
        assert meta["selected_hyperparameters"]["one_shot"]["num_threads"] == threads
    assert files[1] == files[8]


def test_widening_counter(gbdt_cfg):
    meta = P.read_sidecar(P.sidecar_path(gbdt_cfg, "heldout_seed", "gbdt", "all"))
    assert set(meta["widened"]) == set(P.EFFECT_TARGETS)
    assert all(v >= 0 for v in meta["widened"].values())
    frame = P.read_predictions(P.prediction_path(gbdt_cfg, "heldout_seed", "gbdt", "all"))
    # every interval contains its prediction after widening
    ok = frame[frame["available"]]
    assert ((ok["q10"] <= ok["pred"]) & (ok["pred"] <= ok["q90"])).all()


def test_variants_change_the_feature_set(gbdt_cfg):
    run_method(gbdt_cfg, "gbdt:reduced:with_history", "heldout_seed", "all")
    meta = P.read_sidecar(P.sidecar_path(gbdt_cfg, "heldout_seed", "gbdt:reduced:with_history", "all"))
    sel = meta["selected_hyperparameters"]["one_shot"]
    assert sel["state_mode"] == "reduced" and sel["history_mode"] == "with"
    full = P.read_sidecar(P.sidecar_path(gbdt_cfg, "heldout_seed", "gbdt", "all"))["selected_hyperparameters"]["one_shot"]
    assert full["n_features"] == 193 and sel["n_features"] < 193
    assert P.prediction_path(gbdt_cfg, "heldout_seed", "gbdt:reduced:with_history", "all").parent.name == "gbdt__reduced__with_history"


def test_gbdt_beats_parent_copy_on_the_fixture(gbdt_cfg, unit_table):
    frame = P.read_predictions(P.prediction_path(gbdt_cfg, "heldout_seed", "gbdt", "all"))
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot")].set_index("unit_id")
    truth = unit_table.set_index("unit_id").loc[d.index, "d_c4"]
    assert (d["pred"] - truth).abs().mean() < truth.abs().mean()


def test_sklearn_fallback_runs(gbdt_cfg):
    cfg = dict(gbdt_cfg)
    cfg["methods"] = {"gbdt": {"grid": SMALL_GRID[:1], "max_rounds": 50, "early_stopping": 10, "backend": "sklearn"}}
    cfg["results_root"] = gbdt_cfg["results_root"]
    run_method(cfg, "gbdt", "new_family", "all")
    meta = P.read_sidecar(P.sidecar_path(cfg, "new_family", "gbdt", "all"))
    assert meta["selected_hyperparameters"]["one_shot"]["backend"] == "sklearn"
    frame = P.read_predictions(P.prediction_path(cfg, "new_family", "gbdt", "all"))
    assert frame[frame["target"] == "d_c4"]["available"].all()
