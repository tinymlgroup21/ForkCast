"""Latent world model on the fixture (spec section 6.8). Small grid and few
epochs so the test runs in seconds; the real settings are in the config."""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("torch", reason="method 8 needs torch")

from forkcast_eval import predictions as P  # noqa: E402
from forkcast_eval.methods.base import run_method  # noqa: E402
from forkcast_eval.methods.latent_wm import ACTION_COLS, FIELDS, SOURCE_COLS  # noqa: E402

SMALL = {"latent_grid": [16], "hidden_grid": [32], "epochs": 30, "patience": 5, "members": 2}


@pytest.fixture(scope="module")
def wm_cfg(pipeline):
    cfg = dict(pipeline)
    cfg["methods"] = {"latent_wm": SMALL}
    run_method(cfg, "latent_wm", "heldout_seed", "all")
    return cfg


def test_dimensions():
    assert len(SOURCE_COLS) == 105 and len(ACTION_COLS) == 20 and len(FIELDS) == 90


def test_file_modes_and_sidecar(wm_cfg):
    frame = P.read_predictions(P.prediction_path(wm_cfg, "heldout_seed", "latent_wm", "all"))
    meta = P.read_sidecar(P.sidecar_path(wm_cfg, "heldout_seed", "latent_wm", "all"))
    assert set(frame["mode"]) == {"one_shot", "rollout", "last_step_measured"}
    assert frame["target"].nunique() == 94
    sel = meta["selected_hyperparameters"]["one_shot"]
    assert sel["latent"] == 16 and sel["hidden"] == 32 and sel["members"] == 2 and sel["epochs"] >= 1
    assert sel["n_two_step_pairs"] > 0 and sel["device"] == "cpu" and meta["compute"] == "cpu"
    assert "d_c4" in meta["residual_q10"], "out-of-fold predictions give the residual percentiles"
    d = frame[(frame["target"] == "d_c4")]
    assert d[d["mode"] == "one_shot"]["available"].all() and d[d["mode"] == "rollout"]["available"].all()


def test_one_shot_equals_rollout_and_length_one_last_step(wm_cfg, unit_table):
    frame = P.read_predictions(P.prediction_path(wm_cfg, "heldout_seed", "latent_wm", "all"))
    d = frame[frame["target"] == "d_c4"].pivot(index="unit_id", columns="mode", values=["pred", "q10", "q90", "available"])
    for col in ("pred", "q10", "q90"):
        assert (d[(col, "one_shot")].to_numpy() == d[(col, "rollout")].to_numpy()).all(), "one_shot is the rollout through the latent"
    by_id = unit_table.set_index("unit_id")
    one = d[(by_id.loc[d.index, "n_actions"] == 1).to_numpy()]
    for col in ("pred", "q10", "q90"):
        a = one[(col, "one_shot")].to_numpy(dtype=float)
        b = one[(col, "last_step_measured")].to_numpy(dtype=float)
        assert np.allclose(a, b, atol=1e-6), col
    through = [u for u in d.index if by_id.loc[u, "n_sealed_on_path"] > 0]
    assert through and not d.loc[through, ("available", "last_step_measured")].any()


def test_intervals_contain_predictions_and_runs_are_identical(wm_cfg):
    path = P.prediction_path(wm_cfg, "heldout_seed", "latent_wm", "all")
    frame = P.read_predictions(path)
    ok = frame[frame["available"]]
    assert ((ok["q10"] <= ok["pred"]) & (ok["pred"] <= ok["q90"])).all()
    assert (ok["q90"] > ok["q10"]).all(), "Gaussian intervals have positive width"
    before = path.read_bytes()
    run_method(wm_cfg, "latent_wm", "heldout_seed", "all")
    assert path.read_bytes() == before
