"""Trivial methods on the fixture (spec sections 6.1 to 6.3 and 14)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

import make_synthetic as S
from conftest import REPO_ROOT
from forkcast_eval import predictions as P
from forkcast_eval.methods.base import run_method
from forkcast_eval.tableio import read_parquet

KEYS = {S.program_json(k): k for k in S.ANCHORS + [k for k, _ in S.EXTRAS] + [k for k, _ in S.SET_EXTRAS]}


def _load(cfg, split, method, fold="all"):
    frame = P.read_predictions(P.prediction_path(cfg, split, method, fold))
    meta = P.read_sidecar(P.sidecar_path(cfg, split, method, fold))
    return frame, meta


@pytest.fixture(scope="module")
def runs(pipeline):
    cfg = pipeline
    for method in ("parent_copy", "program_mean", "action_mean", "lookup"):
        run_method(cfg, method, "heldout_seed", "all")
    run_method(cfg, "program_mean", "new_programs", "all")
    run_method(cfg, "parent_copy", "new_programs", "all")
    return cfg


def test_files_validate_and_cover_every_score_unit(runs):
    manifest = json.load(open(f"{runs['results_root']}/data/splits.json"))
    score = manifest["heldout_seed"]["all"]["score_units"]
    for method, modes in (("parent_copy", 3), ("program_mean", 1), ("action_mean", 2), ("lookup", 1)):
        frame, meta = _load(runs, "heldout_seed", method)
        P.validate_frame(frame, score)
        assert len(frame) == len(score) * (4 + 90) * modes
        assert meta["method"] == method and meta["split"] == "heldout_seed" and "residual_q10" in meta and "widened" in meta
        assert set(meta["coverage"]["d_c4"]) == set(frame["mode"].unique())


def test_parent_copy_is_zero_with_training_percentiles(runs, unit_table):
    frame, meta = _load(runs, "heldout_seed", "parent_copy")
    manifest = json.load(open(f"{runs['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    train = unit_table[unit_table["unit_id"].isin(manifest["train_units"])]
    for mode in ("one_shot", "rollout"):
        d = frame[(frame["target"] == "d_c4") & (frame["mode"] == mode)]
        assert (d["pred"] == 0).all() and d["available"].all()
        q10, q90 = np.percentile(train["d_c4"], [10, 90])
        assert np.allclose(d["q10"], min(q10, 0.0)) and np.allclose(d["q90"], max(q90, 0.0))
    state = frame[(frame["target"] == "state.probe_nll") & (frame["mode"] == "one_shot")].set_index("unit_id")
    by_id = unit_table.set_index("unit_id")
    assert np.allclose(state["pred"], by_id.loc[state.index, "s0.probe_nll"])
    nll = frame[(frame["target"] == "nll.c4") & (frame["mode"] == "one_shot")].set_index("unit_id")
    assert np.allclose(nll["pred"], by_id.loc[nll.index, "y0_c4"])


def test_parent_copy_last_step_uses_the_measured_source(runs, unit_table, transition_table):
    frame, _ = _load(runs, "heldout_seed", "parent_copy")
    lsm = frame[(frame["target"] == "d_c4") & (frame["mode"] == "last_step_measured")].set_index("unit_id")
    by_id = unit_table.set_index("unit_id")
    for uid, row in lsm.iterrows():
        u = by_id.loc[uid]
        if not u["avail_last_step_measured"]:
            assert not row["available"]
            continue
        assert row["available"]
        if u["n_actions"] == 1:
            assert row["pred"] == 0.0
        else:
            keys = KEYS[u["program_json"]]
            assert math.isclose(row["pred"], S.effect_c4(u["parent"], keys[:-1]), abs_tol=1e-9)
    through = S.node_id("fakeia-10m-seed2@step100", ["sgpt50", "gptq4"])
    assert not lsm.loc[through, "available"]


def test_program_mean_closed_form(runs, unit_table):
    frame, meta = _load(runs, "heldout_seed", "program_mean")
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot")].set_index("unit_id")
    by_id = unit_table.set_index("unit_id")
    train_parents = [p["id"] for p in S.parent_records() if S.parent_seed(p["id"]) == 1]
    for uid, row in d.iterrows():
        u = by_id.loc[uid]
        keys = KEYS[u["program_json"]]
        matched = [p for p in train_parents if any(k == keys for k, _ in [(kk, None) for kk in S.programs_for(p)] for _ in [0]) or any(kk == keys for kk, _ in S.programs_for(p))]
        matched = [p for p in train_parents if any(kk == keys for kk, _ in S.programs_for(p))]
        assert matched, "every seed-2 program exists on the seed-1 parents"
        expected = np.mean([S.effect_c4(p, keys) for p in matched])
        assert row["available"] and math.isclose(row["pred"], expected, abs_tol=1e-9)
        assert row["n_train"] == len(matched)
        if len(matched) >= 8:
            assert row["q10"] <= row["pred"] <= row["q90"]
        else:
            assert math.isclose(row["q10"], min(expected + meta["residual_q10"]["d_c4"], expected), abs_tol=1e-9)
    assert d["available"].all()


def test_program_mean_unavailable_for_new_programs(runs):
    frame, meta = _load(runs, "new_programs", "program_mean")
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot")]
    assert len(d) == 4 and not d["available"].any(), "the swapped program is val everywhere, so no training unit matches"
    assert meta["coverage"]["d_c4"]["one_shot"] == 0
    pc, _ = _load(runs, "new_programs", "parent_copy")
    assert pc[(pc["target"] == "d_c4") & (pc["mode"] == "one_shot")]["available"].all()


def test_lookup_closed_form_and_coverage(runs, unit_table, transition_table):
    """The point prediction equals the single other-seed unit. With one training
    seed no inner fold can match out of fold, so there are no residual
    percentiles, no interval can be formed, and every file row is unavailable."""
    from forkcast_eval.methods.trivial import Lookup

    manifest = json.load(open(f"{runs['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    method = Lookup({})
    method.fit(P.fit_view(unit_table, manifest["train_units"]), transition_table.iloc[:0], runs, np.random.default_rng(0))
    score, trans = P.predict_view(unit_table, transition_table, manifest["score_units"], "one_shot")
    raw = method.predict(score, trans, "one_shot")
    d = raw[(raw["target"] == "d_c4") & (raw["mode"] == "one_shot")].set_index("unit_id")
    by_id = unit_table.set_index("unit_id")
    for uid, row in d.iterrows():
        u = by_id.loc[uid]
        keys = KEYS[u["program_json"]]
        twin = u["parent"].replace("seed2", "seed1")
        assert any(kk == keys for kk, _ in S.programs_for(twin))
        assert math.isclose(row["pred"], S.effect_c4(twin, keys), abs_tol=1e-9) and row["n_train"] == 1
        assert math.isnan(row["q10"]), "one match is below the minimum of 4 and there is no residual fallback"
    frame, meta = _load(runs, "heldout_seed", "lookup")
    file_rows = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot")]
    assert not file_rows["available"].any() and meta["coverage"]["d_c4"]["one_shot"] == 0
    assert "d_c4" in meta["notes"]["missing_residual_percentiles"]


def test_action_mean_closed_form(runs, unit_table):
    frame, _ = _load(runs, "heldout_seed", "action_mean")
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot")].set_index("unit_id")
    manifest = json.load(open(f"{runs['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    train = unit_table[unit_table["unit_id"].isin(manifest["train_units"])].copy()
    train["last"] = [json.dumps(json.loads(pj)[-1], sort_keys=True) for pj in train["program_json"]]
    by_id = unit_table.set_index("unit_id")
    for uid, row in d.head(30).iterrows():
        last = json.dumps(json.loads(by_id.loc[uid, "program_json"])[-1], sort_keys=True)
        matched = train.loc[train["last"] == last, "d_c4"]
        assert row["available"] and math.isclose(row["pred"], matched.mean(), abs_tol=1e-9) and row["n_train"] == len(matched)
    assert d["available"].all()
    lsm = frame[(frame["target"] == "d_c4") & (frame["mode"] == "last_step_measured")]
    assert lsm["available"].sum() == int(by_id.loc[lsm["unit_id"], "avail_last_step_measured"].sum())


def test_byte_identical_on_rerun(runs):
    path = P.prediction_path(runs, "heldout_seed", "lookup", "all")
    before = path.read_bytes()
    run_method(runs, "lookup", "heldout_seed", "all")
    assert path.read_bytes() == before


def test_label_firewall(runs, unit_table, transition_table, tmp_path):
    """Replacing every label column of the score units by NaN leaves the files identical."""
    cfg = dict(runs, results_root=str(tmp_path))
    import shutil

    shutil.copytree(f"{runs['results_root']}/data", tmp_path / "data")
    manifest = json.load(open(tmp_path / "data" / "splits.json"))
    blinded = unit_table.copy()
    score = blinded["unit_id"].isin(manifest["heldout_seed"]["all"]["score_units"])
    for col in P.DROPPED_UNIT_COLUMNS:
        if blinded[col].dtype == bool:
            blinded.loc[score, col] = False
        elif blinded[col].dtype.kind == "f":
            blinded.loc[score, col] = np.nan
    for method in ("parent_copy", "program_mean", "action_mean", "lookup"):
        run_method(cfg, method, "heldout_seed", "all", units=blinded, transitions=transition_table, manifest=manifest)
        a = P.prediction_path(runs, "heldout_seed", method, "all").read_bytes()
        b = P.prediction_path(cfg, "heldout_seed", method, "all").read_bytes()
        assert a == b, method
