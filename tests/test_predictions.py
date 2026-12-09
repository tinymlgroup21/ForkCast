"""Prediction frame and file tests (spec sections 7 and 14, predictions area)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import make_synthetic as S
from forkcast_eval import predictions as P
from forkcast_eval.tableio import read_csv, write_csv


def _score(unit_table, n=4):
    return unit_table[unit_table["labelled"]].head(n)[["unit_id", "parent"]].reset_index(drop=True)


def test_finalize_fills_widens_and_sorts(unit_table):
    score = _score(unit_table, 3)
    frame = P.make_rows(score.iloc[:2], "d_c4", "one_shot", pred=[0.5, 0.2], q10=[0.6, 0.1], q90=[0.4, 0.3], n_train=[3, 4])
    out, widened = P.finalize_frame(frame, "s", "all", "m", score, ["d_c4", "d_fwe"], ["one_shot"])
    assert len(out) == 3 * 2 and list(out.columns) == P.PRED_COLUMNS
    assert out.equals(out.sort_values(["unit_id", "target", "mode"]).reset_index(drop=True))
    first = out[(out["unit_id"] == score.loc[0, "unit_id"]) & (out["target"] == "d_c4")].iloc[0]
    assert first["q10"] == 0.5 and first["q90"] == 0.5 and first["available"], "q10 above pred is pulled down, q90 below pred pushed up"
    assert widened == {"d_c4": 1, "d_fwe": 0}
    missing = out[(out["target"] == "d_fwe")]
    assert not missing["available"].any() and missing["pred"].isna().all() and (missing["n_train"] == 0).all()
    assert (out["split"] == "s").all() and (out["method"] == "m").all()


def test_finalize_rejects_bad_method_output(unit_table):
    score = _score(unit_table, 2)
    dup = pd.concat([P.make_rows(score, "d_c4", "one_shot", [0, 0], [0, 0], [0, 0], 1)] * 2)
    with pytest.raises(P.PredictionError, match="duplicate"):
        P.finalize_frame(dup, "s", "all", "m", score, ["d_c4"], ["one_shot"])
    bad = P.make_rows(score, "d_zzz", "one_shot", [0, 0], [0, 0], [0, 0], 1)
    with pytest.raises(P.PredictionError, match="undeclared"):
        P.finalize_frame(bad, "s", "all", "m", score, ["d_c4"], ["one_shot"])


def _valid(unit_table):
    score = _score(unit_table, 3)
    frame = P.make_rows(score, "d_c4", "one_shot", [0.1, 0.2, 0.3], [0.0, 0.1, 0.2], [0.2, 0.3, 0.4], 5)
    out, _ = P.finalize_frame(frame, "s", "all", "m", score, ["d_c4"], ["one_shot"])
    return out, list(score["unit_id"])


def test_validate_names_the_row(unit_table):
    out, ids = _valid(unit_table)
    P.validate_frame(out, ids)
    with pytest.raises(P.PredictionError, match="misses unit"):
        P.validate_frame(out.iloc[1:].reset_index(drop=True), ids)
    with pytest.raises(P.PredictionError, match="duplicate row 1"):
        P.validate_frame(pd.concat([out.iloc[:1], out], ignore_index=True), ids)
    bad = out.copy()
    bad.loc[0, "target"] = "d_nope"
    with pytest.raises(P.PredictionError, match="unknown target in row 0"):
        P.validate_frame(bad, ids)
    bad = out.copy()
    bad.loc[1, "q10"], bad.loc[1, "q90"] = 0.9, 0.0
    with pytest.raises(P.PredictionError, match="row 1 .*q10 > q90"):
        P.validate_frame(bad, ids)
    bad = out.copy()
    bad.loc[2, "unit_id"] = "ffffffffffffffff"
    with pytest.raises(P.PredictionError, match="unknown unit id in row 2"):
        P.validate_frame(bad, ids)
    bad = out.copy()
    bad.loc[0, "available"] = False
    with pytest.raises(P.PredictionError, match="available flag"):
        P.validate_frame(bad, ids)


def test_round_trip_and_byte_identity(unit_table, tmp_path):
    out, _ = _valid(unit_table)
    out.loc[0, "pred"] = 0.1 + 0.2  # a value with a long repr
    h1 = write_csv(out, tmp_path / "a.csv", P.PRED_SCHEMA)
    h2 = write_csv(out, tmp_path / "b.csv", P.PRED_SCHEMA)
    assert h1 == h2 and (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()
    back = P.read_predictions(tmp_path / "a.csv")
    pd.testing.assert_frame_equal(back, out, check_dtype=False)
    assert back.loc[0, "pred"] == 0.1 + 0.2
    text = (tmp_path / "a.csv").read_text()
    assert "true" in text and "\r" not in text and text.endswith("\n")


def test_predict_view_is_a_firewall(unit_table, transition_table):
    ids = list(unit_table.loc[unit_table["labelled"], "unit_id"].head(10))
    score, trans = P.predict_view(unit_table, transition_table, ids, "one_shot")
    assert list(score.columns) == P.SCORE_VIEW_COLUMNS
    for col in P.DROPPED_UNIT_COLUMNS:
        assert col not in score.columns
    for prefix in ("y_", "d_", "acc_", "dacc_", "sn.", "rtn."):
        assert not [c for c in score.columns if c.startswith(prefix)], prefix
    assert "has_replicate" not in score.columns and "d_c4_rep" not in score.columns
    assert len(trans) == 0 and list(trans.columns) == P.TRANSITION_VIEW_COLUMNS
    assert len(score) == 10 and list(score["unit_id"]) == sorted(ids)

    lab = unit_table[unit_table["labelled"]]
    ids = list(lab["unit_id"])
    score, trans = P.predict_view(unit_table, transition_table, ids, "last_step_measured")
    assert len(trans) == int(lab["avail_last_step_measured"].sum())
    assert set(trans["dst_node"]) == set(lab.loc[lab["avail_last_step_measured"], "unit_id"])
    for col in P.DROPPED_TRANSITION_COLUMNS:
        assert col not in trans.columns
    assert not [c for c in trans.columns if c.startswith("dst.") or c.startswith("d_step") or c.startswith("d_cum")]
    assert "src.nll_c4" in trans.columns and "avail_src_state" in trans.columns and "y0_c4" in trans.columns
    # a unit through the sealed node has no row
    sealed_unit = S.node_id(S.SET_PARENT, ["sgpt50", "gptq4"])
    assert sealed_unit not in set(trans["dst_node"])


def test_fit_view_hides_replicates(unit_table):
    ids = list(unit_table.loc[unit_table["labelled"], "unit_id"])
    view = P.fit_view(unit_table, ids)
    assert "has_replicate" not in view.columns and "d_c4_rep" not in view.columns
    assert "d_c4" in view.columns and "sn.probe_nll" in view.columns, "the training side sees its labels"


def test_truth_columns():
    assert P.truth_column("d_c4") == "d_c4" and P.truth_column("state.probe_nll") == "sn.probe_nll"
    assert P.truth_column("nll.fwe") == "y_fwe" and P.truth_column("acc.piqa") == "acc_piqa"
    assert P.root_column("nll.fwe") == "y0_fwe" and P.root_column("state.probe_nll") == "s0.probe_nll"
    assert P.text_set_of("d_wiki26") == "wiki26" and P.text_set_of("nll.c4") == "c4" and P.text_set_of("acc.piqa") is None
    assert len(P.ALL_TARGETS) == 4 + 80 + 4 + 6 + 3


def test_conformal_adjustment_rule():
    scores = np.array([0.5, 0.1, 0.3, 0.2, 0.4])  # n = 5: ceil(0.8 * 6) = 5 -> s_(5)
    assert P.conformal_adjustment(scores) == 0.5
    scores = np.arange(1, 10) / 10  # n = 9: ceil(8) = 8 -> s_(8) = 0.8
    assert math.isclose(P.conformal_adjustment(scores), 0.8)
    assert P.conformal_adjustment(np.array([0.1, 0.2, 0.3])) is None
    oof = pd.DataFrame({"target": ["d_c4"] * 4, "mode": ["one_shot"] * 4, "pred": [0.0] * 4,
                        "q10": [-0.1] * 4, "q90": [0.1] * 4, "truth": [0.0, 0.3, -0.2, 0.05]})
    frame = pd.DataFrame({"unit_id": ["a"], "parent": ["p"], "split": ["s"], "fold": ["all"], "method": ["m"], "target": ["d_c4"],
                          "mode": ["one_shot"], "pred": [1.0], "q10": [0.9], "q90": [1.1], "available": [True], "n_train": [1]})
    adjusted, info = P.conformal_adjust(frame, oof)
    # scores: max(q10 - d, d - q90) = [-0.1, 0.2, 0.1, -0.05] -> sorted [-0.1, -0.05, 0.1, 0.2]; ceil(0.8 * 5) = 4 -> 0.2
    assert math.isclose(info["conformal_s"]["d_c4/one_shot"], 0.2)
    assert math.isclose(adjusted.loc[0, "q10"], 0.7) and math.isclose(adjusted.loc[0, "q90"], 1.3)
