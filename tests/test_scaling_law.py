"""Scaling-law tests (spec sections 6.5 and 14, scaling laws area)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import make_synthetic as S
from forkcast_eval import predictions as P
from forkcast_eval.methods import scaling_law as L
from forkcast_eval.methods.base import run_method


def test_program_shapes():
    assert L.program_shape([S.ACTIONS["rtn4"]]) == "Q"
    assert L.program_shape([S.ACTIONS["wanda50"]]) == "P"
    assert L.program_shape([S.ACTIONS["sgpt50"], S.ACTIONS["gptq4"]]) == "PQ"
    assert L.program_shape([S.ACTIONS["wanda50"], S.ACTIONS["lora16"]]) == "PR"
    assert L.program_shape([S.ACTIONS["wanda50"], S.ACTIONS["ft01"]]) == "PR"
    assert L.program_shape([S.ACTIONS["cpt"], S.ACTIONS["wanda50"]]) is None
    assert L.program_shape([S.ACTIONS["lora16"]]) is None
    assert L.program_shape([S.ACTIONS["rtn4"], S.ACTIONS["wanda50"]]) is None
    assert L.program_shape([S.ACTIONS["sgpt50"], S.ACTIONS["lora16"], S.ACTIONS["gptq4"]]) is None


def test_law_q_recovers_planted_parameters():
    rng = np.random.default_rng(0)
    n = 200
    N = np.exp(rng.uniform(np.log(5e7), np.log(5e8), n))
    D = np.exp(rng.uniform(np.log(1e9), np.log(3e11), n))
    P_bits = rng.choice([4.0, 6.0, 8.0], n)
    C, a, b, g = 0.05, 0.3, 0.4, 3.0
    d = C * D ** a / N ** b * np.exp(-P_bits / g) * np.exp(rng.normal(0, 0.02, n))
    fit = L.fit_law_q(N, D, P_bits, d)
    assert not fit["fallback"]
    assert math.isclose(fit["a"], a, abs_tol=0.02) and math.isclose(fit["b"], b, abs_tol=0.02) and math.isclose(fit["g"], g, rel_tol=0.05)
    assert math.isclose(fit["C"], C, rel_tol=0.3)
    assert fit["s_log"] < 0.05
    pred = L.predict_law_q(fit, N[:5], D[:5], P_bits[:5])
    assert np.allclose(np.log(pred), np.log(d[:5]), atol=0.1)
    assert L.fit_law_q(N[:5], D[:5], P_bits[:5], d[:5])["fallback"], "fewer than 10 units"


def test_law_p_recovers_planted_parameters():
    rng = np.random.default_rng(1)
    n = 300
    N = np.exp(rng.uniform(np.log(5e7), np.log(5e8), n))
    L0 = rng.uniform(2.5, 4.0, n)
    D = np.exp(rng.uniform(np.log(1e9), np.log(3e11), n))
    s = rng.choice([0.3, 0.5], n)
    nm = (rng.uniform(size=n) < 0.3).astype(float) * (s == 0.5)
    zN = (np.log(N) - np.log(N).mean()) / np.log(N).std()
    zL = (L0 - L0.mean()) / L0.std()
    zD = (np.log(D) - np.log(D).mean()) / np.log(D).std()
    A = 0.4 + 0.1 * zN - 0.05 * zL + 0.02 * zD
    d = A * (s / 0.3) ** 2.0 * (1 + 0.5 * nm) + rng.normal(0, 0.005, n)
    fit = L.fit_law_p(N, L0, D, s, nm, d)
    assert not fit["fallback"] and fit["gamma"] == 2.0 and fit["k_nm"] == 0.5
    assert np.allclose(fit["beta"], [0.4, 0.1, -0.05, 0.02], atol=0.01)
    assert fit["s_raw"] < 0.01


def test_law_pr_fit():
    rng = np.random.default_rng(2)
    n = 50
    d_p = rng.uniform(0.2, 0.8, n)
    d_post = rng.choice([L.BUDGET_1_TOKENS / 2, L.BUDGET_1_TOKENS], n)
    m = 0.7
    d = d_p * (1 + d_post / L.BUDGET_1_TOKENS) ** (-m) * np.exp(rng.normal(0, 0.01, n))
    fit = L.fit_law_pr(d_p, d_post, d)
    assert not fit["fallback"] and math.isclose(fit["m"], m, abs_tol=0.05)
    bad = L.fit_law_pr(np.full(n, -1.0), d_post, d)
    assert bad["fallback"] and bad["n_dropped_dp_nonpositive"] == n


def test_covered_shapes_on_the_fixture(pipeline, unit_table):
    run_method(pipeline, "scaling_law", "heldout_seed", "all")
    frame = P.read_predictions(P.prediction_path(pipeline, "heldout_seed", "scaling_law", "all"))
    meta = P.read_sidecar(P.sidecar_path(pipeline, "heldout_seed", "scaling_law", "all"))
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot")].set_index("unit_id")
    by_id = unit_table.set_index("unit_id")
    for uid, row in d.iterrows():
        shape = L.program_shape(json.loads(by_id.loc[uid, "program_json"]))
        if shape is None:
            assert not row["available"], uid
    covered_shapes = {L.program_shape(json.loads(by_id.loc[uid, "program_json"])) for uid in d.index[d["available"]]}
    assert covered_shapes <= {"Q", "P", "PQ", "PR"} and covered_shapes
    assert set(frame["mode"]) == {"one_shot"} and set(frame["target"]) == set(P.EFFECT_TARGETS)
    laws = meta["selected_hyperparameters"]["laws"]["d_c4"]
    assert any(k.startswith("Q:") for k in laws) and any(k.startswith("P:") for k in laws)
    for fit in laws.values():
        assert "fallback" in fit and "distinct" in fit
    assert meta["coverage"]["d_c4"]["one_shot"] == int(d["available"].sum())


def test_units_without_tokens_seen_are_uncovered(pipeline, unit_table):
    run_method(pipeline, "scaling_law", "new_family", "all")
    frame = P.read_predictions(P.prediction_path(pipeline, "new_family", "scaling_law", "all"))
    assert not frame["available"].any(), "the otherfam parent has no tokens seen"
