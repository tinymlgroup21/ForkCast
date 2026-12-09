"""Metric tests against hand-computed values (spec sections 8 and 14)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import kendalltau

from forkcast_eval import metrics as M
from forkcast_eval.bootstrap import aggregate, paired_difference


def test_sibling_mae_hand():
    mu = np.array([0.1, 0.3, 0.2])
    d = np.array([0.0, 0.4, 0.2])
    # centred mu: [-0.1, 0.1, 0.0]; centred d: [-0.2, 0.2, 0.0]; abs diff: [0.1, 0.1, 0.0]
    assert math.isclose(M.sibling_mae(mu, d), 0.2 / 3)
    assert M.sibling_mae(np.array([5.0, 5.0, 5.0]), d) == pytest.approx(np.mean(np.abs(d - d.mean())))


def test_kendall_tau_matches_scipy_without_threshold():
    rng = np.random.default_rng(1)
    for n in (3, 4, 7):
        mu = rng.normal(size=n)
        d = rng.normal(size=n)
        assert math.isclose(M.kendall_tau_b(mu, d, 0.0), kendalltau(mu, d, variant="b").statistic, abs_tol=1e-12)
    mu = np.array([1.0, 1.0, 2.0, 3.0])
    d = np.array([1.0, 2.0, 2.0, 3.0])
    assert math.isclose(M.kendall_tau_b(mu, d, 0.0), kendalltau(mu, d, variant="b").statistic, abs_tol=1e-12)


def test_kendall_tau_with_tie_threshold():
    mu = np.array([0.1, 0.2, 0.3])
    d = np.array([0.10, 0.11, 0.50])
    # pairs: (0,1) measured tie under 0.05 -> T; (0,2) concordant; (1,2) concordant
    expected = (2 - 0) / math.sqrt((2 + 0 + 1) * (2 + 0 + 0))
    assert math.isclose(M.kendall_tau_b(mu, d, 0.05), expected)
    assert math.isnan(M.kendall_tau_b(mu, np.array([0.1, 0.1, 0.1]), 0.0)), "all measured tied"
    assert math.isnan(M.kendall_tau_b(np.array([1.0, 1.0, 1.0]), d, 0.0)), "all predictions equal"


def test_top1_and_regret_with_ties():
    d = np.array([0.0, 0.01, 0.5, 0.2])
    mu = np.array([0.3, 0.1, 0.1, 0.4])  # units 1 and 2 share the minimum prediction
    assert M.top1(mu, d, 0.02) == 0.5, "one of the two tied minima is within tau of the best"
    assert M.top1(mu, d, 0.0) == 0.0
    assert math.isclose(M.regret_at_1(mu, d), (0.01 + 0.5) / 2 - 0.0)
    assert M.top1(np.array([0.5, 0.1, 0.2, 0.3]), d, 0.0) == 0.0
    assert M.top1(np.array([0.5, 0.1, 0.2, 0.3]), d, 0.02) == 1.0


def test_regret_at_k_rules():
    d = np.array([0.0, 0.1, 0.2, 0.3])
    assert math.isnan(M.regret_at_k(d, d, 4)), "skipped when n <= k"
    assert math.isnan(M.regret_at_k(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), 3))
    mu = np.array([0.4, 0.3, 0.2, 0.1])  # lowest three predictions are units 3, 2, 1 -> min d = 0.1
    assert math.isclose(M.regret_at_k(mu, d, 3), 0.1)
    # tie at the boundary: unit 0 strictly lowest, units 1, 2, 3 tied for the next two slots
    mu = np.array([0.1, 0.5, 0.5, 0.5])
    d = np.array([0.3, 0.0, 0.2, 0.4])
    # choose 2 of {1, 2, 3}: subsets {1,2}: min 0.0; {1,3}: 0.0; {2,3}: 0.2 -> expectation (0.0+0.0+0.2)/3 of min(0.3, .)
    expected = (0.0 + 0.0 + 0.2) / 3 - 0.0
    assert math.isclose(M.regret_at_k(mu, d, 3), expected)
    # all tied: expectation of min over a uniform 3-subset of 4
    mu = np.zeros(4)
    d = np.array([0.0, 0.1, 0.2, 0.3])
    # subsets of size 3 of 4: minima 0.0 (3 subsets), 0.1 (1 subset) -> 0.025
    assert math.isclose(M.regret_at_k(mu, d, 3), 0.025)


def test_set_metrics_for_chance_predictor():
    d = np.array([0.0, 0.05, 0.4])
    mu = np.zeros(3)
    m = M.set_metrics(mu, d, tau_tie=0.1)
    assert math.isclose(m["sibling_mae"], np.mean(np.abs(d - d.mean())))
    assert math.isnan(m["kendall_tau"])
    assert math.isclose(m["top1"], 2 / 3), "two of three within tau of the best"
    assert math.isclose(m["regret_at_1"], d.mean() - d.min())
    assert math.isnan(m["regret_at_k"])


def test_candidate_sets_and_ranking_per_parent():
    units = pd.DataFrame({
        "unit_id": list("abcdefg"),
        "parent": ["p1"] * 4 + ["p2"] * 3,
        "target_key": ["0|4"] * 3 + ["0|16"] + ["0|4"] * 3,
    })
    sets = M.candidate_sets(units)
    assert set(sets) == {("p1", "0|4"), ("p1", "0|16"), ("p2", "0|4")}
    frame = pd.DataFrame({
        "unit_id": list("abcdefg"), "parent": units["parent"],
        "pred": [0.1, 0.2, 0.3, 0.0, 0.3, 0.2, 0.1], "q10": 0.0, "q90": 1.0,
        "truth": [0.1, 0.2, 0.3, 0.0, 0.1, 0.2, 0.3], "available": [True] * 6 + [False],
    })
    series, counts = M.ranking_per_parent(frame, sets, {"p1": 0.0, "p2": 0.0})
    assert counts["n_sets"] == 1 and counts["n_sets_dropped"] == 2 and counts["n_sets_size2"] == 1
    assert series["kendall_tau"]["p1"] == 1.0 and "p2" not in series["kendall_tau"].index
    assert series["top1"]["p1"] == 1.0 and series["regret_at_1"]["p1"] == 0.0
    assert counts["n_sets_regret_k"] == 0


def test_error_metrics_and_skill():
    frame = pd.DataFrame({
        "unit_id": list("abcd"), "parent": ["p1", "p1", "p2", "p2"],
        "pred": [0.1, 0.2, 0.0, 0.0], "q10": [0.0, 0.0, -1.0, -1.0], "q90": [1.0, 1.0, 1.0, 1.0],
        "truth": [0.0, 0.4, 0.5, np.nan], "available": [True, True, True, True],
    })
    mae = M.mae_per_parent(frame)
    assert math.isclose(mae["p1"], 0.15) and math.isclose(mae["p2"], 0.5)
    rmse = M.rmse_per_parent(frame)
    assert math.isclose(rmse["p1"], math.sqrt((0.01 + 0.04) / 2))
    ref = frame.assign(pred=0.0)
    sk = M.skill_per_parent(frame, ref)
    assert math.isclose(sk["p1"], 1 - 0.15 / 0.2) and sk["p2"] == 0.0
    assert math.isclose(M.noise_ratio(0.01, 0.1), 0.1) and math.isnan(M.noise_ratio(0.01, 0.0))
    cov = M.coverage_per_parent(frame)
    assert cov["p1"] == 1.0 and cov["p2"] == 1.0
    assert math.isclose(M.width_per_parent(frame)["p2"], 2.0)


def test_bootstrap_fixed_seed_and_parent_minimum():
    values = pd.Series({f"p{i}": v for i, v in enumerate([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])})
    out = aggregate(values)
    arr = values.reindex(sorted(values.index)).to_numpy()
    idx = np.random.default_rng(0).integers(0, 6, size=(2000, 6))
    means = arr[idx].mean(axis=1)
    assert math.isclose(out["value"], 0.35) and out["n_parents"] == 6 and out["status"] == "ok"
    assert math.isclose(out["ci_low"], np.percentile(means, 2.5)) and math.isclose(out["ci_high"], np.percentile(means, 97.5))
    few = aggregate(values.iloc[:5])
    assert few["status"] == "too_few_parents" and math.isnan(few["ci_low"]) and math.isclose(few["value"], 0.3)
    assert aggregate(pd.Series(dtype=float))["status"] == "no_data"
    diff = paired_difference(values, values * 2)
    assert math.isclose(diff["value"], -0.35) and diff["n_parents"] == 6


def test_effect_strata():
    assert M.effect_bin(0.0) == "[0, 0.05)" and M.effect_bin(-0.3) == "[0.2, 0.5)" and M.effect_bin(7) == "[1, inf)"
    assert M.top10_threshold(np.arange(1, 11, dtype=float)) == 10.0
    strata = M.effect_strata(pd.Series([0.01, 0.6, 2.0, np.nan]), 1.5)
    assert list(strata["effect_bin"]) == ["[0, 0.05)", "[0.5, 1)", "[1, inf)", ""]
    assert list(strata["top10"]) == [False, False, True, False]
