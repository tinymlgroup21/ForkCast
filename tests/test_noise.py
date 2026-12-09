"""Noise floor tests (spec sections 5 and 14, noise area)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import make_synthetic as S
from conftest import REPO_ROOT, fixture_config_dict
from forkcast_eval import noise as N
from forkcast_eval.tables_build import write_build_outputs

SPLITS_YAML = REPO_ROOT / "tests" / "fixtures" / "splits_synthetic.yaml"


@pytest.fixture(scope="module")
def noise_env(fixture_root, tmp_path_factory, built, registry, loader):
    results = tmp_path_factory.mktemp("noise")
    cfg = fixture_config_dict(fixture_root, results, splits={"config": str(SPLITS_YAML)},
                              noise={"triple_draws": 2000, "bootstrap_resamples": 500})
    write_build_outputs(cfg, built)
    from forkcast_eval.splits import build_splits, write_splits

    write_splits(cfg, build_splits(cfg, built.unit_table), built.unit_table)
    summary = N.run_noise(cfg, registry, loader)
    return cfg, summary


@pytest.fixture(scope="module")
def pairs(noise_env):
    cfg, _ = noise_env
    from forkcast_eval.tableio import read_csv

    return read_csv(f"{cfg['results_root']}/noise/replicate_pairs.csv", N.PAIR_SCHEMA)


def test_pairs_exclude_twins_of_sealed_nodes(pairs, built, registry):
    counts = built.report["counts"]
    assert len(pairs) == counts["folders_replicate"] - counts["sealed_replicate_twins"]
    assert not any(registry.is_sealed_node(n) for n in pairs["node_id"])
    assert set(pairs["parent"]) == {p["id"] for p in S.parent_records() if S.parent_seed(p["id"]) == 1}
    assert pairs["is_endpoint"].sum() < len(pairs), "internal nodes have replicates too"


def test_deltas_match_generator(pairs):
    for _, row in pairs.iterrows():
        keys = None
        for cand in [k for k in S.ANCHORS] + [k for k, _ in S.EXTRAS] + [k for k, _ in S.SET_EXTRAS]:
            for i in range(len(cand)):
                if S.program_json(cand[: i + 1]) == row["prefix_json"]:
                    keys = cand[: i + 1]
        assert keys is not None
        for t in S.TEXT_SETS:
            expected = S.replicate_effect(row["parent"], keys, t) - S.effect(row["parent"], keys, t)
            assert math.isclose(row[f"delta_{t}"], expected, abs_tol=1e-9)
            assert math.isclose(abs(row[f"delta_{t}"]), S.TEXT_SET_TRANSFORM[t][0] * S.REPLICATE_DELTA, abs_tol=1e-9)


def test_nf_statistics_hand_computed(noise_env, pairs):
    cfg, summary = noise_env
    floor = N.read_noise_floor(cfg)
    all_c4 = floor[(floor["text_set"] == "c4") & (floor["stratum_type"] == "all")].iloc[0]
    d = S.REPLICATE_DELTA
    assert all_c4["n_pairs"] == len(pairs) and all_c4["n_parents"] == 4
    assert math.isclose(all_c4["nf_mae"], d, abs_tol=1e-9)
    assert math.isclose(all_c4["nf_mae_pooled"], d, abs_tol=1e-9)
    assert math.isclose(all_c4["nf_median"], d, abs_tol=1e-9)
    assert math.isclose(all_c4["nf_sd"], d / math.sqrt(2), abs_tol=1e-9)
    wt = floor[(floor["text_set"] == "wikitext") & (floor["stratum_type"] == "all")].iloc[0]
    assert math.isclose(wt["nf_mae"], 1.2 * d, abs_tol=1e-9)
    by_op = floor[(floor["text_set"] == "c4") & (floor["stratum_type"] == "last_op")]
    assert set(by_op["stratum"]) == {"prune", "quant", "train"}
    assert int(by_op["n_pairs"].sum()) == len(pairs)
    deciles = floor[(floor["text_set"] == "c4") & (floor["stratum_type"] == "effect_decile")]
    assert len(deciles) == 10 and int(deciles["n_pairs"].sum()) == len(pairs)
    a3 = summary["appendix_a3"]
    assert a3["pairs"] == len(pairs) and math.isclose(a3["pooled_mean"], d, abs_tol=1e-9)


def test_nf_stats_direct():
    delta = pd.Series([0.1, -0.3, 0.2, 0.0])
    parent = pd.Series(["a", "a", "b", "b"])
    s = N.nf_stats(delta, parent)
    assert s["n_pairs"] == 4 and s["n_parents"] == 2
    assert math.isclose(s["nf_mae"], (0.2 + 0.1) / 2)
    assert math.isclose(s["nf_mae_pooled"], 0.15)
    assert math.isclose(s["nf_median"], 0.15)
    assert math.isclose(s["nf_sd"], math.sqrt((0.01 + 0.09 + 0.04 + 0.0) / 4 / 2))


def test_tau_tie_rows_and_fallback(noise_env, unit_table):
    cfg, summary = noise_env
    tau = N.read_tau_tie(cfg)
    parents = sorted(unit_table["parent"].unique())
    assert len(tau) == len(parents) * 4
    assert set(zip(tau["parent"], tau["text_set"])) == {(p, t) for p in parents for t in S.TEXT_SETS}
    c4 = tau[tau["text_set"] == "c4"].set_index("parent")
    for p in parents:
        if p == S.OTHER_PARENT:
            assert c4.loc[p, "stratum_used"] == "global", "no pairs in the 135m/final stratum: global fallback"
            assert c4.loc[p, "n_pairs"] == summary["n_pairs"]
        else:
            size, stage = S.parent_size(p), S.parent_stage(p)
            assert c4.loc[p, "stratum_used"] == f"size_stage:{size}/{stage}"
            assert c4.loc[p, "n_pairs"] >= 10
        assert math.isclose(c4.loc[p, "tau_tie"], S.REPLICATE_DELTA, abs_tol=1e-9)
        assert c4.loc[p, "tau_tie_low"] <= c4.loc[p, "tau_tie"] <= c4.loc[p, "tau_tie_high"]
        assert math.isclose(c4.loc[p, "tau_90"], S.REPLICATE_DELTA, abs_tol=1e-9)
        assert math.isclose(c4.loc[p, "nf_sd"], S.REPLICATE_DELTA / math.sqrt(2), abs_tol=1e-9)
        assert c4.loc[p, "tau_90_triple"] > 0
    seed2 = [p for p in parents if S.parent_seed(p) == 2]
    assert (c4.loc[seed2, "stratum_used"].str.startswith("size_stage")).all(), "seed-2 parents take the seed-1 stratum"


def test_tau_tie_proxy_and_small_stratum(noise_env, pairs, unit_table):
    cfg, _ = noise_env
    ncfg = N.noise_config(dict(cfg, noise={"min_pairs_stratum": 1000, "bootstrap_resamples": 50, "triple_draws": 100,
                                            "tau_tie_proxy": {S.OTHER_PARENT: S.SET_PARENT}}))
    tau = N.tau_tie_table(pairs, unit_table, ncfg)
    c4 = tau[tau["text_set"] == "c4"].set_index("parent")
    assert (c4.loc[[p for p in c4.index if p != S.OTHER_PARENT], "stratum_used"] == "global").all()
    assert c4.loc[S.OTHER_PARENT, "stratum_used"] == f"proxy:{S.SET_PARENT};global"


def test_split_noise_floor(noise_env):
    cfg, _ = noise_env
    tau = N.read_tau_tie(cfg)
    floor = N.split_noise_floor(tau, [S.SET_PARENT, S.OTHER_PARENT], "c4")
    assert floor["n_parents"] == 2 and math.isclose(floor["value"], S.REPLICATE_DELTA, abs_tol=1e-9)
    assert N.split_noise_floor(tau, ["nobody"], "c4")["n_parents"] == 0


def test_field_noise(noise_env, pairs):
    cfg, _ = noise_env
    fields = N.read_field_noise(cfg)
    assert len(fields) == 80 + 4 + 6
    assert set(fields["group"]) == {"quality", "weights", "activations", "gradients", "sparsity", "nll", "downstream"}
    nll = fields[fields["field"] == "nll.c4"].iloc[0]
    assert nll["n_pairs"] == len(pairs) and math.isclose(nll["sigma"], S.REPLICATE_DELTA / math.sqrt(2), abs_tol=1e-9)
    acc = fields[fields["field"] == "acc.piqa"].iloc[0]
    assert acc["n_pairs"] == int(pairs["has_acc_both"].sum()) < len(pairs)
    small = N.field_noise(pairs.head(5), 20)
    assert not small["available"].any() and small["sigma"].isna().all()


def test_seed_spread_needs_three_seeds(noise_env, unit_table):
    cfg, summary = noise_env
    assert summary["seed_spread"]["n_groups"] == 0, "the fixture has two seeds"
    spread = N.seed_spread(unit_table, S.FAMILY, 2)
    assert len(spread) > 0
    row = spread.iloc[0]
    g = unit_table[(unit_table["program_json"] == row["program_json"]) & (unit_table["size_label"] == row["size_label"]) & (unit_table["stage"] == row["stage"]) & unit_table["labelled"]]
    assert math.isclose(row["sd_d_c4"], g.groupby("seed")["d_c4"].mean().std(ddof=1))


def test_noise_outputs_deterministic(noise_env, registry, loader):
    cfg, summary = noise_env
    before = (REPO_ROOT / "nothing").exists()
    assert not before
    tau1 = N.read_tau_tie(cfg).copy()
    N.run_noise(cfg, registry, loader)
    pd.testing.assert_frame_equal(N.read_tau_tie(cfg), tau1)


def test_replicate_pairs_read_only_through_noise():
    import re

    offenders = []
    for path in (REPO_ROOT / "forkcast_eval").rglob("*.py"):
        if path.name in ("noise.py", "loader.py"):
            continue
        if re.search(r"\.replicate\(", path.read_text()):
            offenders.append(str(path))
    assert offenders == []
