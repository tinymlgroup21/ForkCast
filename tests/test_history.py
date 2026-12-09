"""History field tests (spec section 3.4)."""

from __future__ import annotations

import math

import pytest

import make_synthetic as S
from conftest import REPO_ROOT
from forkcast_eval import history as H
from forkcast_eval.config import load_config


def test_lr_integral_constants_match_the_recorded_values():
    assert math.isclose(H.lr_integral_constant(1), 0.50195, abs_tol=5e-6)
    assert math.isclose(H.lr_integral_constant(0.5), 0.50391, abs_tol=5e-6)
    # The schedule gives sum = steps / 2 + 1 / 2 for every budget.
    for budget in (0.5, 1, 2):
        steps = 256 * budget
        assert math.isclose(H.lr_integral_constant(budget), 0.5 + 0.5 / steps, rel_tol=1e-12)


def test_sparsity_helpers():
    assert H.sparsity_num("2:4") == 0.5 and H.is_nm("2:4")
    assert H.sparsity_num(0.3) == 0.3 and not H.is_nm(0.3)
    assert H.sparsity_label(0.5) == "0.5" and H.sparsity_label("2:4") == "2:4" and H.sparsity_label(None) == "0"
    assert math.isnan(H.sparsity_num(None))
    assert H.stage_step("step4000") == 4000 and H.stage_step("final") is None


def test_program_history_sums_training_actions():
    eta0 = 1.0e-3
    program = [S.ACTIONS["wanda50"], S.ACTIONS["lora16"], S.ACTIONS["gptq4"]]
    h = H.program_history(program, eta0)
    assert h["h.steps_since_parent"] == 256
    assert h["h.tokens_since_parent"] == 256 * 524288
    assert math.isclose(h["h.lr_integral_since_parent"], H.lr_integral_constant(1) * eta0 * 256)
    assert h["h.has_mask"] and h["h.has_quant"]
    assert h["h.cur_sparsity"] == "0.5" and h["h.cur_bits"] == 4
    ft = H.program_history([S.ACTIONS["ft01"]], eta0)
    assert math.isclose(ft["h.lr_integral_since_parent"], H.lr_integral_constant(1) * eta0 * 0.1 * 256)
    empty = H.program_history([S.ACTIONS["rtn4"]], eta0)
    assert empty["h.steps_since_parent"] == 0 and empty["h.cur_bits"] == 4 and empty["h.cur_sparsity"] == "0"


def test_pythia_values_from_default_config():
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    expected_lr = {4000: 9.99e-4, 16000: 9.77e-4, 64000: 6.32e-4, 100000: 2.90e-4, 120000: 1.57e-4, 143000: 1.00e-4}
    expected_tokens = {4000: 8.39e9, 16000: 3.36e10, 64000: 1.34e11, 100000: 2.10e11, 120000: 2.52e11, 143000: 3.00e11}
    for step, lr in expected_lr.items():
        parent = {"id": f"pythia-70m-seed1@step{step}", "family": "pythia", "params": 7.0e7, "stage": f"step{step}", "stage_frac": step / 143000}
        h = H.parent_history(parent, config)
        assert math.isclose(h["h.current_lr"], lr, rel_tol=5e-3), (step, h["h.current_lr"])
        assert math.isclose(h["h.tokens_seen"], expected_tokens[step], rel_tol=5e-3)
        assert h["h.tokens_seen_source"] == "derived"
        assert h["h.eta0"] == 1.0e-3 and h["h.eta0_source"] == "published"
    big = dict(parent, params=4.05e8)
    assert math.isclose(H.parent_history(big, config)["h.current_lr"], 0.3 * 1.00e-4, rel_tol=5e-3)
    final = {"id": "SmolLM2-135M@main", "family": "smollm2", "params": 1.35e8, "stage": "final", "stage_frac": None}
    h = H.parent_history(final, config)
    assert math.isnan(h["h.tokens_seen"]) and h["h.tokens_seen_source"] == "unavailable"
    assert math.isnan(h["h.current_lr"]) and h["h.eta0"] == 3.0e-3
    config["history"]["published_totals"] = True
    h = H.parent_history(final, config)
    assert h["h.tokens_seen"] == 2.0e12 and h["h.tokens_seen_source"] == "published_total"


def test_v3_eta0_rules_with_stages():
    config = load_config(REPO_ROOT / "configs" / "v3.yaml")
    stage1 = {"id": "x", "family": "olmo2", "params": 1.48e9, "stage": "stage1", "stage_frac": None}
    final = dict(stage1, stage="final")
    assert H.eta0_for_parent(stage1, config) == (4.0e-4, "published")
    assert H.eta0_for_parent(final, config) == (7.4487e-5, "published")
    big = {"id": "y", "family": "olmo3", "params": 7.3e9, "stage": "stage2", "stage_frac": None}
    assert H.eta0_for_parent(big, config)[0] == 2.074e-4
    opt = {"id": "z", "family": "opt", "params": 3.5e8, "stage": "final", "stage_frac": None}
    assert H.eta0_for_parent(opt, config) == (3.0e-4, "published")
    unknown = {"id": "u", "family": "llama3", "params": 8.03e9, "stage": "final", "stage_frac": None}
    eta0, source = H.eta0_for_parent(unknown, config)
    assert math.isnan(eta0) and source == "unavailable"
    assert config["labels"]["version"] == "v3" and config["results_root"].endswith("results/v3")


def test_fakeia_values_in_the_unit_table(unit_table):
    parent = "fakeia-20m-seed2@step100"
    rows = unit_table[unit_table["parent"] == parent]
    assert (rows["h.tokens_seen"] == 100 * S.SCHEDULE["tokens_per_step"]).all()
    expected = H.schedule_lr(S.ETA0["20m"], 100, S.SCHEDULE["total_steps"], S.SCHEDULE["warmup_steps"], S.SCHEDULE["min_lr_ratio"])
    assert (rows["h.current_lr"] == expected).all()
    assert (rows["h.eta0"] == S.ETA0["20m"]).all() and (rows["h.eta0_source"] == "published").all()
    other = unit_table[unit_table["parent"] == S.OTHER_PARENT]
    assert other["h.tokens_seen"].isna().all() and (other["h.tokens_seen_source"] == "unavailable").all()
    assert other["h.current_lr"].isna().all() and (other["h.eta0"] == S.ETA0["135m"]).all()
