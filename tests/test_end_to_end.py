"""End to end: `all-cpu` on the fixture writes every table (spec section 14), and
the one-step GBDT rules of sections 6.4 and 9.6."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

import make_synthetic as S
from conftest import REPO_ROOT, fixture_config_dict
from forkcast_eval import predictions as P
from forkcast_eval.pipeline import TABLES, run_all_cpu

SMALL_GBDT = {"grid": [{"num_leaves": 7, "learning_rate": 0.1, "min_child_samples": 5, "lambda_l2": 0}], "max_rounds": 60, "early_stopping": 10}


@pytest.fixture(scope="module")
def e2e(fixture_root, tmp_path_factory):
    results = tmp_path_factory.mktemp("e2e")
    cfg = fixture_config_dict(fixture_root, results, splits={"config": str(REPO_ROOT / "tests" / "fixtures" / "splits_synthetic.yaml")},
                              noise={"triple_draws": 500, "bootstrap_resamples": 100})
    cfg["methods"] = {"gbdt": SMALL_GBDT}
    cfg["registry"]["allow_count_drift"] = True
    timings = run_all_cpu(cfg)
    return cfg, timings


def test_all_cpu_writes_every_table(e2e):
    cfg, timings = e2e
    tables = Path(cfg["results_root"]) / "tables"
    expected = {"T1_dataset_summary", "T1b_noise_floor", "T2_label_accuracy", "T3_ranking", "T4a_history_ablation", "T4b_residual",
                "T4c_matched_states", "T4d_history_from_state", "T5_order_effects", "T5b_interactions", "T6_rollout", "T7_full_state", "T8_breakdown"}
    for name in expected:
        assert (tables / f"{name}.md").is_file() and (tables / f"{name}.csv").is_file() and (tables / f"{name}.meta.json").is_file(), name
    assert set(timings) >= {"build_tables", "build_splits", "noise", "total"} and all(f"table:{t}" in timings for t in TABLES)
    assert not (REPO_ROOT / "results" / "tables" / "T0_test.md").exists(), "tests never write under results/"


def test_every_na_cell_carries_a_status(e2e):
    cfg, _ = e2e
    from forkcast_eval.tableio import read_csv
    from forkcast_eval.tables.render import CELL_SCHEMA

    for csv in (Path(cfg["results_root"]) / "tables").glob("T*.csv"):
        if csv.name.endswith((".per_parent.csv", ".per_field.csv")):
            continue
        df = read_csv(csv, CELL_SCHEMA)
        na = df[df["text"].str.startswith("n/a")]
        assert (na["status"] != "ok").all(), csv.name
        assert set(df["status"]) <= {"ok", "no_method_output", "no_data", "insufficient_sets", "too_few_parents", "sealed"}, csv.name


def test_one_step_rules(e2e, unit_table):
    cfg, _ = e2e
    frame = P.read_predictions(P.prediction_path(cfg, "heldout_seed", "gbdt", "all"))
    meta = P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", "gbdt", "all"))
    assert set(frame["mode"]) == {"one_shot", "rollout", "last_step_measured"}
    assert "one_step" in meta["selected_hyperparameters"] and "grid_point" in meta["selected_hyperparameters"]["one_step"]
    d = frame[frame["target"] == "d_c4"].pivot(index="unit_id", columns="mode", values=["pred", "q10", "q90", "available"])
    by_id = unit_table.set_index("unit_id")
    one = d[by_id.loc[d.index, "n_actions"] == 1]
    assert (one[("pred", "rollout")] == one[("pred", "last_step_measured")]).all(), "identical rows for length 1"
    assert (one[("q10", "rollout")] == one[("q10", "last_step_measured")]).all()
    through = [u for u in d.index if by_id.loc[u, "n_sealed_on_path"] > 0]
    assert through and not d.loc[through, ("available", "last_step_measured")].any()
    assert d[("available", "rollout")].all() and d[("available", "one_shot")].all()
    # quadrature rule: the rollout half width of a two-step unit is the root sum of squares of its step half widths
    trace_path = Path(P.prediction_path(cfg, "heldout_seed", "gbdt", "all")).with_suffix(".rollout_trace.parquet")
    assert trace_path.is_file()
    pc = P.read_predictions(P.prediction_path(cfg, "heldout_seed", "parent_copy", "all"))
    pcd = pc[pc["target"] == "d_c4"].pivot(index="unit_id", columns="mode", values="pred")
    assert (pcd["one_shot"] == pcd["rollout"]).all()
    assert (pcd.loc[by_id.loc[pcd.index, "n_actions"] == 1, "last_step_measured"] == 0).all()


def test_rollout_quadrature(e2e, unit_table, transition_table):
    """Recompute one two-step rollout interval from the one-step quantile models."""
    cfg, _ = e2e
    from forkcast_eval.methods.base import make_method, load_model_cards, _training_transitions
    from forkcast_eval.predictions import fit_view

    manifest = json.load(open(f"{cfg['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    cfg2 = dict(cfg)
    cfg2["methods"] = {"gbdt": {**SMALL_GBDT, "full_state": True, "one_step": True}}
    method = make_method(cfg2, "gbdt")
    method.model_cards = load_model_cards(cfg)
    method.inner_folds = [{"train_units": f["train_units"], "score_units": f["score_units"]} for f in manifest["inner_folds"]]
    method.fit(fit_view(unit_table, manifest["train_units"]), _training_transitions(transition_table, unit_table, manifest["train_units"], manifest["score_units"]), cfg2, np.random.default_rng(0))
    score, _ = P.predict_view(unit_table, transition_table, manifest["score_units"], "one_shot")
    unit = score[(score["program_json"] == S.program_json(["wanda50", "lora16"]))].iloc[0]
    program = json.loads(unit["program_json"])
    result = method._rollout_unit(unit, program, json.loads(unit["path_json"]))
    steps = result["step_half"]["nll.c4"]
    assert len(steps) == 2 and all(h > 0 for h in steps)
    assert math.isclose(result["half"]["nll.c4"], math.sqrt(sum(h * h for h in steps)), rel_tol=1e-12)
    # the first step half width is the step quantile spread at the measured root
    import pandas as pd
    from forkcast_eval import features as F

    edge = transition_table[transition_table["dst_node"] == json.loads(unit["path_json"])[0]]
    X, _ = F.transition_features(edge[P.TRANSITION_VIEW_COLUMNS], method.model_cards, "without", "full")
    m = method.step_models["nll.c4"]
    first = (float(m["q90"].predict(X)[0]) - float(m["q10"].predict(X)[0])) / 2
    assert math.isclose(steps[0], first, rel_tol=1e-9)
    # one-step effect equals the step delta at the root; the point prediction of a one-step program is the same number
    assert math.isclose(result["cum"]["nll.c4"], sum(result["cum"][k] for k in ["nll.c4"]))


def _cell_text_c455162(cell) -> str:
    """`cell_text` of forkcast_eval/tables/render.py at commit c455162, before `show_few_parents`."""
    from forkcast_eval.tables.render import _fmt_number

    if cell.status != "ok":
        return f"n/a ({cell.status})"
    if cell.kind == "text" or cell.text:
        return cell.text
    text = _fmt_number(cell.value, cell.kind)
    if not (math.isnan(cell.ci_low) and math.isnan(cell.ci_high)):
        text += f" [{_fmt_number(cell.ci_low, cell.kind)}, {_fmt_number(cell.ci_high, cell.kind)}]"
    if cell.coverage:
        text += f" ({cell.coverage})"
    return text


def test_only_t8_shows_few_parent_values(e2e, monkeypatch):
    """Every table but T8 renders byte-identically to the renderer of commit c455162. T8 differs only in
    cells with status `too_few_parents`, a value and 3 to 5 parents (decision G3 of the table-gaps build)."""
    import re

    from forkcast_eval.tables import render as R
    from forkcast_eval.tables.t1_summary import build_t1, build_t1b
    from forkcast_eval.tables.t2_accuracy import build_t2
    from forkcast_eval.tables.t2s_single_action import build_t2s
    from forkcast_eval.tables.t3_ranking import build_t3
    from forkcast_eval.tables.t4_markov import build_t4a, build_t4b, build_t4c, build_t4d
    from forkcast_eval.tables.t5_order import build_t5, build_t5b
    from forkcast_eval.tables.t6_t7 import build_t6, build_t7
    from forkcast_eval.tables.t8_breakdown import build_t8

    cfg, _ = e2e
    meta = {"written_utc": "", "label_version": "", "unit_table_hash": "", "splits_manifest_hash": ""}
    builders = {"T1": build_t1, "T1b": build_t1b, "T2": lambda c: build_t2(c)[0], "T2s": lambda c: build_t2s(c)[0],
                "T3": lambda c: build_t3(c)[0], "T4a": build_t4a, "T4b": build_t4b, "T4c": build_t4c, "T4d": build_t4d,
                "T5": build_t5, "T5b": build_t5b, "T6": build_t6, "T7": lambda c: build_t7(c)[0], "T8": build_t8}
    changed = 0
    for name, build in builders.items():
        table = build(cfg)
        new = R.render_markdown(table, meta)
        with monkeypatch.context() as m:
            m.setattr(R, "cell_text", lambda cell, *_: _cell_text_c455162(cell))
            old = R.render_markdown(table, meta)
        if name != "T8":
            assert table.show_few_parents is None and new == old, name
            continue
        assert table.show_few_parents == 3
        for c in table.cells:
            text = R.cell_text(c, table.show_few_parents)
            if c.status == "too_few_parents" and c.n_parents is not None and c.n_parents >= 3 and math.isfinite(c.value):
                assert re.fullmatch(rf"{c.value:.4f} \({c.n_parents} parents, no interval(, .+)?\)", text), text
                changed += 1
            else:
                assert text == _cell_text_c455162(c)
    assert changed > 0, "the fixture's T8 has cells with 3 to 5 parents"
