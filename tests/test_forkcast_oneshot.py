"""The ForkCast one-shot variants on the synthetic fixture with the stub backend of
tests/test_forkcast.py (one-shot build prompt section 4). No model is loaded.
Every test that writes prediction files works in its own copy of the fixture
results folder, so that no test reads another test's files."""

from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import make_synthetic as S
from conftest import REPO_ROOT
from forkcast_eval import predictions as P
from forkcast_eval.methods import forkcast as FC
from forkcast_eval.methods import forkcast_text as T
from forkcast_eval.methods.base import MethodError, _training_transitions, load_model_cards, make_method, run_method
from test_forkcast import SPREAD, StubBackend, _keys

FIXTURES = REPO_ROOT / "tests" / "fixtures"
EFFECTS, FULL = "forkcast:effects:oneshot", "forkcast:oneshot"
GOLDEN_PARENT = "fakeia-10m-seed1@step100"
GOLDEN_UNIT = S.node_id(GOLDEN_PARENT, ["sgpt50", "lora16", "gptq4"])
SPARSITY_TARGETS = [f"state.{f}" for f in T.SPARSITY_FIELDS]


def _isolated(pipeline: dict, tmp: Path) -> dict:
    root = tmp / "results"
    shutil.copytree(pipeline["results_root"], root, ignore=shutil.ignore_patterns("predictions", "models"))
    return dict(pipeline, results_root=str(root))


def _run(cfg: dict, methods: list[str], stub: StubBackend, overrides: dict | None = None) -> dict:
    cfg = dict(cfg)
    cfg["methods"] = {"forkcast": dict(overrides or {})}
    mp = pytest.MonkeyPatch()
    mp.setattr(FC, "ModelBackend", lambda c: stub)
    try:
        for method in methods:
            run_method(cfg, method, "heldout_seed", "all")
    finally:
        mp.undo()
    return cfg


def _manifest(cfg: dict) -> dict:
    return json.load(open(f"{cfg['results_root']}/data/splits.json"))["heldout_seed"]["all"]


def _frame(cfg: dict, method: str) -> pd.DataFrame:
    return P.read_predictions(P.prediction_path(cfg, "heldout_seed", method, "all"))


def _meta(cfg: dict, method: str) -> dict:
    return P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", method, "all"))


def _cards(pipeline: dict) -> dict:
    m = make_method(pipeline, FULL)
    m.model_cards = load_model_cards(pipeline)
    return m._cards()


@pytest.fixture(scope="module")
def oneshot_runs(pipeline, tmp_path_factory):
    """parent_copy and both one-shot variants on heldout_seed with the measured stub."""
    stub = StubBackend("measured")
    cfg = _run(_isolated(pipeline, tmp_path_factory.mktemp("oneshot")), ["parent_copy", EFFECTS, FULL], stub, {"samples": 5, "inner_eval_units": 6})
    return cfg, stub


# -- names ------------------------------------------------------------------------------

def test_names_and_refusals(pipeline):
    a = make_method(pipeline, EFFECTS)
    assert a.oneshot and a.effects_only and a.modes == ["one_shot"] and a.fields == T.EFFECT_CHANGE_FIELDS and a.targets == list(P.EFFECT_TARGETS)
    b = make_method(pipeline, FULL)
    assert b.oneshot and not b.effects_only and b.modes == ["one_shot"] and len(b.fields) == 82 and len(b.targets) == 94
    assert make_method(pipeline, "forkcast:effects").modes == ["one_shot", "rollout", "last_step_measured"], "the stepwise modes stay"
    with pytest.raises(MethodError, match="forkcast:effects:oneshot"):
        make_method(pipeline, "forkcast:oneshot:effects")
    for name in ("forkcast:with_history:oneshot", "forkcast:greedy:oneshot", "forkcast:fullft:oneshot", "forkcast:oneshot:with_history"):
        with pytest.raises(MethodError, match="effects only"):
            make_method(pipeline, name)
    with pytest.raises(MethodError, match="History"):
        make_method({**pipeline, "methods": {"forkcast": {"history_mode": "with"}}}, FULL)
    with pytest.raises(MethodError, match="effects"):
        make_method({**pipeline, "methods": {"forkcast": {"prompt_format": "team"}}}, FULL)
    with pytest.raises(MethodError, match="oneshot_quantized_state"):
        make_method({**pipeline, "methods": {"forkcast": {"oneshot_quantized_state": "zero"}}}, FULL)


# -- encoding -----------------------------------------------------------------------------

def test_golden_program_prompt_and_change(unit_table):
    sys.path.insert(0, str(FIXTURES))
    try:
        import make_golden_forkcast as G
    finally:
        sys.path.pop(0)
    texts = G.golden_texts()
    for name in ("golden_forkcast_oneshot_program.txt", "golden_forkcast_oneshot_prompt.txt", "golden_forkcast_oneshot_change.txt"):
        golden = FIXTURES / name
        assert golden.is_file(), f"run tests/fixtures/make_golden_forkcast.py to create {name}"
        assert texts[name] == golden.read_text(), name
    program = texts["golden_forkcast_oneshot_program.txt"]
    assert program.startswith("Program\nStep 1: prune with sparsegpt to 50% unstructured\nMethods: SparseGPT prunes ")
    assert "\nStep 2: recover with LoRA rank 16 for 1 B\nStep 3: quantize weights with gptq to 4-bit, group 128, act-order\nMethods: GPTQ " in program
    assert program.count("\n") == 6 and program.endswith(".\n")
    prompt = texts["golden_forkcast_oneshot_prompt.txt"]
    assert T.SYSTEM_ONESHOT != T.SYSTEM
    assert prompt == f"System: {T.SYSTEM_ONESHOT}\n\n{texts['golden_forkcast_record.txt']}\n{program}\nChange\n", "the stepwise root record, unchanged (O3)"
    change = texts["golden_forkcast_oneshot_change.txt"].split("\n")
    stepwise = texts["golden_forkcast_change.txt"].split("\n")
    assert [line.split("=")[0] for line in change] == [line.split("=")[0] for line in stepwise] == list(T.FULL_CHANGE_FIELDS)
    u = unit_table.set_index("unit_id").loc[GOLDEN_UNIT]
    for t, line in zip(S.TEXT_SETS, change[:4]):
        assert line == f"nll_{t}={u[f'd_{t}']:+.3f}", "the NLL change is d from the root"
    assert change[4:10] == stepwise[4:10], "an accuracy change is from the root in both: the endpoint's equals the last step's"
    assert all(line.endswith("=unavailable") for line in change[10:]), "a quantized endpoint has no state (O5)"
    assert all(not line.endswith("=unavailable") for line in stepwise[10:]), "the fixture measures it, so the stepwise target has it"


def test_one_action_reads_as_the_stepwise_first_step(pipeline, unit_table, transition_table):
    """A one-action unit: the one-shot prompt is the stepwise prompt of its only step
    with the one-shot system sentence, `Program` for `Action` and the step number.
    Its target equals the stepwise target of that step, except the state fields of a
    quantized endpoint (O5)."""
    cards = _cards(pipeline)
    for _, unit in unit_table[unit_table["n_actions"] == 1].iterrows():
        action = json.loads(unit["program_json"])[0]
        record = T.record_from_root(unit, cards[unit["parent"]])
        expected = T.prompt_text(record, action).replace(T.SYSTEM, T.SYSTEM_ONESHOT, 1).replace("\nAction\n", "\nProgram\nStep 1: ", 1)
        assert T.oneshot_prompt_text(record, [action]) == expected, unit["unit_id"]
    manifest = _manifest(pipeline)
    train = P.fit_view(unit_table, manifest["train_units"])
    trans = _training_transitions(transition_table, unit_table, manifest["train_units"], manifest["score_units"])
    stepwise, oneshot = make_method(pipeline, "forkcast"), make_method(pipeline, FULL)
    stepwise.acc0 = stepwise._acc0_map(train)
    sw = {ex["name"]: ex for ex in stepwise.examples(stepwise._usable(trans), cards)}
    one = train[train["n_actions"] == 1]
    ops = set()
    for ex in oneshot.unit_examples(oneshot._usable_units(one), cards):
        u = one.set_index("unit_id").loc[ex["name"]]
        ops.add(json.loads(u["program_json"])[0]["op"])
        step = sw[ex["name"]]
        assert ex["prompt"] == step["prompt"].replace(T.SYSTEM, T.SYSTEM_ONESHOT, 1).replace("\nAction\n", "\nProgram\nStep 1: ", 1)
        if u["h.has_quant"]:
            assert ex["target"].split("\n")[:10] == step["target"].split("\n")[:10]
        else:
            assert ex["target"] == step["target"], ex["name"]
    assert {"prune", "quant"} <= ops and len(ops) >= 3, "every kind of action is checked"


def test_team_format_is_the_team_one_shot_prompt(pipeline, unit_table):
    """O10: with prompt_format team the example is the team's prompt() on the root and
    the whole program, and the team's target() of the four effects."""
    cfg = {**pipeline, "methods": {"forkcast": {"prompt_format": "team"}}}
    method = make_method(cfg, EFFECTS)
    method.model_cards = load_model_cards(pipeline)
    method._team = T.team_module(pipeline["repo_root"])
    team = method._team
    units = P.fit_view(unit_table, [GOLDEN_UNIT])
    ex = method.unit_examples(method._usable_units(units), method._cards())[0]
    u = units.iloc[0]
    row = {"root_model": {"family": "gpt_neox", "layers": 2, "width": 64, "heads": 4, "kv_heads": 4, "vocab": 1000},
           "root_state": {f: float(u[f"s0.{f}"]) for f in T.STATE_FIELDS}, "program": json.loads(u["program_json"])}
    parent = {"stage": "step100", "stage_frac": 0.5, "params": 10123456}
    asked = [("c4", "heldout_c4"), ("fwe", "heldout_fwe"), ("wiki", "wikitext_val"), ("w26", "heldout_wiki26")]
    assert ex["prompt"] == team.prompt(row, parent, asked=asked) + "\n"
    assert ("\nProgram: prune with sparsegpt to 50% unstructured then recover with LoRA rank 16 for 1 B then quantize weights with gptq "
            "to 4-bit, group 128, act-order.\nMethods: SparseGPT ") in ex["prompt"]
    vals = {"heldout_c4": u["d_c4"], "heldout_fwe": u["d_fwe"], "wikitext_val": u["d_wikitext"], "heldout_wiki26": u["d_wiki26"]}
    assert ex["target"] == team.target(vals, asked)


# -- stub runs ------------------------------------------------------------------------------

def test_files_and_sidecar(oneshot_runs, unit_table):
    cfg, stub = oneshot_runs
    manifest = _manifest(cfg)
    train_ids = set(manifest["train_units"])
    inner_train = set(manifest["inner_folds"][0]["train_units"]) & train_ids
    for method, n_targets, micro in ((EFFECTS, 4, 8), (FULL, 94, 2)):
        frame = _frame(cfg, method)
        P.validate_frame(frame, manifest["score_units"])
        assert set(frame["mode"]) == {"one_shot"} and len(frame) == len(manifest["score_units"]) * n_targets, "one_shot rows only (O8)"
        assert frame[frame["target"] == "d_c4"]["available"].all()
        meta = _meta(cfg, method)
        sel = meta["selected_hyperparameters"]
        assert sel["oneshot"] is True and sel["n_train_units"] == sel["n_train_examples"] == len(train_ids) and sel["n_train_units_skipped"] == 0
        assert set(sel["decisions_oneshot"]) == {f"O{i}" for i in range(1, 14)} and sel["decisions"].startswith("F1 to F14")
        assert sel["oneshot_quantized_state"] == "unavailable"
        assert all(sel[k] > 0 for k in ("prompt_tokens_mean", "prompt_tokens_max", "target_tokens_mean", "target_tokens_max"))
        assert sel["epochs_run"] == [1, 2, 3] and set(sel["inner"]["d_c4_mae_per_epoch"]) == {"1", "2", "3"} and sel["inner"]["n_eval_units"] == 6
        assert sel["inner"]["n_train_examples"] == len(inner_train), "the inner training uses the units of the first inner fold"
        assert sel["rates"]["gate_passed"] and sel["rates"]["prompts"] == len(manifest["score_units"]), "one prompt per score unit"
        assert "d_c4" in meta["residual_q10"], "the inner predictions give the residual percentiles"
        folder = f"models/{P.method_dirname(method)}/heldout_seed/all"
        spec = [s for s in stub.specs if Path(s["out_dir"]).as_posix().endswith(folder)][0]
        assert spec["micro_batch"] == micro and spec["global_batch"] == 64 and spec["lr"] == 1e-4 and spec["epochs"] == 3 and spec["max_len"] == 4096
        examples = [json.loads(line) for line in open(spec["examples_path"])]
        assert {e["name"] for e in examples} == train_ids and all(e["prompt"].startswith("System: " + T.SYSTEM_ONESHOT + "\n") for e in examples)
        assert not P.prediction_path(cfg, "heldout_seed", method, "all").with_suffix(".rollout_trace.parquet").exists()


def test_measured_stub_reproduces_the_endpoint_labels(oneshot_runs, unit_table):
    cfg, _ = oneshot_runs
    by_id = unit_table.set_index("unit_id")
    half = 0.8 * SPREAD
    for method in (EFFECTS, FULL):
        sub = _frame(cfg, method).set_index(["unit_id", "target"])
        lengths = set()
        for uid in sorted(set(sub.index.get_level_values(0))):
            u = by_id.loc[uid]
            lengths.add(int(u["n_actions"]))
            for t in S.TEXT_SETS:
                row = sub.loc[(uid, f"d_{t}")]
                assert math.isclose(row["pred"], u[f"d_{t}"], abs_tol=1e-8), (method, uid, t)
                assert math.isclose(row["q90"] - row["pred"], half, abs_tol=1e-9) and math.isclose(row["pred"] - row["q10"], half, abs_tol=1e-9), \
                    "no quadrature: the interval does not grow with the program length"
                if method == FULL:
                    assert math.isclose(sub.loc[(uid, f"nll.{t}")]["pred"], u[f"y_{t}"], abs_tol=1e-8)
            if method != FULL:
                continue
            for task in S.TASKS:
                if np.isfinite(u[f"acc_{task}"]):
                    assert math.isclose(sub.loc[(uid, f"acc.{task}")]["pred"], u[f"acc_{task}"], abs_tol=1e-8), (uid, task)
            if u["h.has_quant"]:
                assert not sub.loc[(uid, "state.probe_nll")]["available"], "no state at a quantized endpoint"
                continue
            for f in T.PREDICTED_STATE_FIELDS:
                assert math.isclose(sub.loc[(uid, f"state.{f}")]["pred"], u[f"sn.{f}"], abs_tol=1e-8), (uid, f)
            if u["h.has_mask"]:
                for f in T.SPARSITY_FIELDS:
                    row = sub.loc[(uid, f"state.{f}")]
                    expected = S.cur_sparsity(_keys(json.loads(u["program_json"]))) if f.endswith(".mean") else 0.0
                    assert row["pred"] == expected and row["q10"] == row["q90"] == row["pred"], "rule-filled"
        assert {1, 2, 3} <= lengths


def test_interval_is_the_sample_percentiles(pipeline, tmp_path, unit_table):
    """O7: q10 and q90 are the sample percentiles, not a symmetric half width."""
    offsets = [-1.0, 0.0, 0.0, 0.0, 3.0]
    cfg = _run(_isolated(pipeline, tmp_path), [EFFECTS], StubBackend("measured", offsets=offsets), {"samples": 5, "inner_eval_units": 4})
    lo, hi = (float(np.percentile(np.array(offsets) * SPREAD, q)) for q in (10, 90))
    assert lo < 0 < hi and not math.isclose(-lo, hi)
    d = _frame(cfg, EFFECTS)
    d = d[d["target"] == "d_c4"].set_index("unit_id")
    by_id = unit_table.set_index("unit_id")
    for uid, row in d.iterrows():
        assert math.isclose(row["pred"], by_id.loc[uid, "d_c4"], abs_tol=1e-8)
        assert math.isclose(row["q10"] - row["pred"], lo, abs_tol=1e-9) and math.isclose(row["q90"] - row["pred"], hi, abs_tol=1e-9)


def test_zero_stub_reproduces_parent_copy(pipeline, tmp_path, unit_table):
    cfg = _run(_isolated(pipeline, tmp_path), ["parent_copy", FULL], StubBackend("zero"), {"samples": 3, "inner_eval_units": 4})
    ours, pc = _frame(cfg, FULL), _frame(cfg, "parent_copy")
    pc = pc[pc["mode"] == "one_shot"][["unit_id", "target", "pred", "available"]]
    merged = ours.merge(pc, on=["unit_id", "target"], suffixes=("", "_pc"))
    assert len(merged) == len(ours)
    rule = merged["target"].isin(SPARSITY_TARGETS)
    cmp = merged[merged["available"] & merged["available_pc"] & ~rule]
    assert len(cmp) and np.allclose(cmp["pred"], cmp["pred_pc"], atol=1e-9)
    by_id = unit_table.set_index("unit_id")
    state = merged["target"].str.startswith("state.").to_numpy()
    quantized = by_id.loc[merged["unit_id"], "h.has_quant"].to_numpy(dtype=bool)
    assert merged.loc[~(state & quantized), "available"].all(), "every row is available except the state of a quantized endpoint"
    assert not merged.loc[state & quantized, "available"].any()
    assert (merged[merged["target"].isin(P.EFFECT_TARGETS)]["pred"] == 0).all()
    assert _meta(cfg, FULL)["selected_hyperparameters"]["epoch_kept"] == 1, "every epoch ties on the inner MAE, the first is kept"


def test_byte_identical_and_firewall(pipeline, tmp_path, unit_table, transition_table):
    """Two runs give the same bytes, and NaN in every label column of the score units
    changes nothing: the method reads only the frames of predict_view."""
    cfg = _isolated(pipeline, tmp_path)
    cfg["methods"] = {"forkcast": {"samples": 3, "inner_eval_units": 4}}
    manifest = json.load(open(f"{cfg['results_root']}/data/splits.json"))
    blanked = unit_table.copy()
    score = blanked["unit_id"].isin(manifest["heldout_seed"]["all"]["score_units"])
    for col in P.DROPPED_UNIT_COLUMNS:
        if blanked[col].dtype.kind == "f":
            blanked.loc[score, col] = np.nan
    mp = pytest.MonkeyPatch()
    mp.setattr(FC, "ModelBackend", lambda c: StubBackend("measured"))
    try:
        for method in (EFFECTS, FULL):
            path = P.prediction_path(cfg, "heldout_seed", method, "all")
            run_method(cfg, method, "heldout_seed", "all")
            first = path.read_bytes()
            run_method(cfg, method, "heldout_seed", "all")
            assert path.read_bytes() == first, method
            run_method(cfg, method, "heldout_seed", "all", units=blanked, transitions=transition_table, manifest=manifest)
            assert path.read_bytes() == first, method
    finally:
        mp.undo()


def test_length_check_smoke_and_dry_run(pipeline, tmp_path, unit_table, transition_table):
    cfg = _isolated(pipeline, tmp_path)
    manifest = _manifest(cfg)
    cards = load_model_cards(cfg)
    train = P.fit_view(unit_table, manifest["train_units"])
    trans = _training_transitions(transition_table, unit_table, manifest["train_units"], manifest["score_units"])
    method = make_method(cfg, FULL)
    method.model_cards, method.backend, method.inner_folds = cards, StubBackend("zero"), []
    method.split, method.fold = "heldout_seed", "all"
    method.fit(train, trans, cfg, np.random.default_rng(0))
    sel = method.selected_hyperparameters
    assert sel["prompt_tokens_max"] + sel["target_tokens_max"] <= 4096 and method.n_train == len(train)
    small = make_method({**cfg, "methods": {"forkcast": {"max_len": 50}}}, FULL)
    small.model_cards, small.backend, small.inner_folds = cards, StubBackend("zero"), []
    with pytest.raises(MethodError) as err:
        small.fit(train, trans, cfg, np.random.default_rng(0))
    assert "over max_len 50" in str(err.value) and any(u in str(err.value) for u in train["unit_id"]), "the refusal names the unit"

    stub = StubBackend("measured")
    _run(cfg, [EFFECTS], stub, {"smoke": True, "samples": 3})
    assert len(stub.specs) == 2 and all(s["max_steps"] == 20 for s in stub.specs)
    d = _frame(cfg, EFFECTS)
    d = d[d["target"] == "d_c4"]
    assert d["available"].sum() == 10 and len(d) == len(manifest["score_units"])
    meta = _meta(cfg, EFFECTS)
    assert meta["selected_hyperparameters"]["smoke"] and meta["selected_hyperparameters"]["epochs_run"] == [1]

    dry = dict(cfg, methods={"forkcast": {"dry_run": True}})
    run_method(dry, FULL, "heldout_seed", "all")
    frame = _frame(cfg, FULL)
    assert not frame["available"].any() and set(frame["mode"]) == {"one_shot"}
    meta = _meta(cfg, FULL)
    assert meta["notes"]["dry_run"] and meta["compute"] == "cpu"
    rows = [json.loads(line) for line in open(Path(cfg["results_root"]) / "models" / "forkcast__oneshot" / "heldout_seed" / "all" / "train_examples.jsonl")]
    assert len(rows) == meta["selected_hyperparameters"]["n_train_units"] == len(train)
    assert all(r["prompt"].endswith("\nChange\n") and r["target"].count("\n") == 81 for r in rows)


# -- tables -----------------------------------------------------------------------------------

def test_t6_and_t7_take_the_oneshot_files(pipeline, tmp_path):
    from forkcast_eval.tables.t6_t7 import build_t6, build_t7

    cfg = _run(_isolated(pipeline, tmp_path), ["parent_copy", "forkcast:effects", EFFECTS, FULL], StubBackend("measured"),
               {"samples": 5, "inner_eval_units": 6})
    t6 = build_t6(cfg)
    blocks = {c.block for c in t6.cells}
    assert "heldout_seed: forkcast:effects" in blocks
    for method in (EFFECTS, FULL):
        cells = [c for c in t6.cells if c.block == f"heldout_seed: {method}" and c.kind != "count"]
        status: dict[str, set[str]] = {}
        for c in cells:
            status.setdefault(c.column, set()).add(c.status)
        assert "no_method_output" not in status["One-shot"], method
        assert status["Rollout"] == status["Last step from measured state"] == {"no_method_output"}, method
        assert f"heldout_seed: cumulative state error, {method}" not in blocks, "a one-shot variant has no rollout trace"
    t7, per_field = build_t7(cfg)
    cols = {c.column for c in t7.cells}
    assert {"ForkCast one-shot error", "ForkCast one-shot skill versus copy"} <= cols and "forkcast:oneshot" in set(per_field["method"])
    nll = [c for c in t7.cells if c.row == "nll" and c.column == "ForkCast one-shot error"][0]
    assert nll.status == "ok" and nll.value < 1.0, "the measured stub reproduces the NLL labels"
    assert "ForkCast error" not in cols, "a method without a file has no column"


def test_team_format_oneshot_runs_end_to_end(pipeline, tmp_path, unit_table):
    """O10: forkcast:effects:oneshot with prompt_format team trains, parses the team's
    `c4=+0.540 ...` answers and writes a valid file. The measured stub reproduces d_c4."""
    cfg = _run(_isolated(pipeline, tmp_path), [EFFECTS], StubBackend("measured"), {"samples": 3, "inner_eval_units": 4, "prompt_format": "team"})
    frame = _frame(cfg, EFFECTS)
    P.validate_frame(frame, _manifest(cfg)["score_units"])
    d = frame[frame["target"] == "d_c4"].set_index("unit_id")
    assert d["available"].all()
    truth = unit_table.set_index("unit_id").loc[d.index, "d_c4"].to_numpy(dtype=float)
    assert np.allclose(d["pred"].to_numpy(dtype=float), truth, atol=1e-8)
    sel = _meta(cfg, EFFECTS)["selected_hyperparameters"]
    assert sel["prompt_format"] == "team" and sel["oneshot"] and sel["rates"]["parse_samples"] == 1.0
