"""ForkCast on the synthetic fixture with a stub backend (build prompt section 4).
No model is loaded: the stub counts tokens by words, "trains" by writing a log
and answers every prompt with change records built from a rule."""

from __future__ import annotations

import json
import math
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
from forkcast_eval.methods.base import METHOD_MODULES, MethodError, make_method, run_method
from forkcast_eval.methods.forkcast_train import batches, encode, lr_at, plan

FIXTURES = REPO_ROOT / "tests" / "fixtures"
ACTION_KEY = {json.dumps(a, sort_keys=True): k for k, a in S.ACTIONS.items()}
SPREAD = 0.01  # the stub's samples span value +- SPREAD, so every step half width is 0.8 * SPREAD


def _keys(actions: list[dict]) -> list[str]:
    return [ACTION_KEY[json.dumps(a, sort_keys=True)] for a in actions]


def measured_changes(parent: str, prefix: list[dict], action: dict) -> dict[str, float]:
    """The fixture generator's change of every field over one step."""
    before, after = _keys(prefix), _keys(prefix) + _keys([action])
    y0 = S.root_nll(parent)
    eff = lambda keys, t: S.effect(parent, keys, t) if keys else 0.0  # noqa: E731
    out = {f"nll_{t}": eff(after, t) - eff(before, t) for t in S.TEXT_SETS}
    y_before, y_after = y0["c4"] + eff(before, "c4"), y0["c4"] + eff(after, "c4")
    sb, sa = S.state_from_blocks(parent, before, y_before), S.state_from_blocks(parent, after, y_after)
    out.update({f: sa[f] - sb[f] for f in T.PREDICTED_STATE_FIELDS})
    # Accuracy changes are measured from the root (the last measured accuracies).
    d0, da = S.downstream(y0["c4"], 0.0), S.downstream(y_after, eff(after, "c4"))
    out.update({f"acc_{task}": da[task]["acc"] - d0[task]["acc"] for task in S.TASKS})
    return out


def measured_endpoint_changes(parent: str, program: list[dict]) -> dict[str, float]:
    """The fixture generator's change of every field from the root to the endpoint of
    `program`: the target of the one-shot variants."""
    keys = _keys(program)
    y0 = S.root_nll(parent)
    out = {f"nll_{t}": S.effect(parent, keys, t) for t in S.TEXT_SETS}
    y_end = y0["c4"] + S.effect(parent, keys, "c4")
    s0, sn = S.state_from_blocks(parent, [], y0["c4"]), S.state_from_blocks(parent, keys, y_end)
    out.update({f: sn[f] - s0[f] for f in T.PREDICTED_STATE_FIELDS})
    d0, dn = S.downstream(y0["c4"], 0.0), S.downstream(y_end, S.effect(parent, keys, "c4"))
    out.update({f"acc_{task}": dn[task]["acc"] - d0[task]["acc"] for task in S.TASKS})
    return out


class StubBackend(FC.Backend):
    """`offsets`, when given, replaces the symmetric sample offsets (in units of SPREAD)."""

    name = "stub"

    def __init__(self, rule: str = "measured", unavailable: set[str] | None = None, max_len_words: int | None = None,
                 offsets: list[float] | None = None):
        self.rule = rule
        self.unavailable = unavailable or set()
        self.offsets = offsets
        self.specs: list[dict] = []
        self.calls = 0

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def train(self, spec):
        self.specs.append(spec)
        epochs = 1 if spec.get("max_steps") else int(spec["epochs"])
        out = Path(spec["out_dir"])
        out.mkdir(parents=True, exist_ok=True)
        return {"n_examples": spec["n_examples"], "steps": epochs * 3, "gpu": "stub",
                "epochs": [{"epoch": k, "steps": 3 * k, "loss": 1.0 / k, "adapter": str(out / f"ep{k}")} for k in range(1, epochs + 1)]}

    def complete(self, prompts, contexts, adapter, n, temperature, top_p, top_k, max_tokens, seed):
        self.calls += 1
        out = []
        offsets = np.asarray(self.offsets, dtype=float) if self.offsets is not None else (np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1))
        for ctx in contexts:
            fields = ctx["fields"]
            if self.rule == "zero":
                values = {f: 0.0 for f in fields}
            elif ctx.get("oneshot"):
                values = measured_endpoint_changes(ctx["parent_id"], ctx["program"])
            else:
                values = measured_changes(ctx["parent_id"], ctx["prefix"], ctx["action"])
            samples = []
            for off in offsets:
                if ctx.get("format") == "team":
                    short = {field: s for s, _, field in T.TEAM_TARGETS}
                    text = " ".join(f"{short[f]}={values[f] + SPREAD * off:+.10f}" for f in fields)
                else:
                    lines = []
                    for f in fields:
                        if f in self.unavailable:
                            lines.append(f"{f}=unavailable")
                        else:
                            lines.append(f"{f}={values[f] + SPREAD * off:+.10f}")
                    text = "\n".join(lines)
                samples.append(FC.Sample(text, len(fields) * 8, True))
            out.append(samples)
        return out


@pytest.fixture(scope="module")
def stub_runs(pipeline):
    """parent_copy, forkcast:effects and forkcast (full) on heldout_seed with the measured stub."""
    cfg = dict(pipeline)
    cfg["methods"] = {"forkcast": {"samples": 5, "inner_eval_units": 6}}
    mp = pytest.MonkeyPatch()
    stub = StubBackend("measured")
    mp.setattr(FC, "ModelBackend", lambda c: stub)
    try:
        run_method(cfg, "parent_copy", "heldout_seed", "all")
        run_method(cfg, "forkcast:effects", "heldout_seed", "all")
        run_method(cfg, "forkcast", "heldout_seed", "all")
    finally:
        mp.undo()
    return cfg, stub


def _frame(cfg, method):
    return P.read_predictions(P.prediction_path(cfg, "heldout_seed", method, "all"))


# -- encoding -------------------------------------------------------------------------

def test_registered_and_variants(pipeline):
    assert METHOD_MODULES["forkcast"].endswith(":ForkCast")
    m = make_method(pipeline, "forkcast:effects")
    assert m.effects_only and m.fields == T.EFFECT_CHANGE_FIELDS and m.targets == list(P.EFFECT_TARGETS)
    full = make_method(pipeline, "forkcast")
    assert len(full.fields) == 82 and len(full.targets) == 94 and full.modes == ["one_shot", "rollout", "last_step_measured"]
    hist = make_method(pipeline, "forkcast:with_history")
    assert hist.history_mode == "with"
    greedy = make_method(pipeline, "forkcast:greedy:effects")
    assert greedy.cfg["samples"] == 1 and greedy.cfg["temperature"] == 0.0
    with pytest.raises(MethodError):
        make_method(pipeline, "forkcast:reduced")


def test_action_text_equals_the_team_words_and_method_text():
    sys.path.insert(0, str(REPO_ROOT / "code"))
    try:
        import wm.predictor as team
    finally:
        sys.path.pop(0)
    assert T.METHOD_TEXT == team.METHOD_TEXT
    for key, action in S.ACTIONS.items():
        text = T.action_text(action)
        assert text.split("\n")[1] == team.words(action), key
        if action["op"] in ("prune", "quant"):
            assert text.split("\n")[2] == "Methods: " + team.METHOD_TEXT[action["method"]]
        else:
            assert text.count("\n") == 2
    assert T.signed(0.54) == team.target({"x": 0.54}, [("x", "x")]).split("=")[1] == "+0.540"
    assert T.until_stop([5, 6, 2, 7], [2]) == team.until_stop([5, 6, 2, 7], [2]) == [5, 6]


def test_golden_record_prompt_and_change():
    sys.path.insert(0, str(FIXTURES))
    try:
        import make_golden_forkcast as G
    finally:
        sys.path.pop(0)
    texts = G.golden_texts()
    for name, text in texts.items():
        golden = FIXTURES / name
        assert golden.is_file(), f"run tests/fixtures/make_golden_forkcast.py to create {name}"
        assert text == golden.read_text(), name
    record = texts["golden_forkcast_record.txt"]
    assert record.startswith("Model card\nfamily: gpt_neox\nparams: 10123456\n") and "\nState\nprobe_nll: " in record
    assert record.count("\n") == (1 + 8) + (1 + 3) + (1 + 10) + (1 + 80) + 3  # four blocks with headers, three blank lines
    assert "\n\n\n" not in record
    prompt = texts["golden_forkcast_prompt.txt"]
    assert prompt.startswith("System: " + T.SYSTEM + "\n\n") and prompt.endswith("\nChange\n")
    assert "\nsparsity: 0.5\npattern: unstructured\nbits: 16\n" in prompt, "compression after prune then LoRA"
    assert "\nAction\nquantize weights with gptq to 4-bit, group 128, act-order\nMethods: GPTQ" in prompt
    assert "acc_arc_easy: 0.6\n" in prompt, "the record shows the last measured accuracies, the root's, for an internal source"
    assert "probe_nll: unavailable" not in prompt, "an internal source has a state"
    change = texts["golden_forkcast_change.txt"]
    lines = change.split("\n")
    assert len(lines) == 82 and all(line.startswith("nll_") and "=+" in line for line in lines[:4])
    # The accuracy change is from the root, so an endpoint after an internal node has one.
    assert all(line.startswith("acc_") and "=-0." in line for line in lines[4:10])
    # The fixture labels quantized nodes with a state too (spec section 10.2), so these lines are numeric here.
    assert all("=unavailable" not in line for line in lines[10:]) and lines[10].startswith("probe_nll=")
    assert not change.endswith("\n")


def test_change_record_values_and_history_block(unit_table, loader):
    from forkcast_eval.tables_build import model_cards

    assert T.change_record({"nll_c4": 0.5394, "nll_fwe": float("nan"), "nll_wiki26": -0.0004, "nll_wikitext": 2.0}, T.EFFECT_CHANGE_FIELDS) == \
        "nll_c4=+0.539\nnll_fwe=unavailable\nnll_wiki26=-0.000\nnll_wikitext=+2.000"
    cards = {r["parent"]: {"family": r["model_family"], "params": r["params_exact"], **{k: r[k] for k in T.CARD_FIELDS[2:]}}
             for _, r in model_cards(loader, loader.parents_with_folder).iterrows()}
    unit = unit_table[unit_table["parent"] == "fakeia-20m-seed1@step200"].iloc[0]
    rec = T.record_from_root(unit, cards[unit["parent"]])
    with_h = T.state_record(rec, "with")
    assert "\nHistory\nstage_frac: 1\ntokens_seen: 5.301\n" in with_h, "log10 of 200 steps times 1000 tokens"
    assert "History" not in T.state_record(rec, "without")
    assert T.compression_of([S.ACTIONS["sgpt24"]]) == {"sparsity": 0.5, "pattern": "2:4", "bits": 16}
    assert T.compression_of([S.ACTIONS["gptq4"]]) == {"sparsity": 0.0, "pattern": "none", "bits": 4}
    assert T.compression_of([]) == {"sparsity": 0.0, "pattern": "none", "bits": 16}


# -- parser -----------------------------------------------------------------------------

def test_parser_strict_and_lenient():
    fields = T.EFFECT_CHANGE_FIELDS
    good = "nll_c4=+0.539\nnll_fwe=+0.517\nnll_wiki26=unavailable\nnll_wikitext=-0.624"
    assert T.parse_change(good, fields) == {"nll_c4": 0.539, "nll_fwe": 0.517, "nll_wiki26": None, "nll_wikitext": -0.624}
    assert T.parse_change(good + "\n", fields) is not None, "a trailing newline is fine"
    assert T.parse_change("nll_c4=+0.539\nnll_fwe=+0.517\nnll_wiki26=+0.1", fields) is None, "missing line"
    assert T.parse_change(good + "\nnll_c4=+0.100", fields) is None, "repeated field"
    assert T.parse_change(good.replace("+0.517", "half"), fields) is None, "non-numeric value"
    assert T.parse_change(good.replace("+0.517", "1"), fields) is None, "no decimals"
    assert T.parse_change(good + "\nprobe_nll=+0.100", fields) is None, "field outside the list"
    assert T.parse_change("The change is\n" + good, fields) is None
    lenient = T.parse_change("nll_c4=+0.539\nnoise\nnll_fwe=+0.517\nnll_fwe=+0.9\nprobe_nll=+0.1", fields, strict=False)
    assert lenient == {"nll_c4": 0.539, "nll_fwe": 0.517}
    parsed = [{"a": 1.0, "b": None}, {"a": 2.0, "b": None}, {"a": 3.0, "b": 0.5}]
    s = T.summarize_samples(parsed, ("a", "b"), 3)
    assert s["a"]["median"] == 2.0 and s["a"]["n"] == 3 and math.isnan(s["b"]["median"]) and s["b"]["n"] == 1


# -- training helpers --------------------------------------------------------------------------

def test_training_helpers():
    assert lr_at(0, 300, 1e-4) == pytest.approx(1e-5) and lr_at(9, 300, 1e-4) == pytest.approx(1e-4) and lr_at(200, 300, 1e-4) == 1e-4
    assert lr_at(0, 20, 1e-4) == 1e-4, "a warm-up of at least one step"
    assert plan(1000, 3, 64, None) == 45 and plan(1000, 3, 64, 20) == 20 and plan(50, 3, 64, None) == 0
    assert batches(list(range(10)), 4) == [[0, 1, 2, 3], [4, 5, 6, 7]]

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1] * len(text.split())}

    ids, labels = encode(Tok(), "a b c", "d e", 9, 10, "n1")
    assert ids == [1, 1, 1, 1, 1, 9] and labels == [-100, -100, -100, 1, 1, 9]
    with pytest.raises(ValueError, match="n1"):
        encode(Tok(), "a b c", "d e", 9, 5, "n1")


# -- stub runs -----------------------------------------------------------------------------------

def test_files_validate_and_cover_everything(stub_runs):
    cfg, stub = stub_runs
    manifest = json.load(open(f"{cfg['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    for method, n_targets in (("forkcast:effects", 4), ("forkcast", 94)):
        frame = _frame(cfg, method)
        P.validate_frame(frame, manifest["score_units"])
        assert len(frame) == len(manifest["score_units"]) * n_targets * 3
        meta = P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", method, "all"))
        sel = meta["selected_hyperparameters"]
        assert sel["base_model"] == "Qwen/Qwen3.5-9B" and sel["lora"] == {"rank": 16, "alpha": 32, "dropout": 0.0}
        assert sel["epochs_run"] == [1, 2, 3] and sel["epoch_kept"] in (1, 2, 3) and sel["adapter"].endswith(f"ep{sel['epoch_kept']}")
        assert set(sel["training_loss_per_epoch"]) == {"1", "2", "3"} and set(sel["inner"]["d_c4_mae_per_epoch"]) == {"1", "2", "3"}
        assert sel["inner"]["n_eval_units"] == 6 and sel["n_train_examples"] > 0 and sel["sampling"]["samples"] == 5
        assert sel["rates"]["parse_units"] == 1.0 and sel["rates"]["parse_samples"] == 1.0 and sel["rates"]["eos_samples"] == 1.0
        assert sel["rates"]["gate_passed"] and meta["notes"]["parse_gate"] == "passed"
        assert sel["prompt_tokens_mean"] > 0 and sel["rates"]["completion_tokens_mean"] > 0
        assert "d_c4" in meta["residual_q10"], "the inner rollout gives the residual percentiles"
        assert meta["compute"].startswith("gpu (")
        d = frame[frame["target"] == "d_c4"]
        assert d[d["mode"] != "last_step_measured"]["available"].all()
    # the adapter paths follow the split and fold and the examples were written
    spec = stub.specs[-1]
    assert Path(spec["out_dir"]).as_posix().endswith("models/forkcast/heldout_seed/all")
    assert Path(spec["examples_path"]).is_file() and spec["lr"] == 1e-4 and spec["global_batch"] == 64 and spec["max_steps"] is None
    assert spec["micro_batch"] == 2 and stub.specs[0]["micro_batch"] == 8, "the full record trains in micro-batches of 2, effects in 8"


def test_one_shot_equals_rollout_and_length_one_equals_last_step(stub_runs, unit_table):
    cfg, _ = stub_runs
    by_id = unit_table.set_index("unit_id")
    for method in ("forkcast:effects", "forkcast"):
        frame = _frame(cfg, method)
        d = frame[frame["target"] == "d_c4"].pivot(index="unit_id", columns="mode", values=["pred", "q10", "q90", "available"])
        for col in ("pred", "q10", "q90"):
            assert (d[(col, "one_shot")].to_numpy() == d[(col, "rollout")].to_numpy()).all()
        one = d[(by_id.loc[d.index, "n_actions"] == 1).to_numpy()]
        for col in ("pred", "q10", "q90"):
            assert (one[(col, "rollout")].to_numpy() == one[(col, "last_step_measured")].to_numpy()).all(), col
        through = [u for u in d.index if by_id.loc[u, "n_sealed_on_path"] > 0]
        assert through and not d.loc[through, ("available", "last_step_measured")].any()


def test_measured_stub_reproduces_the_labels_and_the_quadrature_rule(stub_runs, unit_table):
    cfg, _ = stub_runs
    frame = _frame(cfg, "forkcast")
    by_id = unit_table.set_index("unit_id")
    half = 0.8 * SPREAD
    for mode in ("one_shot", "rollout"):
        sub = frame[frame["mode"] == mode].set_index(["unit_id", "target"])
        for uid in by_id.index[by_id.index.isin(sub.index.get_level_values(0))]:
            u = by_id.loc[uid]
            k = int(u["n_actions"])
            for t in S.TEXT_SETS:
                row = sub.loc[(uid, f"d_{t}")]
                assert math.isclose(row["pred"], u[f"d_{t}"], abs_tol=1e-8), (uid, t)
                assert math.isclose(sub.loc[(uid, f"nll.{t}")]["pred"], u[f"y_{t}"], abs_tol=1e-8)
                assert math.isclose(row["q90"] - row["pred"], math.sqrt(k) * half, abs_tol=1e-9), "half widths add in quadrature"
            for task in S.TASKS:
                row = sub.loc[(uid, f"acc.{task}")]
                assert math.isclose(row["pred"], u[f"acc_{task}"], abs_tol=1e-8), (uid, task)
                assert math.isclose(row["q90"] - row["pred"], half, abs_tol=1e-9), "an accuracy change is the last step's alone"
            if not u["h.has_quant"]:
                for f in T.PREDICTED_STATE_FIELDS:
                    assert math.isclose(sub.loc[(uid, f"state.{f}")]["pred"], u[f"sn.{f}"], abs_tol=1e-8), (uid, f)
                for f in T.SPARSITY_FIELDS:
                    row = sub.loc[(uid, f"state.{f}")]
                    expected = S.cur_sparsity(_keys(json.loads(u["program_json"]))) if f.endswith(".mean") else 0.0
                    if u["h.has_mask"]:
                        assert row["pred"] == expected and row["q10"] == row["q90"] == row["pred"], "rule-filled"
            else:
                assert not sub.loc[(uid, "state.probe_nll")]["available"], "no state after quantization"
    lsm = frame[(frame["mode"] == "last_step_measured") & (frame["target"] == "d_c4")].set_index("unit_id")
    for uid, row in lsm.iterrows():
        u = by_id.loc[uid]
        if u["avail_last_step_measured"]:
            assert math.isclose(row["pred"], u["d_c4"], abs_tol=1e-8) and math.isclose(row["q90"] - row["pred"], half, abs_tol=1e-9)
    trace = pd.read_parquet(Path(P.prediction_path(cfg, "heldout_seed", "forkcast", "all")).with_suffix(".rollout_trace.parquet"))
    assert set(trace.columns) >= {"unit_id", "step", "node_id", "nll.c4", "state.probe_nll"} and (trace["step"] >= 1).all()


def test_zero_stub_reproduces_parent_copy(pipeline, unit_table):
    cfg = dict(pipeline)
    cfg["methods"] = {"forkcast": {"samples": 3, "inner_eval_units": 4}}
    mp = pytest.MonkeyPatch()
    mp.setattr(FC, "ModelBackend", lambda c: StubBackend("zero"))
    try:
        run_method(cfg, "forkcast", "heldout_seed", "all")
        run_method(cfg, "parent_copy", "heldout_seed", "all")
    finally:
        mp.undo()
    ours = _frame(cfg, "forkcast")
    pc = P.read_predictions(P.prediction_path(cfg, "heldout_seed", "parent_copy", "all"))
    merged = ours.merge(pc[["unit_id", "target", "mode", "pred"]], on=["unit_id", "target", "mode"], suffixes=("", "_pc"))
    rule = merged["target"].isin([f"state.{f}" for f in T.SPARSITY_FIELDS])
    by_id = unit_table.set_index("unit_id")
    # In last-step mode parent_copy copies the source node's accuracy, while an
    # accuracy change here is from the root: those rows equal the root accuracy instead.
    acc_last = merged["target"].str.startswith("acc.") & (merged["mode"] == "last_step_measured")
    cmp = merged[merged["available"] & ~rule & ~acc_last]
    assert np.allclose(cmp["pred"], cmp["pred_pc"], atol=1e-9)
    al = merged[merged["available"] & acc_last]
    root_acc = [by_id.loc[u, "acc0_" + t[len("acc."):]] for u, t in zip(al["unit_id"], al["target"])]
    assert np.allclose(al["pred"], root_acc, atol=1e-9)
    state = merged["target"].str.startswith("state.")
    quantized = by_id.loc[merged["unit_id"], "h.has_quant"].to_numpy()
    rollout_modes = merged["mode"] != "last_step_measured"
    assert merged.loc[rollout_modes & ~(state & quantized), "available"].all(), "every row of a rollout is available except state after quantization"
    assert not merged.loc[rollout_modes & state & quantized, "available"].any()
    d = merged[merged["target"].isin(P.EFFECT_TARGETS) & rollout_modes]
    assert (d["pred"] == 0).all()
    meta = P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", "forkcast", "all"))
    assert meta["selected_hyperparameters"]["epoch_kept"] == 1, "every epoch ties on the inner MAE, the first is kept"


def test_byte_identical_and_firewall(pipeline, unit_table, transition_table):
    """Two runs give the same bytes, and NaN in every label column of the score
    units changes nothing: the method reads only the frames of predict_view."""
    cfg = dict(pipeline)
    cfg["methods"] = {"forkcast": {"samples": 3, "inner_eval_units": 4}}
    manifest = json.load(open(f"{cfg['results_root']}/data/splits.json"))
    mp = pytest.MonkeyPatch()
    mp.setattr(FC, "ModelBackend", lambda c: StubBackend("measured"))
    try:
        run_method(cfg, "forkcast:effects", "heldout_seed", "all")
        path = P.prediction_path(cfg, "heldout_seed", "forkcast:effects", "all")
        first = path.read_bytes()
        run_method(cfg, "forkcast:effects", "heldout_seed", "all")
        assert path.read_bytes() == first
        blanked = unit_table.copy()
        score = blanked["unit_id"].isin(manifest["heldout_seed"]["all"]["score_units"])
        for col in P.DROPPED_UNIT_COLUMNS:
            if blanked[col].dtype.kind == "f":
                blanked.loc[score, col] = np.nan
        run_method(cfg, "forkcast:effects", "heldout_seed", "all", units=blanked, transitions=transition_table, manifest=manifest)
        assert path.read_bytes() == first
    finally:
        mp.undo()


def test_unavailable_fields_need_three_numeric_samples(pipeline):
    cfg = dict(pipeline)
    cfg["methods"] = {"forkcast": {"samples": 3, "inner_eval_units": 2}}
    mp = pytest.MonkeyPatch()
    mp.setattr(FC, "ModelBackend", lambda c: StubBackend("measured", unavailable={"nll_fwe"}))
    try:
        run_method(cfg, "forkcast:effects", "heldout_seed", "all")
    finally:
        mp.undo()
    frame = _frame(cfg, "forkcast:effects")
    assert not frame[frame["target"] == "d_fwe"]["available"].any()
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot")]
    assert d["available"].all()
    meta = P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", "forkcast:effects", "all"))
    assert meta["selected_hyperparameters"]["rates"]["parse_samples"] == 1.0, "an unavailable line is a valid record"


def test_length_check_and_smoke_mode(pipeline, unit_table, transition_table):
    """Every fixture example fits max_len (words, with the stub); an example built to
    exceed it is refused with its node id. Smoke mode trains 20 steps and scores 10 units."""
    manifest = json.load(open(f"{pipeline['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    from forkcast_eval.methods.base import _training_transitions, load_model_cards

    cards = load_model_cards(pipeline)
    train = P.fit_view(unit_table, manifest["train_units"])
    trans = _training_transitions(transition_table, unit_table, manifest["train_units"], manifest["score_units"])
    method = make_method(pipeline, "forkcast")
    method.model_cards = cards
    method.backend = StubBackend("zero")
    method.split, method.fold = "heldout_seed", "all"
    method.inner_folds = []
    method.fit(train, trans, pipeline, np.random.default_rng(0))
    assert method.selected_hyperparameters["prompt_tokens_max"] <= 2048 and method.n_train == len(method._usable(trans))
    small = make_method({**pipeline, "methods": {"forkcast": {"max_len": 50}}}, "forkcast")
    small.model_cards = cards
    small.backend = StubBackend("zero")
    small.inner_folds = []
    with pytest.raises(MethodError) as err:
        small.fit(train, trans, pipeline, np.random.default_rng(0))
    assert "over max_len 50" in str(err.value) and any(n in str(err.value) for n in trans["dst_node"])

    cfg = dict(pipeline)
    cfg["methods"] = {"forkcast": {"smoke": True, "samples": 3}}
    mp = pytest.MonkeyPatch()
    stub = StubBackend("measured")
    mp.setattr(FC, "ModelBackend", lambda c: stub)
    try:
        run_method(cfg, "forkcast:effects", "heldout_seed", "all")
    finally:
        mp.undo()
    assert all(s["max_steps"] == 20 for s in stub.specs)
    frame = _frame(cfg, "forkcast:effects")
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot")]
    assert d["available"].sum() == 10 and len(d) == len(manifest["score_units"])
    meta = P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", "forkcast:effects", "all"))
    assert meta["selected_hyperparameters"]["smoke"] and meta["selected_hyperparameters"]["epochs_run"] == [1]


def test_dry_run_writes_examples_only(pipeline):
    cfg = dict(pipeline)
    cfg["methods"] = {"forkcast": {"dry_run": True}}
    run_method(cfg, "forkcast:effects", "heldout_seed", "all")
    frame = _frame(cfg, "forkcast:effects")
    assert not frame["available"].any()
    meta = P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", "forkcast:effects", "all"))
    assert meta["notes"]["dry_run"] and meta["compute"] == "cpu"
    examples = Path(cfg["results_root"]) / "models" / "forkcast__effects" / "heldout_seed" / "all" / "train_examples.jsonl"
    rows = [json.loads(l) for l in open(examples)]
    assert len(rows) == meta["selected_hyperparameters"]["n_train_examples"] > 0
    assert all(r["prompt"].endswith("\nChange\n") and r["target"].count("\n") == 3 for r in rows)


# -- the team's text format and a pretrained adapter -------------------------------------------

def test_team_format_matches_the_team_module(pipeline, unit_table, transition_table):
    """With prompt_format team the examples are the team's prompt() on the state before
    the step with the one action as the program, and the team's target()."""
    from forkcast_eval.methods.base import _training_transitions, load_model_cards

    manifest = json.load(open(f"{pipeline['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    cfg = {**pipeline, "methods": {"forkcast": {"prompt_format": "team", "team_prompt": {"state": "full"}}}}
    method = make_method(cfg, "forkcast:effects")
    method.model_cards = load_model_cards(pipeline)
    method._team = T.team_module(pipeline["repo_root"])
    team = method._team
    trans = _training_transitions(transition_table, unit_table, manifest["train_units"], manifest["score_units"])
    edge = trans[trans["dst_node"] == S.node_id("fakeia-10m-seed1@step100", ["sgpt50", "lora16", "gptq4"])]
    method.acc0 = method._acc0_map(P.fit_view(unit_table, manifest["train_units"]))  # fit sets it; examples() reads it
    ex = method.examples(method._usable(edge), method._cards())[0]
    row = {"root_model": {"family": "gpt_neox", "layers": 2, "width": 64, "heads": 4, "kv_heads": 4, "vocab": 1000},
           "root_state": {f: float(edge.iloc[0][f"src.{f}"]) for f in T.STATE_FIELDS}, "program": [S.ACTIONS["gptq4"]]}
    parent = {"stage": "step100", "stage_frac": 0.5, "params": 10123456}
    asked = [("c4", "heldout_c4"), ("fwe", "heldout_fwe"), ("wiki", "wikitext_val"), ("w26", "heldout_wiki26")]
    assert ex["prompt"] == team.prompt(row, parent, asked=asked) + "\n"
    assert ex["prompt"].startswith("Model: gpt_neox with 0.0101B parameters, 2 layers, width 64, 4 heads (4 KV), vocab 1000; checkpoint step100 at 0.5 of its schedule.\nProbe: probe_nll=")
    assert "\nProgram: quantize weights with gptq to 4-bit, group 128, act-order.\nMethods: GPTQ" in ex["prompt"]
    assert ex["prompt"].endswith("Predict c4, fwe, wiki, w26 (change in held-out NLL, nats/token):\n")
    d = {t: float(edge.iloc[0][f"dst.nll_{t}"] - edge.iloc[0][f"src.nll_{t}"]) for t in S.TEXT_SETS}
    assert ex["target"] == team.target({"heldout_c4": d["c4"], "heldout_fwe": d["fwe"], "wikitext_val": d["wikitext"], "heldout_wiki26": d["wiki26"]}, asked)
    parsed = method._parse(ex["target"])
    assert set(parsed) == set(T.EFFECT_CHANGE_FIELDS) and math.isclose(parsed["nll_c4"], round(d["c4"], 3), abs_tol=1e-12)
    assert method._parse("c4=+0.100 fwe=+0.200") is None, "a missing target fails the strict parse"
    assert method.targets == ["d_c4", "d_fwe", "d_wikitext", "d_wiki26"]
    with pytest.raises(MethodError):
        make_method(cfg, "forkcast")


def test_pretrained_adapter_skips_training(pipeline, tmp_path):
    adapter = tmp_path / "team_adapter" / "ep3"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-9B", "r": 16, "lora_alpha": 32}))
    cfg = dict(pipeline)
    cfg["methods"] = {"forkcast": {"samples": 3, "prompt_format": "team", "adapter_paths": {"heldout_seed": str(adapter)}}}
    mp = pytest.MonkeyPatch()
    stub = StubBackend("measured")
    mp.setattr(FC, "ModelBackend", lambda c: stub)
    try:
        run_method(cfg, "forkcast:effects", "heldout_seed", "all")
    finally:
        mp.undo()
    assert stub.specs == [], "no training with a pretrained adapter"
    manifest = json.load(open(f"{cfg['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    frame = _frame(cfg, "forkcast:effects")
    P.validate_frame(frame, manifest["score_units"])
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot")]
    assert d["available"].all()
    meta = P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", "forkcast:effects", "all"))
    sel = meta["selected_hyperparameters"]
    assert sel["adapter"] == str(adapter) and sel["adapter_source"] == "pretrained" and sel["epoch_kept"] is None
    assert sel["adapter_config"]["r"] == 16 and sel["prompt_format"] == "team" and sel["team_prompt"]["state"] == "full"
    assert "adapter_base_model_mismatch" not in meta["notes"] and "pretrained_adapter" in meta["notes"]
    assert meta["residual_q10"] == {} and "d_c4" in meta["notes"]["missing_residual_percentiles"]
    assert sel["rates"]["parse_samples"] == 1.0


def test_accuracy_text_per_variant(pipeline):
    """The effects variant keeps the milestone 1 text (the source's own accuracies,
    unavailable at an internal node); the full method shows the root accuracies."""
    cfg = dict(pipeline)
    for variant, expect in (("forkcast:effects", "acc_arc_easy: unavailable\n"), ("forkcast", "acc_arc_easy: 0.6\n")):
        cfg["methods"] = {"forkcast": {"dry_run": True}}
        run_method(cfg, variant, "heldout_seed", "all")
        folder = Path(cfg["results_root"]) / "models" / variant.replace(":", "__") / "heldout_seed" / "all"
        rows = [json.loads(l) for l in open(folder / "train_examples.jsonl")]
        internal = [r for r in rows if r["name"] == S.node_id("fakeia-10m-seed1@step100", ["sgpt50", "lora16", "gptq4"])]
        assert internal and expect in internal[0]["prompt"], variant


def test_t6_and_t7_take_the_forkcast_files(pipeline, tmp_path):
    """T6 gets a block per ForkCast variant and a cumulative state-error block for the
    full method; T7 gets the ForkCast error and skill columns. Runs in its own copy of
    the results folder, since other tests rewrite the ForkCast files of the shared one."""
    import shutil

    from forkcast_eval.tables.t6_t7 import build_t6, build_t7

    root = tmp_path / "results"
    shutil.copytree(pipeline["results_root"], root, ignore=shutil.ignore_patterns("predictions", "models"))
    cfg = dict(pipeline, results_root=str(root))
    cfg["methods"] = {"forkcast": {"samples": 5, "inner_eval_units": 6}}
    mp = pytest.MonkeyPatch()
    mp.setattr(FC, "ModelBackend", lambda c: StubBackend("measured"))
    try:
        for method in ("parent_copy", "forkcast:effects", "forkcast"):
            run_method(cfg, method, "heldout_seed", "all")
    finally:
        mp.undo()
    t6 = build_t6(cfg)
    blocks = {c.block for c in t6.cells}
    assert {"heldout_seed: forkcast", "heldout_seed: forkcast:effects", "heldout_seed: cumulative state error, forkcast"} <= blocks
    one = [c for c in t6.cells if c.block == "heldout_seed: forkcast:effects" and c.row == "Length 1"]
    values = {c.column: c.value for c in one if c.kind != "count"}
    assert values["One-shot"] == values["Rollout"] == values["Last step from measured state"], "a stepwise model gives one value at length 1"
    t7, per_field = build_t7(cfg)
    cols = {c.column for c in t7.cells}
    assert {"ForkCast error", "ForkCast skill versus copy"} <= cols and "forkcast" in set(per_field["method"])
    nll = [c for c in t7.cells if c.row == "nll" and c.column == "ForkCast error"][0]
    assert nll.status == "ok" and nll.value < 1.0, "the measured stub reproduces the NLL labels"


# -- adapters on disk ------------------------------------------------------------------------------

class DiskStub(StubBackend):
    """A stub whose training writes one adapter folder per epoch, as the real one does."""

    def train(self, spec):
        log = super().train(spec)
        for e in log["epochs"]:
            Path(e["adapter"]).mkdir(parents=True, exist_ok=True)
            (Path(e["adapter"]) / "adapter_model.safetensors").write_bytes(b"x")
        return log


def test_unneeded_adapters_are_removed(pipeline, tmp_path):
    """keep_adapters kept: after the epoch selection only the kept final adapter stays,
    the five others are removed and listed in the sidecar. all: every epoch stays."""
    import shutil

    root = tmp_path / "results"
    shutil.copytree(pipeline["results_root"], root, ignore=shutil.ignore_patterns("predictions", "models"))
    for keep, method in (("kept", "forkcast:effects"), ("kept", "forkcast:effects:oneshot"), ("all", "forkcast")):
        cfg = dict(pipeline, results_root=str(root))
        cfg["methods"] = {"forkcast": {"samples": 3, "inner_eval_units": 4, "keep_adapters": keep}}
        mp = pytest.MonkeyPatch()
        mp.setattr(FC, "ModelBackend", lambda c: DiskStub("measured"))
        try:
            run_method(cfg, method, "heldout_seed", "all")
        finally:
            mp.undo()
        model_dir = root / "models" / P.method_dirname(method) / "heldout_seed" / "all"
        left = sorted(p.relative_to(model_dir).as_posix() for p in model_dir.rglob("ep*") if p.is_dir())
        sel = P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", method, "all"))["selected_hyperparameters"]
        assert Path(sel["adapter"]).is_dir() and sel["keep_adapters"] == keep, method
        if keep == "kept":
            assert left == [Path(sel["adapter"]).name] and len(sel["adapters_removed"]) == 5, method
        else:
            assert left == ["ep1", "ep2", "ep3", "inner/ep1", "inner/ep2", "inner/ep3"] and sel["adapters_removed"] == []
        assert (model_dir / "train_examples.jsonl").is_file(), "the examples stay"
    with pytest.raises(MethodError, match="keep_adapters"):
        make_method({**pipeline, "methods": {"forkcast": {"keep_adapters": "none"}}}, "forkcast")
