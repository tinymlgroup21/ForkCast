"""Stepwise TabPFN on the synthetic fixture (build prompt section 4). No checkpoint
is loaded: a stub regressor with the `fit` and `predict(X, output_type="quantiles",
quantiles=...)` interface replaces TabPFN."""

from __future__ import annotations

import json
import math
import shutil

import numpy as np
import pandas as pd
import pytest

from forkcast_eval import features as F
from forkcast_eval import predictions as P
from forkcast_eval.methods import forkcast_text as T
from forkcast_eval.methods import tabpfn_method as TM
from forkcast_eval.methods import tabpfn_stepwise as TS
from forkcast_eval.methods.base import _training_transitions, load_model_cards, make_method, run_method

SPREAD = 0.01  # the measured stub's 10th and 90th percentiles are value -+ SPREAD


class ZeroStub:
    """Predicts no change: every quantile is zero."""

    def fit(self, X, y):
        return self

    def predict(self, X, output_type="quantiles", quantiles=TM.QUANTILES):
        return [np.zeros(len(X)) for _ in quantiles]


class ZeroRegressor(ZeroStub):
    """The zero stub behind the `TabPFNRegressor` constructor of the one-shot method."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeTabPFN:
    __version__ = "stub"


class MeasuredStub:
    """Nearest neighbour over every transition of the fixture: a feature row maps to
    the measured step change of that transition. A component target is a linear map
    of the measured state deltas; `fit` recovers it by least squares on the training
    rows and `predict` applies it to the neighbour's deltas."""

    def __init__(self, table: dict, target: str, spread: float = SPREAD):
        self.table, self.target, self.spread = table, target, spread
        self.w = None
        # Neighbours come from the transitions where the target is measured, as a
        # trained model never answers NaN.
        values = table["state"] if target.startswith("pc") else table[target][:, None]
        self.rows = np.flatnonzero(np.isfinite(values).all(axis=1))

    def _nn(self, X: np.ndarray) -> np.ndarray:
        Xt = self.table["X"][self.rows]
        out = np.empty(len(X), dtype=int)
        for i, q in enumerate(X):
            known = np.isfinite(q)
            diff = np.where(np.isfinite(Xt[:, known]), (Xt[:, known] - q[known]) ** 2, 1e6)
            out[i] = self.rows[int(np.argmin(diff.sum(axis=1)))]
        return out

    def fit(self, X, y):
        if self.target.startswith("pc"):
            A = self.table["state"][self._nn(X)]
            self.w = np.linalg.lstsq(A, y, rcond=None)[0]
        return self

    def predict(self, X, output_type="quantiles", quantiles=TM.QUANTILES):
        idx = self._nn(X)
        v = self.table["state"][idx] @ self.w if self.w is not None else self.table[self.target][idx]
        return [v - self.spread, v, v + self.spread]


PARENT_CODES: dict[str, int] = {}
_FEATURES = TS.TabPFNStepwise._step_features


def _parent_code(parents) -> np.ndarray:
    return np.array([PARENT_CODES[p] for p in parents], dtype=float)


def _features_with_parent(self, trans: pd.DataFrame) -> np.ndarray:
    """The method's one-step features plus the parent as a code. The fixture's seed
    parents share every feature but not their effects, so the measured stub needs it."""
    return np.column_stack([_FEATURES(self, trans), _parent_code(trans["parent"])])


def measured_table(cfg: dict, unit_table: pd.DataFrame, transition_table: pd.DataFrame, history_mode: str = "without") -> dict:
    """Features and measured step changes of every transition of the fixture, with the
    root accuracies as source accuracies, as the method builds them, and the parent code."""
    PARENT_CODES.update({p: i for i, p in enumerate(sorted(unit_table["parent"].unique()))})
    acc0 = TS.acc0_map(unit_table)
    trans = TS.with_root_accuracy(transition_table, acc0)
    X, _ = F.transition_features(trans, load_model_cards(cfg), history_mode, "full")
    table = TS.TabPFNStepwise._deltas(trans, acc0)
    table["X"] = np.column_stack([X, _parent_code(trans["parent"])])
    return table


def _copy_root(pipeline: dict, tmp_path) -> dict:
    root = tmp_path / "results"
    shutil.copytree(pipeline["results_root"], root, ignore=shutil.ignore_patterns("predictions", "models"))
    return dict(pipeline, results_root=str(root))


def _run(cfg: dict, method: str, stub_factory, overrides: dict | None = None, measured: bool = False, **kwargs):
    """Run a method on heldout_seed with a stub in place of TabPFN. `measured` adds the
    parent code to the features, which the measured stub needs."""
    cfg = dict(cfg)
    cfg["methods"] = {"tabpfn": dict(overrides or {})}
    mp = pytest.MonkeyPatch()
    mp.setattr(TS.TabPFNStepwise, "_model", lambda self, target, n, seed: stub_factory(target))
    if measured:
        mp.setattr(TS.TabPFNStepwise, "_step_features", _features_with_parent)
    try:
        return run_method(cfg, method, "heldout_seed", "all", **kwargs)
    finally:
        mp.undo()


def _frame(cfg, method):
    return P.read_predictions(P.prediction_path(cfg, "heldout_seed", method, "all"))


def _meta(cfg, method):
    return P.read_sidecar(P.sidecar_path(cfg, "heldout_seed", method, "all"))


@pytest.fixture(scope="module")
def measured_runs(pipeline, unit_table, transition_table, tmp_path_factory):
    """parent_copy and tabpfn:stepwise with m = 72 and the measured stub, in a copy of
    the results folder."""
    cfg = _copy_root(pipeline, tmp_path_factory.mktemp("tabpfn_sw"))
    run_method(cfg, "parent_copy", "heldout_seed", "all")
    table = measured_table(cfg, unit_table, transition_table)
    _run(cfg, "tabpfn:stepwise", lambda target: MeasuredStub(table, target), {"stepwise_components": 72}, measured=True)
    return cfg, table


# -- names ---------------------------------------------------------------------------------

def test_names_build_and_unknown_parts_are_refused(pipeline):
    for name, cls, modes, n_targets, history in (("tabpfn:stepwise", TS.TabPFNStepwise, 3, 94, "without"),
                                                  ("tabpfn:stepwise:with_history", TS.TabPFNStepwise, 3, 94, "with"),
                                                  ("tabpfn:fullstate", TM.TabPFNMethod, 1, 94, "without"),
                                                  ("tabpfn", TM.TabPFNMethod, 1, 4, "without")):
        method = make_method(pipeline, name)
        assert type(method) is cls and method.full_name == name, name
        assert len(method.modes) == modes and len(method.targets) == n_targets and method.history_mode == history
    assert make_method(pipeline, "tabpfn:stepwise").n_components == TS.DEFAULT_COMPONENTS == 8
    for bad in ("tabpfn:stepwise:bogus", "tabpfn:bogus", "tabpfn:with_history:stepwise", "tabpfn:stepwise:fullstate"):
        with pytest.raises(ValueError):
            make_method(pipeline, bad)


# -- PCA -------------------------------------------------------------------------------------

def test_pca_with_every_component_reproduces_the_deltas(unit_table, transition_table):
    rng = np.random.default_rng(0)
    n_fields = len(T.PREDICTED_STATE_FIELDS)
    D = rng.normal(size=(300, n_fields)) * rng.uniform(0.01, 10, size=n_fields)
    pca = TS.StatePCA(n_fields).fit(D)
    assert pca.m == n_fields and math.isclose(sum(pca.explained), 1.0, abs_tol=1e-12)
    assert np.allclose(pca.decode(pca.encode(D)), D, atol=1e-9, rtol=0)
    # The fixture's state deltas have rank 2; the full basis still decodes any delta exactly.
    trans = transition_table[transition_table["avail_dst_state"]]
    Df = TS.TabPFNStepwise._deltas(trans, TS.acc0_map(unit_table))["state"]
    Df = Df[np.isfinite(Df).all(axis=1)]
    full = TS.StatePCA(n_fields).fit(Df)
    assert np.allclose(full.decode(full.encode(Df)), Df, atol=1e-9, rtol=0)
    assert np.allclose(full.decode(full.encode(D)), D, atol=1e-9, rtol=0)
    eight = TS.StatePCA(8).fit(D)
    assert eight.m == 8 and all(a >= b for a, b in zip(eight.explained, eight.explained[1:]))
    assert (eight.decode(np.zeros((3, 8))) == 0).all(), "no centring: zero components decode to no change"


# -- zero stub -------------------------------------------------------------------------------

def test_zero_stub_reproduces_parent_copy(pipeline, unit_table, tmp_path):
    cfg = _copy_root(pipeline, tmp_path)
    run_method(cfg, "parent_copy", "heldout_seed", "all")
    _run(cfg, "tabpfn:stepwise", lambda target: ZeroStub())
    ours, pc = _frame(cfg, "tabpfn:stepwise"), _frame(cfg, "parent_copy")
    merged = ours.merge(pc[["unit_id", "target", "mode", "pred"]], on=["unit_id", "target", "mode"], suffixes=("", "_pc"))
    rule = merged["target"].isin([f"state.{f}" for f in T.SPARSITY_FIELDS])
    acc_last = merged["target"].str.startswith("acc.") & (merged["mode"] == "last_step_measured")
    cmp = merged[merged["available"] & ~rule & ~acc_last]
    assert len(cmp) and np.allclose(cmp["pred"], cmp["pred_pc"], atol=1e-12, rtol=0)
    # parent_copy copies the source node's accuracy in last-step mode; here an accuracy
    # change is from the root, so those rows equal the root accuracy.
    by_id = unit_table.set_index("unit_id")
    al = merged[merged["available"] & acc_last]
    assert len(al) and np.allclose(al["pred"], [by_id.loc[u, "acc0_" + t[len("acc."):]] for u, t in zip(al["unit_id"], al["target"])], atol=1e-12)
    state = merged["target"].str.startswith("state.")
    quantized = by_id.loc[merged["unit_id"], "h.has_quant"].to_numpy()
    rollout_modes = merged["mode"] != "last_step_measured"
    assert merged.loc[rollout_modes & ~(state & quantized), "available"].all()
    assert not merged.loc[rollout_modes & state & quantized, "available"].any(), "no state after quantization"
    # State intervals: the inner-fold residual half width of each field, added in quadrature over the steps.
    meta = _meta(cfg, "tabpfn:stepwise")
    res = meta["selected_hyperparameters"]["stepwise"]["inner_residuals"]
    sub = ours[(ours["mode"] == "rollout") & ours["available"]].set_index(["unit_id", "target"])
    checked = 0
    for f in T.PREDICTED_STATE_FIELDS[:5]:
        half = abs(res["state_q90"][f] - res["state_q10"][f]) / 2
        for uid in by_id.index[by_id.index.isin(sub.index.get_level_values(0))]:
            if (uid, f"state.{f}") in sub.index:
                row = sub.loc[(uid, f"state.{f}")]
                assert math.isclose(row["q90"] - row["pred"], math.sqrt(by_id.loc[uid, "n_actions"]) * half, rel_tol=1e-9, abs_tol=1e-12)
                checked += 1
    assert checked > 0


# -- measured stub ---------------------------------------------------------------------------

def _clean_units(unit_table: pd.DataFrame, transition_table: pd.DataFrame, units: list[str]) -> list[str]:
    """Units whose every path edge is in the table with a measured NLL, and whose
    internal nodes have a measured state, so that the rollout's source rows equal the
    measured source rows of the table."""
    by_dst = transition_table.set_index("dst_node")
    by_id = unit_table.set_index("unit_id")
    out = []
    for uid in units:
        path = json.loads(by_id.loc[uid, "path_json"])
        if not all(p in by_dst.index and np.isfinite(by_dst.loc[p, "dst.nll_c4"]) for p in path):
            continue
        if all(bool(by_dst.loc[p, "avail_dst_state"]) for p in path[:-1]):
            out.append(uid)
    return out


def test_measured_stub_reproduces_the_endpoints(measured_runs, unit_table, transition_table):
    cfg, _ = measured_runs
    frame = _frame(cfg, "tabpfn:stepwise")
    by_id = unit_table.set_index("unit_id")
    scored = sorted(set(frame["unit_id"]))
    clean = _clean_units(unit_table, transition_table, scored)
    assert len(clean) >= 10 and {int(by_id.loc[u, "n_actions"]) for u in clean} >= {1, 2}
    state_checked = 0
    for mode in ("one_shot", "rollout"):
        sub = frame[frame["mode"] == mode].set_index(["unit_id", "target"])
        for uid in clean:
            u = by_id.loc[uid]
            for t in F.TEXT_SET_NAMES:
                assert math.isclose(sub.loc[(uid, f"d_{t}"), "pred"], u[f"d_{t}"], abs_tol=1e-6), (uid, t)
                assert math.isclose(sub.loc[(uid, f"nll.{t}"), "pred"], u[f"y_{t}"], abs_tol=1e-6), (uid, t)
            for task in F.TASKS:
                if np.isfinite(u[f"acc_{task}"]):
                    assert math.isclose(sub.loc[(uid, f"acc.{task}"), "pred"], u[f"acc_{task}"], abs_tol=1e-6), (uid, task)
            if u["last_op"] != "quant" and not u["h.has_quant"]:
                for f in T.PREDICTED_STATE_FIELDS:
                    if np.isfinite(u[f"sn.{f}"]):
                        assert math.isclose(sub.loc[(uid, f"state.{f}"), "pred"], u[f"sn.{f}"], abs_tol=1e-6), (uid, f)
                        state_checked += 1
    assert state_checked > 0
    lsm = frame[(frame["mode"] == "last_step_measured") & (frame["target"] == "d_c4")].set_index("unit_id")
    for uid, row in lsm.iterrows():
        if by_id.loc[uid, "avail_last_step_measured"]:
            assert math.isclose(row["pred"], by_id.loc[uid, "d_c4"], abs_tol=1e-6) and math.isclose(row["q90"] - row["pred"], SPREAD, abs_tol=1e-12)


def test_rollout_rules(measured_runs, unit_table):
    """Quadrature of the NLL half widths, the accuracy interval of the last step,
    length-1 rows identical between rollout and last step, no state after a
    quantization step, rule-filled sparsity."""
    cfg, _ = measured_runs
    frame = _frame(cfg, "tabpfn:stepwise")
    by_id = unit_table.set_index("unit_id")
    roll = frame[frame["mode"] == "rollout"].set_index(["unit_id", "target"])
    for uid in sorted(set(frame["unit_id"])):
        u = by_id.loc[uid]
        k = int(u["n_actions"])
        row = roll.loc[(uid, "d_c4")]
        assert math.isclose(row["q90"] - row["pred"], math.sqrt(k) * SPREAD, abs_tol=1e-12), "half widths add in quadrature"
        acc = roll.loc[(uid, "acc.arc_easy")] if (uid, "acc.arc_easy") in roll.index else None
        if acc is not None and acc["available"]:
            assert math.isclose(acc["q90"] - acc["pred"], SPREAD, abs_tol=1e-12), "an accuracy change is the last step's alone"
        if u["h.has_quant"]:
            assert not roll.loc[(uid, "state.probe_nll"), "available"], "no state after quantization"
        elif u["h.has_mask"]:
            for f in T.SPARSITY_FIELDS:
                r = roll.loc[(uid, f"state.{f}")]
                comp = T.compression_of(json.loads(u["program_json"]))
                assert r["pred"] == (comp["sparsity"] if f.endswith(".mean") else 0.0) and r["q10"] == r["q90"] == r["pred"]
    d = frame.pivot_table(index=["unit_id", "target"], columns="mode", values=["pred", "q10", "q90"], aggfunc="first")
    one = [u for u in by_id.index[by_id.index.isin(frame["unit_id"])] if by_id.loc[u, "n_actions"] == 1 and by_id.loc[u, "avail_last_step_measured"]]
    assert one
    sub = d[d.index.get_level_values(0).isin(one)]
    for col in ("pred", "q10", "q90"):
        a, b = sub[(col, "rollout")].to_numpy(), sub[(col, "last_step_measured")].to_numpy()
        both = np.isfinite(a) | np.isfinite(b)
        assert (a[both] == b[both]).all(), col
    for col in ("pred", "q10", "q90"):
        a, b = d[(col, "one_shot")].to_numpy(), d[(col, "rollout")].to_numpy()
        assert ((a == b) | (np.isnan(a) & np.isnan(b))).all(), "one-shot rows are the rollout rows"


def test_batched_rollout_equals_unit_by_unit(pipeline, unit_table, transition_table, measured_runs):
    cfg, table = measured_runs
    manifest = json.load(open(f"{cfg['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    cfg = dict(cfg, methods={"tabpfn": {}})
    mp = pytest.MonkeyPatch()
    mp.setattr(TS.TabPFNStepwise, "_model", lambda self, target, n, seed: MeasuredStub(table, target))
    mp.setattr(TS.TabPFNStepwise, "_step_features", _features_with_parent)
    try:
        method = make_method(cfg, "tabpfn:stepwise")
        method.model_cards = load_model_cards(cfg)
        method.inner_folds = [{"train_units": f["train_units"], "score_units": f["score_units"]} for f in manifest["inner_folds"]]
        method.fit(P.fit_view(unit_table, manifest["train_units"]),
                   _training_transitions(transition_table, unit_table, manifest["train_units"], manifest["score_units"]), cfg,
                   np.random.default_rng(int(cfg["seed"])))
        score, _ = P.predict_view(unit_table, transition_table, manifest["score_units"], "rollout")
        score = score.reset_index(drop=True)
        batched = method._rows(score, method._rollout(score), "rollout")
        looped = pd.concat([method._rows(score.iloc[[i]].reset_index(drop=True), method._rollout(score.iloc[[i]].reset_index(drop=True)), "rollout")
                            for i in range(len(score))], ignore_index=True)
    finally:
        mp.undo()
    key = ["unit_id", "target"]
    a = batched.sort_values(key).reset_index(drop=True)
    b = looped.sort_values(key).reset_index(drop=True)
    assert len(a) == len(score) * 94
    # Effect, NLL and accuracy rows are identical. State rows go through the decoding
    # matrix product, whose rounding depends on the batch shape: equal to 1e-12.
    state = a["target"].str.startswith("state.").to_numpy()
    for col in ("pred", "q10", "q90"):
        x, y = a[col].to_numpy(dtype=float), b[col].to_numpy(dtype=float)
        same_nan = np.isnan(x) == np.isnan(y)
        assert same_nan.all(), col
        ok = ~np.isnan(x)
        assert (x[ok & ~state] == y[ok & ~state]).all(), col
        assert np.allclose(x[ok & state], y[ok & state], atol=1e-12, rtol=0), col


# -- files, firewall, smoke -------------------------------------------------------------------

def test_file_validates_and_is_byte_identical(measured_runs, unit_table, transition_table):
    cfg, table = measured_runs
    manifest = json.load(open(f"{cfg['results_root']}/data/splits.json"))
    entry = manifest["heldout_seed"]["all"]
    frame = _frame(cfg, "tabpfn:stepwise")
    P.validate_frame(frame, entry["score_units"])
    assert len(frame) == len(entry["score_units"]) * 94 * 3
    assert set(frame["mode"]) == {"one_shot", "rollout", "last_step_measured"} and frame["target"].nunique() == 94
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] != "last_step_measured")]
    assert d["available"].all()
    meta = _meta(cfg, "tabpfn:stepwise")
    sel = meta["selected_hyperparameters"]["stepwise"]
    assert sel["n_estimators"] in (4, 8) and set(sel["grid_scores"]) == {"4", "8"}
    assert sel["components"]["m"] == 72 and math.isclose(sel["components"]["explained_fraction_total"], 1.0, abs_tol=1e-9)
    assert sel["n_train_transitions"] > 0 and sel["max_rows"] == 10_000 and set(sel["decisions"]) >= {f"S{i}" for i in range(1, 12)}
    assert sel["timing"]["predict_calls"] > 0 and sel["timing"]["predict_seconds_per_call"] is not None
    trace = pd.read_parquet(P.prediction_path(cfg, "heldout_seed", "tabpfn:stepwise", "all").with_suffix(".rollout_trace.parquet"))
    assert set(trace.columns) >= {"unit_id", "step", "node_id", "nll.c4", "state.probe_nll"} and (trace["step"] >= 1).all()
    # Two runs give the same bytes, and NaN in every label column of the score units
    # changes nothing: the method reads only the frames of predict_view.
    path = P.prediction_path(cfg, "heldout_seed", "tabpfn:stepwise", "all")
    first = path.read_bytes()
    stub = lambda target: MeasuredStub(table, target)  # noqa: E731
    _run(cfg, "tabpfn:stepwise", stub, {"stepwise_components": 72}, measured=True)
    assert path.read_bytes() == first
    blanked = unit_table.copy()
    score = blanked["unit_id"].isin(entry["score_units"])
    for col in P.DROPPED_UNIT_COLUMNS:
        if blanked[col].dtype.kind == "f":
            blanked.loc[score, col] = np.nan
    _run(cfg, "tabpfn:stepwise", stub, {"stepwise_components": 72}, measured=True, units=blanked, transitions=transition_table, manifest=manifest)
    assert path.read_bytes() == first


def test_smoke_mode_caps_the_score_side_and_the_inner_folds(pipeline, unit_table, tmp_path):
    cfg = _copy_root(pipeline, tmp_path)
    _run(cfg, "tabpfn:stepwise", lambda target: ZeroStub(), {"smoke": True, "smoke_units": 3})
    frame = _frame(cfg, "tabpfn:stepwise")
    d = frame[(frame["target"] == "d_c4") & (frame["mode"] == "rollout")]
    by_id = unit_table.set_index("unit_id")
    main = sorted(u for u in d["unit_id"] if not by_id.loc[u, "tag_cpt"])
    assert sorted(d.loc[d["available"], "unit_id"]) == main[:3], "the first smoke_units main units by id"
    sel = _meta(cfg, "tabpfn:stepwise")["selected_hyperparameters"]["stepwise"]
    assert sel["smoke"] and sel["smoke_units"] == 3
    assert sel["inner_residuals"]["nll.c4_step"]["n"] <= 3 * sel["inner_folds"]
    assert sel["timing"]["predict_seconds_per_call"] is not None


# -- tables -------------------------------------------------------------------------------------

def test_t6_and_t7_take_the_tabpfn_files(pipeline, unit_table, transition_table, tmp_path):
    from forkcast_eval.tables.t6_t7 import build_t6, build_t7

    cfg = _copy_root(pipeline, tmp_path)
    run_method(cfg, "parent_copy", "heldout_seed", "all")
    table = measured_table(cfg, unit_table, transition_table)
    _run(cfg, "tabpfn:stepwise", lambda target: MeasuredStub(table, target), measured=True)
    mp = pytest.MonkeyPatch()
    mp.setattr(TM, "_import_tabpfn", lambda: (FakeTabPFN, ZeroRegressor))
    try:
        run_method(cfg, "tabpfn", "heldout_seed", "all")
        run_method(cfg, "tabpfn:fullstate", "heldout_seed", "all")
    finally:
        mp.undo()
    one = _frame(cfg, "tabpfn")
    full = _frame(cfg, "tabpfn:fullstate")
    assert one["target"].nunique() == 4 and full["target"].nunique() == 94
    eff = full[full["target"].isin(P.EFFECT_TARGETS)].reset_index(drop=True)
    assert (eff["pred"].to_numpy() == one["pred"].to_numpy()).all(), "the effect rows equal those of tabpfn"

    t6 = build_t6(cfg)
    blocks = {c.block for c in t6.cells}
    assert {"heldout_seed: tabpfn", "heldout_seed: tabpfn:stepwise", "heldout_seed: cumulative state error, tabpfn:stepwise"} <= blocks
    sw = {(c.row, c.column): c for c in t6.cells if c.block == "heldout_seed: tabpfn:stepwise"}
    # The fixture's held-out seed has fewer than six parents, so a filled cell has a
    # value without an interval (spec section 8.1).
    filled = ("ok", "too_few_parents")
    for col in ("One-shot", "Rollout", "Last step from measured state"):
        assert sw[("Length 1", col)].status in filled and math.isfinite(sw[("Length 1", col)].value), col
    assert sw[("Length 1", "One-shot")].value == sw[("Length 1", "Rollout")].value == sw[("Length 1", "Last step from measured state")].value
    tb = {(c.row, c.column): c for c in t6.cells if c.block == "heldout_seed: tabpfn"}
    assert tb[("Length 1", "One-shot")].status in filled
    assert tb[("Length 1", "Rollout")].status == tb[("Length 1", "Last step from measured state")].status == "no_method_output"
    cse = [c for c in t6.cells if c.block == "heldout_seed: cumulative state error, tabpfn:stepwise"]
    assert any(c.status == "ok" for c in cse)
    assert any("`tabpfn:stepwise`" in n for n in t6.notes) and any("test of stepwise prediction for TabPFN" in n for n in t6.notes)

    t7, per_field = build_t7(cfg)
    cols = {c.column for c in t7.cells}
    assert {"TabPFN one-shot error", "TabPFN stepwise error", "TabPFN one-shot skill versus copy", "TabPFN stepwise skill versus copy"} <= cols
    assert {"tabpfn:fullstate", "tabpfn:stepwise"} <= set(per_field["method"])
    for column in ("TabPFN one-shot error", "TabPFN stepwise error"):
        nll = [c for c in t7.cells if c.row == "nll" and c.column == column][0]
        assert nll.status == "ok" and math.isfinite(nll.value), column
