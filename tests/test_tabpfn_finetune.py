"""Fine-tuned TabPFN prior on the synthetic fixture (build prompt section 4). No
checkpoint is loaded and torch is not needed. A stub backend with the context-and-query
interface of `TabPFNFinetuner` stands in for the weights: a linear model with an
analytic gradient whose checkpoint file stores its step count. A stub regressor stands
in for `TabPFNRegressor`. It reads that step count from `model_path`, so the error of
the baseline protocol can be made to rise or fall with the number of steps."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forkcast_eval import predictions as P
from forkcast_eval.methods import tabpfn_finetune as TF
from forkcast_eval.methods import tabpfn_method as TM
from forkcast_eval.methods.base import load_model_cards, make_method, run_method
from forkcast_eval.predictions import EFFECT_TARGETS

STEPS = {"step_counts": [0, 2, 4]}
SPLIT = "heldout_seed"


def _steps_of(path) -> int:
    p = Path(str(path))
    return int(json.loads(p.read_text())["steps"]) if p.is_file() else 0


class FakeTabPFN:
    __version__ = "stub"


class StubRegressor:
    """In place of `TabPFNRegressor`: the training mean plus `bias(steps)`, where steps is
    the count stored in the checkpoint file the regressor was built with."""

    bias = staticmethod(lambda steps: 0.0)
    built: list[str] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.steps = _steps_of(kwargs.get("model_path", ""))
        StubRegressor.built.append(str(kwargs.get("model_path")))

    def fit(self, X, y):
        self.mean = float(np.mean(y))
        return self

    def predict(self, X, output_type="quantiles", quantiles=TM.QUANTILES):
        p = np.full(len(X), self.mean + StubRegressor.bias(self.steps))
        return [p - 0.01, p, p + 0.01]


class StubBackend:
    """A linear model on the query features with an analytic squared-error gradient, with
    the `steps` and `save` interface of `TabPFNFinetuner`."""

    tasks: list[tuple[int, int]] = []

    def __init__(self, model_path: str):
        self.n_steps = _steps_of(model_path)
        self.w: np.ndarray | None = None

    def steps(self, X, Y, tasks):
        for t in tasks:
            y = Y[t.target]
            yield self._step(X[t.context], y[t.context], X[t.query], y[t.query])

    def _step(self, X_ctx, y_ctx, X_q, y_q) -> float:
        Xq = np.nan_to_num(np.asarray(X_q, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        if self.w is None:
            self.w = np.zeros(Xq.shape[1])
        r = float(np.mean(y_ctx)) + Xq @ self.w - y_q
        g = 2 * Xq.T @ r / len(r)
        self.w -= 1e-3 * g / max(1.0, float(np.linalg.norm(g)))
        self.n_steps += 1
        StubBackend.tasks.append((len(y_ctx), len(y_q)))
        return float(np.mean(r ** 2))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"steps": self.n_steps}))


RISING = staticmethod(lambda steps: 5.0 * steps / 4)          # the inner error rises with every step
FALLING = staticmethod(lambda steps: 5.0 * max(0.0, 1 - steps / 4))  # and falls with every step


def _copy_root(pipeline: dict, tmp_path) -> dict:
    root = tmp_path / "results"
    shutil.copytree(pipeline["results_root"], root, ignore=shutil.ignore_patterns("predictions", "models"))
    return dict(pipeline, results_root=str(root))


def _run(cfg: dict, method: str, bias, finetune: dict | None = None, **kwargs):
    cfg = dict(cfg)
    cfg["methods"] = {"tabpfn": {"finetune": {**STEPS, **(finetune or {})}}}
    mp = pytest.MonkeyPatch()
    mp.setattr(TM, "_import_tabpfn", lambda: (FakeTabPFN, StubRegressor))
    mp.setattr(TF, "make_backend", lambda path, device, seed, s: StubBackend(path))
    mp.setattr(StubRegressor, "bias", bias)
    StubRegressor.built = []
    try:
        return run_method(cfg, method, SPLIT, "all", **kwargs)
    finally:
        mp.undo()


def _frame(cfg, method):
    return P.read_predictions(P.prediction_path(cfg, SPLIT, method, "all"))


def _meta(cfg, method):
    return P.read_sidecar(P.sidecar_path(cfg, SPLIT, method, "all"))


def _manifest(cfg) -> dict:
    return json.load(open(Path(cfg["results_root"]) / "data" / "splits.json"))


def _training_side(pipeline, unit_table):
    manifest = _manifest(pipeline)[SPLIT]["all"]
    train = P.fit_view(unit_table, manifest["train_units"])
    method = make_method(pipeline, "tabpfn:finetuned")
    method.model_cards = load_model_cards(pipeline)
    X = method._features(train)
    return method, train, X, TF._target_matrix(method, train), manifest


# -- names -------------------------------------------------------------------------------------

def test_names_build_and_unknown_parts_are_refused(pipeline):
    for name, history, state in (("tabpfn:finetuned", "without", "full"),
                                 ("tabpfn:finetuned:with_history", "with", "full"),
                                 ("tabpfn:finetuned:reduced", "without", "reduced")):
        method = make_method(pipeline, name)
        assert type(method) is TM.TabPFNMethod and method.full_name == name
        assert method.model_part == "finetuned" and method.history_mode == history and method.state_mode == state
        assert method.targets == list(EFFECT_TARGETS) and method.modes == ["one_shot"]
    for bad in ("tabpfn:finetuned:bogus", "tabpfn:with_history:finetuned", "tabpfn:finetuned:stepwise",
                "tabpfn:finetuned:fullstate"):
        with pytest.raises(ValueError):
            make_method(pipeline, bad)


def test_settings_are_checked():
    s = TF.settings_for({})
    assert s["step_counts"] == [0, 250, 500, 1000, 2000] and s["context_rows"] == 2048 and s["query_rows"] == 256
    assert TF.settings_for({"finetune": {"smoke": True}})["step_counts"] == [0, 50]
    with pytest.raises(Exception, match="unknown finetune settings"):
        TF.settings_for({"finetune": {"bogus": 1}})
    with pytest.raises(Exception, match="must include 0"):
        TF.settings_for({"finetune": {"step_counts": [10, 20]}})
    assert set(TF.DECISIONS) == {f"P{i}" for i in range(1, 15)}


# -- task sampler ------------------------------------------------------------------------------

def _draws(sampler, n, seed=0):
    rng = np.random.default_rng(seed)
    return [sampler.draw(rng) for _ in range(n)]


def test_tasks_draw_only_training_units_and_hold_out_their_group(pipeline, unit_table):
    _method, train, X, Y, manifest = _training_side(pipeline, unit_table)
    sampler = TF.TaskSampler(train, X, Y, TF.settings_for({}))
    assert "size_label" in sampler.groups or "stage" in sampler.groups, "the fixture should allow group tasks"
    ids = train["unit_id"].to_numpy()
    score = set(manifest["score_units"])
    for task in _draws(sampler, 400):
        c_ids, q_ids = set(ids[task.context]), set(ids[task.query])
        assert q_ids and len(c_ids) >= 2
        assert not (c_ids & q_ids), "the query group is in its own context"
        assert not ((c_ids | q_ids) & score), "a task drew a score unit"
        col = "parent" if task.kind == "parent" else task.kind
        values = train[col].astype("string").fillna("").to_numpy(dtype=str)
        assert (values[task.query] == task.key).all() and not (values[task.context] == task.key).any()
        y = Y[task.target]
        assert np.isfinite(y[task.context]).all() and np.isfinite(y[task.query]).all()
        assert len(task.query) <= 256 and len(task.context) <= 2048


def test_task_kinds_follow_p3_and_p4(pipeline, unit_table):
    _method, train, X, Y, _ = _training_side(pipeline, unit_table)
    half = TF.TaskSampler(train, X, Y, TF.settings_for({}))
    kinds = pd.Series([t.kind for t in _draws(half, 600)])
    assert 0.4 < (kinds != "parent").mean() < 0.6
    assert set(kinds) <= {"parent", *TF.GROUP_KINDS}
    none = TF.TaskSampler(train, X, Y, TF.settings_for({"finetune": {"group_task_share": 0.0}}))
    assert all(t.kind == "parent" for t in _draws(none, 100))
    small = TF.TaskSampler(train, X, Y, TF.settings_for({"finetune": {"context_rows": 5, "query_rows": 3}}))
    for t in _draws(small, 100):
        assert len(t.context) <= 5 and len(t.query) <= 3
    targets = pd.Series([t.target for t in _draws(half, 400, seed=1)])
    assert set(targets) == set(EFFECT_TARGETS)


def test_same_seed_same_tasks(pipeline, unit_table):
    _method, train, X, Y, _ = _training_side(pipeline, unit_table)
    a = TF.TaskSampler(train, X, Y, TF.settings_for({}))
    b = TF.TaskSampler(train, X, Y, TF.settings_for({}))
    for ta, tb in zip(_draws(a, 200, seed=7), _draws(b, 200, seed=7)):
        assert (ta.kind, ta.key, ta.target) == (tb.kind, tb.key, tb.target)
        assert np.array_equal(ta.context, tb.context) and np.array_equal(ta.query, tb.query)
    assert a.task_hash() == b.task_hash()
    c = TF.TaskSampler(train, X, Y, TF.settings_for({}))
    _draws(c, 200, seed=8)
    assert c.task_hash() != a.task_hash()


# -- selection ---------------------------------------------------------------------------------

def test_rising_error_keeps_zero_steps_and_the_tabpfn_files(pipeline, tmp_path):
    cfg = _copy_root(pipeline, tmp_path)
    _run(cfg, "tabpfn", RISING)
    _run(cfg, "tabpfn:finetuned", RISING)
    ft = _meta(cfg, "tabpfn:finetuned")["selected_hyperparameters"]
    info = ft["finetune"]
    assert info["selected_steps"] == 0 and info["checkpoint"] is None
    mae = {int(k): v for k, v in info["inner_mae_by_steps"].items()}
    assert sorted(mae) == STEPS["step_counts"] and mae[0] < mae[2] < mae[4]
    assert ft["one_shot"]["checkpoint"] == TM.CHECKPOINT
    assert not (Path(cfg["results_root"]) / "models" / "tabpfn__finetuned").exists() or not any(
        (Path(cfg["results_root"]) / "models" / "tabpfn__finetuned").rglob("*.ckpt"))
    cols = ["unit_id", "target", "mode", "pred", "q10", "q90", "available"]
    ours, base = _frame(cfg, "tabpfn:finetuned")[cols], _frame(cfg, "tabpfn")[cols]
    pd.testing.assert_frame_equal(ours.reset_index(drop=True), base.reset_index(drop=True))


def test_falling_error_keeps_the_last_count_and_one_checkpoint(pipeline, tmp_path):
    cfg = _copy_root(pipeline, tmp_path)
    StubBackend.tasks = []
    _run(cfg, "tabpfn:finetuned", FALLING)
    meta = _meta(cfg, "tabpfn:finetuned")
    info = meta["selected_hyperparameters"]["finetune"]
    assert info["selected_steps"] == 4
    ckpt = Path(info["checkpoint"])
    folder = Path(cfg["results_root"]) / "models" / "tabpfn__finetuned" / SPLIT / "all"
    assert ckpt.parent == folder and sorted(p.name for p in folder.iterdir()) == [TF.CHECKPOINT_NAME]
    assert _steps_of(ckpt) == 4 and info["checkpoint_bytes"] == ckpt.stat().st_size
    assert meta["selected_hyperparameters"]["one_shot"]["checkpoint"] == str(ckpt)
    # Every regressor of the baseline protocol after the selection uses the tuned weights.
    n_inner = 3 * len(TM.DEFAULT_GRID)  # three step counts scored at each grid value
    assert all(p == str(ckpt) for p in StubRegressor.built[n_inner:]) and StubRegressor.built[n_inner:]
    # Four inner steps, then four steps on the full training side, with the sidecar record of section 2.
    assert info["inner_run"]["steps"] == 4 and info["final_run"]["steps"] == 4 and len(StubBackend.tasks) == 8
    for key in ("path", "inner_mae_by_steps", "settings", "decisions", "note"):
        assert info[key]
    for run in ("inner_run", "final_run"):
        assert info[run]["loss_per_50_steps"] and info[run]["seconds_per_step"] is not None and info[run]["task_hash"]
    assert info["inner_train_units"] > 0 and info["inner_score_units"] > 0


def test_smoke_caps_the_inner_score_units(pipeline, tmp_path):
    cfg = _copy_root(pipeline, tmp_path)
    _run(cfg, "tabpfn:finetuned", RISING, {"smoke": True, "smoke_inner_units": 3})
    info = _meta(cfg, "tabpfn:finetuned")["selected_hyperparameters"]["finetune"]
    assert info["settings"]["step_counts"] == [0, 50] and info["inner_score_units"] == 3
    assert info["inner_run"]["steps"] == 50 and info["selected_steps"] == 0


# -- firewall ----------------------------------------------------------------------------------

def test_label_firewall(pipeline, tmp_path, unit_table, transition_table):
    """NaN in every label column of the score units leaves the tasks, the selected step
    count and the prediction file unchanged."""
    cfg = _copy_root(pipeline, tmp_path)
    manifest = _manifest(cfg)
    blanked = unit_table.copy()
    score = blanked["unit_id"].isin(manifest[SPLIT]["all"]["score_units"])
    for col in P.DROPPED_UNIT_COLUMNS:
        if blanked[col].dtype.kind == "f":
            blanked.loc[score, col] = np.nan
    path = P.prediction_path(cfg, SPLIT, "tabpfn:finetuned", "all")
    records = []
    for units in (None, blanked):
        kwargs = {} if units is None else {"units": units, "transitions": transition_table, "manifest": manifest}
        _run(cfg, "tabpfn:finetuned", FALLING, **kwargs)
        info = _meta(cfg, "tabpfn:finetuned")["selected_hyperparameters"]["finetune"]
        records.append((path.read_bytes(), info["selected_steps"], info["inner_run"]["task_hash"],
                        info["final_run"]["task_hash"], info["inner_mae_by_steps"]))
    assert records[0] == records[1]
    assert records[0][1] == 4


# -- preprocessing workers (P14) -------------------------------------------------------------

def test_worker_batches_match_the_in_process_batches(pipeline, unit_table):
    """The worker dataset pickles (spawned workers receive it that way) and asks for the
    same rows with the same preprocessing seed as the in-process loop, task by task."""
    import pickle

    _method, train, X, Y, _ = _training_side(pipeline, unit_table)
    sampler = TF.TaskSampler(train, X, Y, TF.settings_for({}))
    tasks = _draws(sampler, 6)
    calls = {"worker": [], "in_process": []}
    mp = pytest.MonkeyPatch()
    mp.setattr(TF, "_estimator", lambda path, n, seed, device: f"{device} estimator")
    try:
        ds = pickle.loads(pickle.dumps(TF.TaskBatches(X, Y, tasks, TM.CHECKPOINT, 2, 0)))
        mp.setattr(TF, "_build_batch", lambda est, Xc, yc, Xq, yq, seed: calls["worker"].append((Xc, yc, Xq, yq, seed)))
        for i in range(len(ds)):
            ds[i]
        mp.setattr(TF, "_build_batch", lambda est, Xc, yc, Xq, yq, seed: calls["in_process"].append((Xc, yc, Xq, yq, seed)))
        backend = object.__new__(TF.TabPFNFinetuner)
        backend.est, backend.seed, backend.workers = "gpu estimator", 0, 0
        backend._train = lambda batch: 0.0
        assert list(backend.steps(X, Y, tasks)) == [0.0] * len(tasks)
    finally:
        mp.undo()
    assert len(calls["worker"]) == len(calls["in_process"]) == len(tasks)
    for w, p in zip(calls["worker"], calls["in_process"]):
        assert w[4] == p[4]
        for a, b in zip(w[:4], p[:4]):
            assert np.array_equal(a, b, equal_nan=True)
    assert [c[4] for c in calls["worker"]] == list(range(1, len(tasks) + 1))
