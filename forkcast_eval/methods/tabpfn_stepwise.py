"""Stepwise TabPFN, `tabpfn:stepwise`: TabPFN as a one-step world model, rolled out
action by action from the measured root, as the one-step GBDT is (spec section
6.4).

One model per target reads the state of a checkpoint and one action (the
one-step features of `features.transition_features`) and predicts the change
over that action:

- the four NLL step deltas `dst.nll_<set> - src.nll_<set>`;
- the first m principal components of the 72 state step deltas other than
  `sparsity.*`, each delta scaled by its training standard deviation;
- the six accuracy changes from the root `dst.acc_<task> - acc0_<task>`, used at
  the last step of a unit only (build log choice 68).

The rollout predicts every active unit of a step in one call per target, as
`forkcast._rollout` does. `sparsity.*` and the compression follow the program,
the state is unavailable after a quantization step, and the accuracy features
show the root accuracies at every step (internal nodes have none), in training
and in prediction alike.

Decisions S1 to S11 of the build prompt are recorded in the sidecar. Nothing
here imports `tabpfn` or `torch` at module level; the tests replace `_model`
with a stub regressor.
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import pandas as pd

from .. import features as F
from .. import history as H
from ..loader import STATE_FIELDS, TASKS, TEXT_SET_NAMES
from ..predictions import ACC_TARGETS, EFFECT_TARGETS, FULL_STATE_TARGETS, NLL_TARGETS, make_rows
from . import forkcast_text as T
from .gbdt import GBDT
from .tabpfn_method import MAX_ROWS, PINNED_VERSION, QUANTILES, TabPFNMethod, _device

DEFAULT_COMPONENTS = 8
SMOKE_UNITS = 20
SCALE_FLOOR = 1e-12
NLL_STEP = tuple(f"nll.{t}" for t in TEXT_SET_NAMES)
ACC_STEP = tuple(f"acc.{task}" for task in TASKS)
PREDICTED = T.PREDICTED_STATE_FIELDS
SPARSITY = T.SPARSITY_FIELDS
PRED_IDX = np.array([STATE_FIELDS.index(f) for f in PREDICTED])
SPARSITY_IDX = np.array([STATE_FIELDS.index(f) for f in SPARSITY])
SPARSITY_MEAN = np.array([f.endswith(".mean") for f in SPARSITY])
# Unit columns copied into the rollout's source rows, as `gbdt._rollout_unit` does.
UNIT_HISTORY = ("h.tokens_seen", "h.tokens_seen_source", "h.current_lr", "h.eta0", "h.eta0_source")

DECISIONS = {
    "S1": "method names tabpfn:stepwise and tabpfn:fullstate. They combine with reduced and with_history as the GBDT variants do",
    "S2": "tabpfn:stepwise writes one_shot (the rollout from the measured root), rollout and last_step_measured. tabpfn:fullstate writes one_shot only",
    "S3": "the four NLL step deltas dst.nll - src.nll, one TabPFN model each",
    "S4": "the 72 state step deltas other than sparsity.*, scaled by their training standard deviation, through their first m principal components (no centring, so a zero prediction is no change), one TabPFN model per component, decoded to the 72 fields",
    "S5": "sparsity.* and the compression follow the program (forkcast._advance), model fields copied, the state is unavailable after a quantization step",
    "S6": "one TabPFN model per task on dst.acc - acc0 over transitions whose destination has downstream labels, applied at the last step of each unit. The endpoint accuracy is acc0 plus the prediction",
    "S7": "n_estimators from the grid, selected on the inner transition folds by the per-parent MAE of the nll.c4 step delta, reused for every target",
    "S8": "NLL and accuracy: the TabPFN 10th and 90th percentiles of each step, half widths added in quadrature over the steps. State fields: the inner-fold residual percentiles of the decoded one-step prediction, half widths added in quadrature",
    "S9": "at most 10,000 training transitions per model, a seeded subsample above that",
    "S10": "the five development splits, loso if the budget allows, then the five single-action views",
    "S11": "tabpfn:fullstate on heldout_seed only, for T7",
    "open_question_1": "m = 8 components by default (config stepwise_components)",
    "open_question_2": "the rollout shows the root accuracies to every step, in training and in prediction, as stepwise ForkCast does",
}


class ConstantModel:
    """Stands in for TabPFN when a target is constant on the training rows."""

    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, X, output_type: str = "quantiles", quantiles=QUANTILES):
        return [np.full(len(X), self.value) for _ in quantiles]


class StatePCA:
    """Principal components of the state step deltas, scaled by the training
    standard deviation and not centred, so that zero components decode to no
    change. The basis comes from the eigenvectors of the 72 by 72 Gram matrix, so
    with m equal to the number of fields the decode is exact for any delta."""

    def __init__(self, m: int):
        self.m = int(m)

    def fit(self, D: np.ndarray) -> "StatePCA":
        sd = np.std(D, axis=0) if len(D) else np.ones(D.shape[1])
        # A field whose spread is float noise is constant (on v3 the smallest standard
        # deviation of a step delta is 8.5e-6); dividing by the noise would wreck the basis.
        self.scale = np.where(np.isfinite(sd) & (sd > SCALE_FLOOR), sd, 1.0)
        Z = D / self.scale
        w, V = np.linalg.eigh(Z.T @ Z)
        order = np.argsort(-w, kind="stable")
        w, V = np.clip(w[order], 0.0, None), V[:, order]
        # A fixed sign per component: the largest loading is positive.
        V = V * np.where(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])] < 0, -1.0, 1.0)
        self.m = min(self.m, V.shape[1])
        self.basis = V[:, : self.m]
        total = float(w.sum())
        self.explained = [float(x / total) if total > 0 else float("nan") for x in w[: self.m]]
        return self

    def encode(self, D: np.ndarray) -> np.ndarray:
        return (D / self.scale) @ self.basis

    def decode(self, Z: np.ndarray) -> np.ndarray:
        return (Z @ self.basis.T) * self.scale


def acc0_map(units: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Root accuracies per parent from a units frame."""
    first = units.drop_duplicates("parent")
    return {p: {task: float(v) for task, v in zip(TASKS, row)}
            for p, row in zip(first["parent"], first[[f"acc0_{task}" for task in TASKS]].to_numpy(dtype=float))}


def with_root_accuracy(trans: pd.DataFrame, acc0: dict[str, dict[str, float]]) -> pd.DataFrame:
    """The transitions with the root accuracies of their parent as the source
    accuracies (open question 2 default): internal nodes have none, so every
    source shows the last measured accuracies, the root's."""
    out = trans.copy()
    parents = out["parent"].to_numpy()
    for task in TASKS:
        out[f"src.acc_{task}"] = np.array([acc0.get(p, {}).get(task, float("nan")) for p in parents], dtype=float)
    return out


def _nan(n: int) -> np.ndarray:
    return np.full(n, np.nan)


class TabPFNStepwise(TabPFNMethod):
    name = "tabpfn"
    provides_oof = True

    def __init__(self, method_config: dict[str, Any] | None = None, variant: str = ""):
        super().__init__(method_config, variant)
        cfg = self.method_config
        self.n_components = int(cfg.get("stepwise_components", DEFAULT_COMPONENTS))
        self.smoke = bool(cfg.get("smoke", False))
        self.smoke_units = int(cfg.get("smoke_units", SMOKE_UNITS))
        self.full_state = True
        self.targets = list(EFFECT_TARGETS) + list(FULL_STATE_TARGETS)
        self.modes = ["one_shot", "rollout", "last_step_measured"]
        self.compute = "gpu"
        self.step_models: dict[str, Any] = {}
        self.rollout_trace: list[dict[str, Any]] = []
        self._rollout_cache: dict[tuple[str, ...], dict[str, Any]] = {}
        self._timing: dict[str, dict[str, float]] = {}
        self._phase = "fit"
        self.n_train_transitions = 0

    # -- models -------------------------------------------------------------------------------

    def _model(self, target: str, n_estimators: int, seed: int):
        """A new regressor for one target. The tests replace this with a stub."""
        return self._regressor(n_estimators, seed)

    def _clock(self, kind: str, seconds: float, rows: int = 0) -> None:
        t = self._timing.setdefault(self._phase, {"fit_calls": 0, "fit_seconds": 0.0, "predict_calls": 0, "predict_seconds": 0.0, "predict_rows": 0})
        t[f"{kind}_calls"] += 1
        t[f"{kind}_seconds"] += seconds
        if kind == "predict":
            t["predict_rows"] += rows

    def _cap(self, idx: np.ndarray) -> np.ndarray:
        """S9: at most MAX_ROWS rows, the first ones of the seeded order."""
        if len(idx) <= MAX_ROWS:
            return idx
        keep = idx[np.argsort(self._rank[idx], kind="stable")[:MAX_ROWS]]
        return np.sort(keep)

    def _fit(self, target: str, X: np.ndarray, y: np.ndarray, rows: np.ndarray, n_estimators: int):
        """Fit one target on the finite rows among `rows` (a boolean mask)."""
        idx = self._cap(np.flatnonzero(rows & np.isfinite(y)))
        if len(idx) == 0:
            return None, 0, 0
        dropped = int((rows & np.isfinite(y)).sum() - len(idx))
        if len(idx) < 2 or np.ptp(y[idx]) == 0:
            return ConstantModel(float(y[idx][0])), len(idx), dropped
        model = self._model(target, n_estimators, self.seed)
        t0 = time.perf_counter()
        model.fit(X[idx], y[idx])
        self._clock("fit", time.perf_counter() - t0)
        return model, len(idx), dropped

    def _predict(self, model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Median, 10th and 90th percentile; NaN without a model."""
        n = len(X)
        if model is None or n == 0:
            return _nan(n), _nan(n), _nan(n)
        t0 = time.perf_counter()
        q = model.predict(X, output_type="quantiles", quantiles=QUANTILES)
        if not isinstance(model, ConstantModel):
            self._clock("predict", time.perf_counter() - t0, n)
        return np.asarray(q[1], dtype=float), np.asarray(q[0], dtype=float), np.asarray(q[2], dtype=float)

    def _step_features(self, trans: pd.DataFrame) -> np.ndarray:
        X, self.step_feature_names = F.transition_features(trans, self.model_cards, self.history_mode, self.state_mode)
        return X

    @staticmethod
    def _deltas(trans: pd.DataFrame, acc0: dict[str, dict[str, float]]) -> dict[str, np.ndarray]:
        """The measured step targets of the transitions: NLL and state deltas from
        the source, accuracy changes from the root."""
        out = {f"nll.{t}": (trans[f"dst.nll_{t}"] - trans[f"src.nll_{t}"]).to_numpy(dtype=float) for t in TEXT_SET_NAMES}
        parents = trans["parent"].to_numpy()
        for task in TASKS:
            root = np.array([acc0.get(p, {}).get(task, float("nan")) for p in parents], dtype=float)
            out[f"acc.{task}"] = trans[f"dst.acc_{task}"].to_numpy(dtype=float) - root
        out["state"] = np.column_stack([(trans[f"dst.{f}"] - trans[f"src.{f}"]).to_numpy(dtype=float) for f in PREDICTED])
        return out

    def _fit_components(self, X: np.ndarray, D: np.ndarray, rows: np.ndarray, n_estimators: int) -> tuple[StatePCA, list, dict]:
        """PCA on the rows with a complete measured state delta, then one model per component."""
        ok = rows & np.isfinite(D).all(axis=1)
        pca = StatePCA(self.n_components).fit(D[self._cap(np.flatnonzero(ok))])
        C = np.full((len(D), pca.m), np.nan)
        C[ok] = pca.encode(D[ok])
        models, info = [], {}
        for j in range(pca.m):
            model, n, dropped = self._fit(f"pc{j + 1}", X, C[:, j], ok, n_estimators)
            models.append(model)
            info[f"pc{j + 1}"] = {"n_train": n, "subsampled_away": dropped}
        return pca, models, info

    def _decode(self, pca: StatePCA, models: list, X: np.ndarray) -> np.ndarray:
        Z = np.column_stack([self._predict(m, X)[0] for m in models]) if models else np.zeros((len(X), 0))
        return pca.decode(Z)

    # -- inner folds ------------------------------------------------------------------------------

    def _inner(self, trans: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        masks = GBDT._transition_inner_masks(self, trans)
        if self.smoke:
            rng = np.random.default_rng(self.seed)
            capped = []
            for train, score in masks:
                idx = np.flatnonzero(score)
                keep = np.sort(idx[rng.permutation(len(idx))[: self.smoke_units]])
                small = np.zeros(len(score), dtype=bool)
                small[keep] = True
                capped.append((train, small))
            masks = capped
        return masks

    def _select(self, X: np.ndarray, y: np.ndarray, parents: np.ndarray, masks: list) -> tuple[int, dict[str, float], np.ndarray]:
        """S7: the grid value with the lowest mean over inner folds of the per-parent
        MAE of the nll.c4 step delta. Returns the out-of-fold predictions at it."""
        scores: dict[int, float] = {}
        oof: dict[int, np.ndarray] = {}
        for n in self.grid:
            pred = _nan(len(y))
            fold_scores = []
            for train, score in masks:
                model, _, _ = self._fit("nll.c4", X, y, train, n)
                if model is None:
                    continue
                pred[score] = self._predict(model, X[score])[0]
                sc = score & np.isfinite(y)
                if sc.sum():
                    err = np.abs(pred[sc] - y[sc])
                    fold_scores.append(float(pd.Series(err).groupby(parents[sc]).mean().mean()))
            if fold_scores:
                scores[n] = float(np.mean(fold_scores))
                oof[n] = pred
        if not scores:
            self.notes["selection"] = "no usable inner fold; first grid value"
            return self.grid[0], {}, _nan(len(y))
        best = min(scores, key=scores.get)
        return best, {str(k): v for k, v in scores.items()}, oof[best]

    # -- fit ----------------------------------------------------------------------------------------

    def fit(self, train_units, train_transitions, config, rng) -> None:
        if self.model_cards is None:
            raise RuntimeError("TabPFN needs the model cards; the runner sets them")
        self.device = _device(self.requested_device)
        self.seed = int(config["seed"])
        self._unit_parents = dict(zip(train_units["unit_id"], train_units["parent"]))
        self.acc0 = acc0_map(train_units)
        # Training transitions with a measured source, the filter of gbdt._fit_one_step.
        trans = train_transitions[train_transitions["avail_src_state"] | (train_transitions["src_node"] == "root")].reset_index(drop=True)
        trans = with_root_accuracy(trans, self.acc0)
        X = self._step_features(trans)
        parents = trans["parent"].to_numpy()
        deltas = self._deltas(trans, self.acc0)
        order = rng.permutation(len(trans))
        self._rank = np.empty(len(trans), dtype=int)
        self._rank[order] = np.arange(len(trans))
        all_rows = np.ones(len(trans), dtype=bool)
        masks = self._inner(trans)

        self._phase = "selection"
        y_c4 = deltas["nll.c4"]
        best, grid_scores, oof_c4 = self._select(X, y_c4, parents, masks)

        # Out-of-fold residuals of the decoded state deltas (S8) at the selected size,
        # with a PCA fitted on each inner training set.
        self._phase = "inner_residuals"
        D = deltas["state"]
        resid = np.full(D.shape, np.nan)
        for train, score in masks:
            pca, models, _ = self._fit_components(X, D, train, best)
            sc = score & np.isfinite(D).all(axis=1)
            if sc.sum():
                resid[sc] = D[sc] - self._decode(pca, models, X[sc])
        r10 = np.array([np.percentile(c[np.isfinite(c)], 10) if np.isfinite(c).any() else np.nan for c in resid.T])
        r90 = np.array([np.percentile(c[np.isfinite(c)], 90) if np.isfinite(c).any() else np.nan for c in resid.T])
        self.state_half = np.abs(r90 - r10) / 2.0
        c4_res = y_c4 - oof_c4
        c4_res = c4_res[np.isfinite(c4_res)]

        # Final models on the full training side.
        self._phase = "final_fit"
        info: dict[str, Any] = {}
        for target in NLL_STEP + ACC_STEP:
            model, n, dropped = self._fit(target, X, deltas[target], all_rows, best)
            self.step_models[target] = model
            info[target] = {"n_train": n, "subsampled_away": dropped, "constant": isinstance(model, ConstantModel)}
        self.pca, self.component_models, comp_info = self._fit_components(X, D, all_rows, best)
        info.update(comp_info)
        self.n_train_transitions = int(len(trans))
        self.n_train = self.n_train_transitions
        self._phase = "predict"

        package = self._package_version()
        self.selected_hyperparameters = {"stepwise": {
            "n_estimators": best, "grid_scores": grid_scores, "device": self.device, "device_name": self._device_name(),
            "state_mode": self.state_mode, "history_mode": self.history_mode, "n_features": int(X.shape[1]),
            "n_train_transitions": self.n_train_transitions, "max_rows": MAX_ROWS,
            "rows_subsampled_away": {k: v["subsampled_away"] for k, v in info.items() if v["subsampled_away"]},
            "targets": info,
            "components": {"m": self.pca.m, "explained_fraction": self.pca.explained, "explained_fraction_total": float(np.sum(self.pca.explained)),
                           "n_train": int(np.isfinite(D).all(axis=1).sum())},
            "inner_folds": len(masks),
            "inner_residuals": {
                "nll.c4_step": {"q10": float(np.percentile(c4_res, 10)) if c4_res.size else float("nan"),
                                "q90": float(np.percentile(c4_res, 90)) if c4_res.size else float("nan"), "n": int(c4_res.size)},
                "state_q10": {f: float(v) for f, v in zip(PREDICTED, r10)},
                "state_q90": {f: float(v) for f, v in zip(PREDICTED, r90)},
            },
            "smoke": self.smoke, "smoke_units": self.smoke_units if self.smoke else None,
            "package_version": package, "pinned_version": PINNED_VERSION, "checkpoint": self.model_path,
            "decisions": DECISIONS,
        }}
        self.notes["residual_percentiles"] = "one-step residuals of the inner transition folds, in selected_hyperparameters.stepwise.inner_residuals; no unit-level out-of-fold rows"
        self.compute = "gpu" if str(self.device).startswith("cuda") else "cpu"
        self._record_timing()

    @staticmethod
    def _package_version() -> str | None:
        try:
            import tabpfn
        except ImportError:
            return None
        return getattr(tabpfn, "__version__", "unknown")

    def _device_name(self) -> str | None:
        if not str(self.device).startswith("cuda"):
            return None
        try:
            import torch

            return str(torch.cuda.get_device_name(0))
        except Exception:  # pragma: no cover - depends on the environment
            return None

    def _record_timing(self) -> None:
        """Per phase: calls, seconds and rows; and the time per predict call (smoke run estimate)."""
        out = {p: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()} for p, t in self._timing.items()}
        calls = sum(t["predict_calls"] for t in self._timing.values())
        secs = sum(t["predict_seconds"] for t in self._timing.values())
        out["predict_seconds_per_call"] = round(secs / calls, 4) if calls else None
        out["predict_calls"] = calls
        self.selected_hyperparameters.setdefault("stepwise", {})["timing"] = out

    # -- rollout ---------------------------------------------------------------------------------

    def _source_rows(self, units: pd.DataFrame, active: np.ndarray, programs: list[list[dict]], k: int,
                     state: np.ndarray, nll: dict[str, np.ndarray], acc0: dict[str, np.ndarray]) -> pd.DataFrame:
        """The source rows of step k for the active units, as `gbdt._rollout_unit`
        builds one: the current predicted state, the root accuracies, the prefix."""
        rows = []
        for i in active:
            unit = units.iloc[i]
            prefix = programs[i][:k]
            row: dict[str, Any] = {"parent": unit["parent"], "family": unit["family"], "size_label": unit["size_label"], "seed": unit["seed"],
                                   "stage": unit["stage"], "stage_frac": unit["stage_frac"], "action_json": json.dumps(prefix[-1], sort_keys=True),
                                   "prefix_json": json.dumps(prefix, sort_keys=True)}
            for j, f in enumerate(STATE_FIELDS):
                row[f"src.{f}"] = state[i, j]
            for t in TEXT_SET_NAMES:
                row[f"src.nll_{t}"] = nll[t][i]
                row[f"y0_{t}"] = float(unit[f"y0_{t}"])
            for task in TASKS:
                row[f"src.acc_{task}"] = acc0[task][i]
            for c in UNIT_HISTORY:
                row[c] = unit[c]
            row.update(H.program_history(prefix, float(unit["h.eta0"])))
            rows.append(row)
        return pd.DataFrame(rows)

    @staticmethod
    def _rule_sparsity(prefix: list[dict]) -> np.ndarray | None:
        """`sparsity.*` after a pruned prefix, None when nothing is pruned (forkcast._advance)."""
        comp = T.compression_of(prefix)
        if comp["pattern"] == "none":
            return None
        return np.where(SPARSITY_MEAN, comp["sparsity"], 0.0)

    def _rollout(self, units: pd.DataFrame, record_trace: bool = False) -> dict[str, Any]:
        """Roll the one-step models from the measured root of every unit along its
        program, all active units of a step in one call per target."""
        n = len(units)
        programs = [json.loads(p) for p in units["program_json"]]
        paths = [json.loads(p) for p in units["path_json"]]
        lengths = np.array([len(p) for p in programs], dtype=int)
        root_nll = {t: units[f"y0_{t}"].to_numpy(dtype=float) for t in TEXT_SET_NAMES}
        acc0 = {task: units[f"acc0_{task}"].to_numpy(dtype=float) for task in TASKS}
        root_state = np.column_stack([units[f"s0.{f}"].to_numpy(dtype=float) for f in STATE_FIELDS]) if n else np.zeros((0, len(STATE_FIELDS)))
        state = root_state.copy()
        cum_state = np.zeros((n, len(PREDICTED)))
        state_half_sq = np.zeros((n, len(PREDICTED)))
        cum_nll = {t: np.zeros(n) for t in TEXT_SET_NAMES}
        nll_half_sq = {t: np.zeros(n) for t in TEXT_SET_NAMES}
        acc_pred = {task: _nan(n) for task in TASKS}
        acc_half = {task: _nan(n) for task in TASKS}
        quantized = np.zeros(n, dtype=bool)
        for k in range(1, int(lengths.max(initial=0)) + 1):
            active = np.flatnonzero(lengths >= k)
            nll_now = {t: root_nll[t] + cum_nll[t] for t in TEXT_SET_NAMES}
            X = self._step_features(self._source_rows(units, active, programs, k, state, nll_now, acc0))
            for t in TEXT_SET_NAMES:
                med, lo, hi = self._predict(self.step_models[f"nll.{t}"], X)
                cum_nll[t][active] += med
                # Absolute half width, as gbdt (build log choice 46).
                nll_half_sq[t][active] += (np.abs(hi - lo) / 2.0) ** 2
            is_quant = np.array([programs[i][k - 1].get("op") == "quant" for i in active], dtype=bool)
            stateful = ~is_quant & ~quantized[active]
            if stateful.any():
                rows = active[stateful]
                cum_state[rows] += self._decode(self.pca, self.component_models, X[stateful])
                state_half_sq[rows] += self.state_half ** 2
                state[np.ix_(rows, PRED_IDX)] = root_state[np.ix_(rows, PRED_IDX)] + cum_state[rows]
                for i in rows:
                    rule = self._rule_sparsity(programs[i][:k])
                    if rule is not None:
                        state[i, SPARSITY_IDX] = rule
            # No state after a quantization step, and a later step does not bring it back.
            quantized[active[is_quant]] = True
            state[quantized] = np.nan
            last = lengths[active] == k
            if last.any():
                for task in TASKS:
                    med, lo, hi = self._predict(self.step_models[f"acc.{task}"], X[last])
                    acc_pred[task][active[last]] = acc0[task][active[last]] + med
                    acc_half[task][active[last]] = np.abs(hi - lo) / 2.0
            if record_trace:
                for i in active:
                    row = {"unit_id": units["unit_id"].iloc[i], "parent": units["parent"].iloc[i], "step": k, "node_id": paths[i][k - 1]}
                    row.update({f"nll.{t}": float(root_nll[t][i] + cum_nll[t][i]) for t in TEXT_SET_NAMES})
                    row.update({f"state.{f}": float(state[i, j]) for j, f in enumerate(STATE_FIELDS)})
                    self.rollout_trace.append(row)
        state_half = np.zeros((n, len(STATE_FIELDS)))
        state_half[:, PRED_IDX] = np.sqrt(state_half_sq)
        return {"d": cum_nll, "nll": {t: root_nll[t] + cum_nll[t] for t in TEXT_SET_NAMES}, "nll_half": {t: np.sqrt(v) for t, v in nll_half_sq.items()},
                "acc": acc_pred, "acc_half": acc_half, "state": state, "state_half": state_half}

    def _rows(self, units: pd.DataFrame, result: dict[str, Any], mode: str) -> pd.DataFrame:
        frames = []
        for target in self.targets:
            if target in EFFECT_TARGETS:
                t = target[2:]
                pred, half = result["d"][t], result["nll_half"][t]
            elif target in NLL_TARGETS:
                t = target[len("nll."):]
                pred, half = result["nll"][t], result["nll_half"][t]
            elif target in ACC_TARGETS:
                task = target[len("acc."):]
                pred, half = result["acc"][task], result["acc_half"][task]
            else:
                j = STATE_FIELDS.index(target[len("state."):])
                pred, half = result["state"][:, j], result["state_half"][:, j]
            frames.append(make_rows(units, target, mode, pred, pred - half, pred + half, self.n_train_transitions))
        return pd.concat(frames, ignore_index=True)

    # -- last step from the measured state ---------------------------------------------------------

    def _predict_last_step(self, units: pd.DataFrame, transitions: pd.DataFrame) -> pd.DataFrame:
        """One step from the measured source of the last edge, shifted by the measured
        source value, with the step's half width (gbdt._predict_last_step)."""
        n = len(units)
        trans = transitions.set_index("dst_node")
        ok = units["unit_id"].isin(trans.index).to_numpy()
        rows = np.flatnonzero(ok)
        nll = {t: _nan(n) for t in TEXT_SET_NAMES}
        nll_half = {t: _nan(n) for t in TEXT_SET_NAMES}
        d = {t: _nan(n) for t in TEXT_SET_NAMES}
        acc = {task: _nan(n) for task in TASKS}
        acc_half = {task: _nan(n) for task in TASKS}
        state = np.full((n, len(STATE_FIELDS)), np.nan)
        state_half = np.zeros((n, len(STATE_FIELDS)))
        if len(rows):
            sub = with_root_accuracy(trans.loc[units.loc[ok, "unit_id"]].reset_index(), acc0_map(units))
            X = self._step_features(sub)
            for t in TEXT_SET_NAMES:
                med, lo, hi = self._predict(self.step_models[f"nll.{t}"], X)
                src = sub[f"src.nll_{t}"].to_numpy(dtype=float)
                nll[t][rows] = src + med
                d[t][rows] = (src - sub[f"y0_{t}"].to_numpy(dtype=float)) + med
                nll_half[t][rows] = np.abs(hi - lo) / 2.0
            for task in TASKS:
                med, lo, hi = self._predict(self.step_models[f"acc.{task}"], X)
                acc[task][rows] = sub[f"src.acc_{task}"].to_numpy(dtype=float) + med
                acc_half[task][rows] = np.abs(hi - lo) / 2.0
            prefixes = [json.loads(p) for p in sub["prefix_json"]]
            stateful = np.array([p[-1].get("op") != "quant" for p in prefixes], dtype=bool)
            if stateful.any():
                src_state = np.column_stack([sub[f"src.{f}"].to_numpy(dtype=float) for f in STATE_FIELDS])
                delta = self._decode(self.pca, self.component_models, X[stateful])
                srows = rows[stateful]
                state[srows] = src_state[stateful]
                state[np.ix_(srows, PRED_IDX)] = src_state[np.ix_(np.flatnonzero(stateful), PRED_IDX)] + delta
                state_half[np.ix_(srows, PRED_IDX)] = self.state_half
                for i, prefix in zip(srows, (p for p, s in zip(prefixes, stateful) if s)):
                    rule = self._rule_sparsity(prefix)
                    if rule is not None:
                        state[i, SPARSITY_IDX] = rule
        result = {"d": d, "nll": nll, "nll_half": nll_half,
                  "acc": acc, "acc_half": acc_half, "state": state, "state_half": state_half}
        return self._rows(units, result, "last_step_measured")

    # -- predict -------------------------------------------------------------------------------------

    def _score_subset(self, score_units: pd.DataFrame) -> pd.DataFrame:
        """In smoke mode the first `smoke_units` main units by id; otherwise every score unit."""
        if not self.smoke:
            return score_units
        main = score_units[~score_units["tag_cpt"]].sort_values("unit_id", kind="mergesort")
        return main.head(self.smoke_units).reset_index(drop=True)

    def predict(self, score_units, transitions, mode) -> pd.DataFrame:
        units = self._score_subset(score_units).reset_index(drop=True)
        self._phase = "rollout" if mode != "last_step_measured" else "last_step"
        if mode in ("one_shot", "rollout"):
            # The one-shot rows of a stepwise model are its rollout from the measured root.
            key = tuple(units["unit_id"])
            if key not in self._rollout_cache:
                self._rollout_cache = {key: self._rollout(units, record_trace=True)}
            frame = self._rows(units, self._rollout_cache[key], mode)
        else:
            frame = self._predict_last_step(units, transitions)
        self._record_timing()
        return frame
