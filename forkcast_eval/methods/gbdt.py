"""Method 4: gradient-boosted trees (spec section 6.4).

One-shot models for the four effect targets, with inner 5-fold hyperparameter
selection on `d_c4`, early stopping, quantile models for the interval, and the
LightGBM backend with a scikit-learn fallback. Full-state targets and the
one-step models for rollout and last step are enabled by the method config
(`full_state`, `one_step`) and built in later steps. `gbdt:llm` appends the
LLM features of `tabpfn_llm.py` to the one-shot features.
"""

from __future__ import annotations

import json
import math
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from .. import features as F
from ..predictions import EFFECT_TARGETS, FULL_STATE_TARGETS, make_rows, root_column, truth_column
from . import tabpfn_llm as LLM
from .base import Method

FIXED_PARAMS: dict[str, Any] = {
    "boosting_type": "gbdt",
    "num_threads": 8,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
    "feature_fraction": 0.8,
}
DEFAULT_GRID: list[dict[str, Any]] = [
    {"num_leaves": nl, "learning_rate": lr, "min_child_samples": mcs, "lambda_l2": l2}
    for nl, lr, mcs, l2 in product((7, 15, 31), (0.03, 0.1), (5, 20), (0, 1))
]
DEFAULT_POINT: dict[str, Any] = {"num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 20, "lambda_l2": 0}
MAX_ROUNDS = 2000
EARLY_STOPPING = 50
QUANTILES = (0.1, 0.9)


def _has_lightgbm() -> bool:
    try:
        import lightgbm  # noqa: F401

        return True
    except ImportError:
        return False


class Booster:
    """One fitted model behind a common interface for the two backends."""

    def __init__(self, backend: str, objective: str, alpha: float | None, point: dict[str, Any], seed: int,
                 max_rounds: int, early_stopping: int, num_threads: int = 8):
        self.backend = backend
        self.objective = objective
        self.alpha = alpha
        self.point = dict(point)
        self.seed = seed
        self.max_rounds = max_rounds
        self.early_stopping = early_stopping
        self.num_threads = num_threads
        self.model: Any = None
        self.best_iteration: int | None = None
        self.notes: dict[str, Any] = {}

    def _lgb_params(self) -> dict[str, Any]:
        params = dict(FIXED_PARAMS)
        # With `deterministic: true` LightGBM gives the same model for any thread
        # count, so the count is a compute setting (see the build log).
        params["num_threads"] = int(self.num_threads)
        params.update(self.point)
        params["seed"] = self.seed
        params["objective"] = self.objective
        if self.alpha is not None:
            params["alpha"] = self.alpha
        params["metric"] = "l1" if self.objective == "regression_l1" else "quantile"
        return params

    def fit(self, X: np.ndarray, y: np.ndarray, X_valid: np.ndarray | None = None, y_valid: np.ndarray | None = None,
            n_rounds: int | None = None) -> "Booster":
        if self.backend == "lightgbm":
            import lightgbm as lgb

            params = self._lgb_params()
            dtrain = lgb.Dataset(X, label=y, free_raw_data=False, params={"verbosity": -1})
            if X_valid is not None and n_rounds is None:
                dvalid = lgb.Dataset(X_valid, label=y_valid, reference=dtrain, free_raw_data=False, params={"verbosity": -1})
                self.model = lgb.train(params, dtrain, num_boost_round=self.max_rounds, valid_sets=[dvalid],
                                       callbacks=[lgb.early_stopping(self.early_stopping, verbose=False), lgb.log_evaluation(0)])
                self.best_iteration = int(self.model.best_iteration) if self.model.best_iteration else int(self.max_rounds)
            else:
                rounds = int(n_rounds) if n_rounds is not None else self.max_rounds
                self.model = lgb.train(params, dtrain, num_boost_round=max(1, rounds), callbacks=[lgb.log_evaluation(0)])
                self.best_iteration = rounds
            return self
        from sklearn.ensemble import HistGradientBoostingRegressor
        import inspect

        kwargs: dict[str, Any] = {
            "loss": "absolute_error" if self.objective == "regression_l1" else "quantile",
            "max_leaf_nodes": int(self.point["num_leaves"]),
            "min_samples_leaf": int(self.point["min_child_samples"]),
            "l2_regularization": float(self.point["lambda_l2"]),
            "learning_rate": float(self.point["learning_rate"]),
            "random_state": self.seed,
        }
        if self.alpha is not None:
            kwargs["quantile"] = self.alpha
        if "max_features" in inspect.signature(HistGradientBoostingRegressor.__init__).parameters:
            kwargs["max_features"] = FIXED_PARAMS["feature_fraction"]
        else:
            self.notes["feature_fraction_unsupported"] = True
        if X_valid is not None and n_rounds is None:
            # The scikit-learn estimator cannot take an external validation set. The
            # inner score fold is appended and selected through an internal split
            # of the same size, which approximates the manual split of the spec.
            Xall = np.vstack([X, X_valid])
            yall = np.concatenate([y, y_valid])
            frac = len(X_valid) / len(Xall)
            kwargs.update({"max_iter": self.max_rounds, "early_stopping": True, "validation_fraction": frac,
                           "n_iter_no_change": self.early_stopping})
            self.model = HistGradientBoostingRegressor(**kwargs).fit(Xall, yall)
            self.best_iteration = int(self.model.n_iter_)
            self.notes["fallback_early_stopping"] = "internal_split"
        else:
            kwargs.update({"max_iter": max(1, int(n_rounds or self.max_rounds)), "early_stopping": False})
            self.model = HistGradientBoostingRegressor(**kwargs).fit(X, y)
            self.best_iteration = kwargs["max_iter"]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.backend == "lightgbm":
            return np.asarray(self.model.predict(X, num_iteration=self.best_iteration), dtype=float)
        return np.asarray(self.model.predict(X), dtype=float)


class GBDT(Method):
    name = "gbdt"
    provides_oof = True
    compute = "cpu"

    def __init__(self, method_config: dict[str, Any] | None = None, variant: str = ""):
        super().__init__(method_config, variant)
        feature_parts, llm_spec = LLM.split_llm_parts(variant)
        self.state_mode, self.history_mode = F.variant_modes(feature_parts)
        self.llm = LLM.LLMFeatures(self.method_config, llm_spec) if llm_spec else None
        if self.llm is not None:
            self.notes["llm_features"] = self.llm.info
            if self.method_config.get("one_step"):
                raise ValueError("gbdt:llm has one-shot features only; the one-step models take no LLM features")
        cfg = self.method_config
        backend = cfg.get("backend", "lightgbm")
        if backend == "lightgbm" and not _has_lightgbm():
            backend = "sklearn"
            self.notes["backend_fallback"] = "lightgbm not installed"
        self.backend = backend
        self.grid: list[dict[str, Any]] = list(cfg.get("grid") or DEFAULT_GRID)
        self.max_rounds = int(cfg.get("max_rounds", MAX_ROUNDS))
        self.early_stopping = int(cfg.get("early_stopping", EARLY_STOPPING))
        self.num_threads = int(cfg.get("num_threads", FIXED_PARAMS["num_threads"]))
        self.full_state = bool(cfg.get("full_state", False))
        self.one_step = bool(cfg.get("one_step", False))
        self.targets = list(EFFECT_TARGETS) + (list(FULL_STATE_TARGETS) if self.full_state else [])
        self.modes = ["one_shot"] + (["rollout", "last_step_measured"] if self.one_step else [])
        self.model_cards: pd.DataFrame | None = None
        self.models: dict[str, dict[str, Booster]] = {}
        self.n_train = 0

    # -- helpers --------------------------------------------------------------------

    def _features(self, units: pd.DataFrame) -> np.ndarray:
        if self.llm is not None:
            X, self.feature_names = self.llm.features(units, self.model_cards, self.history_mode, self.state_mode)
            return X
        X, self.feature_names = F.unit_features(units, self.model_cards, self.history_mode, self.state_mode)
        return X

    @staticmethod
    def _target_values(units: pd.DataFrame, target: str) -> np.ndarray:
        if target in EFFECT_TARGETS:
            return units[target].to_numpy(dtype=float)
        return units[truth_column(target)].to_numpy(dtype=float) - units[root_column(target)].to_numpy(dtype=float)

    @staticmethod
    def _fit_many(keys: list[str], fit_one) -> dict[str, Any]:
        """Fit independent targets one after the other. Training several LightGBM
        models from threads of one process crashes the library, so parallelism
        lives at the process level (folds and variants run as separate processes)."""
        return {k: fit_one(k) for k in keys}

    def _booster(self, objective: str, alpha: float | None, point: dict[str, Any], seed: int) -> Booster:
        return Booster(self.backend, objective, alpha, point, seed, self.max_rounds, self.early_stopping, self.num_threads)

    def _inner_masks(self, units: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        ids = units["unit_id"].to_numpy()
        masks = []
        for fold in self.inner_folds:
            train = np.isin(ids, np.asarray(fold["train_units"]))
            score = np.isin(ids, np.asarray(fold["score_units"]))
            if train.sum() >= 2 and score.sum() >= 1:
                masks.append((train, score))
        return masks

    def _select_point(self, X: np.ndarray, y: np.ndarray, parents: np.ndarray, masks: list, seed: int) -> tuple[dict[str, Any], dict[str, float]]:
        """Grid search on d_c4: mean over inner folds of the per-parent MAE."""
        scores: dict[str, float] = {}
        best_point, best_score = None, math.inf
        ok = np.isfinite(y)
        for point in self.grid:
            fold_scores = []
            for train, score in masks:
                tr = train & ok
                sc = score & ok
                if tr.sum() < 2 or sc.sum() == 0:
                    continue
                b = self._booster("regression_l1", None, point, seed).fit(X[tr], y[tr], X[sc], y[sc])
                err = np.abs(b.predict(X[sc]) - y[sc])
                fold_scores.append(float(pd.Series(err).groupby(parents[sc]).mean().mean()))
            if not fold_scores:
                continue
            s = float(np.mean(fold_scores))
            scores[json.dumps(point, sort_keys=True)] = s
            if s < best_score:
                best_score, best_point = s, point
        if best_point is None:
            best_point = dict(DEFAULT_POINT)
            self.notes["grid_search"] = "no usable inner fold; default point"
        return best_point, scores

    def _fit_target(self, X: np.ndarray, y: np.ndarray, masks: list, point: dict[str, Any], seed: int,
                    unit_ids: np.ndarray) -> tuple[dict[str, Booster], dict[str, Any], pd.DataFrame | None]:
        """Point and quantile models for one target: inner fits for the number of
        trees and the out-of-fold predictions, then the refit."""
        ok = np.isfinite(y)
        specs = {"point": ("regression_l1", None), "q10": ("quantile", QUANTILES[0]), "q90": ("quantile", QUANTILES[1])}
        best_iters: dict[str, list[int]] = {k: [] for k in specs}
        oof = {k: np.full(len(y), np.nan) for k in specs}
        for train, score in masks:
            tr = train & ok
            sc = score
            if tr.sum() < 2 or sc.sum() == 0:
                continue
            for key, (objective, alpha) in specs.items():
                valid = sc & ok
                if valid.sum() == 0:
                    continue
                b = self._booster(objective, alpha, point, seed).fit(X[tr], y[tr], X[valid], y[valid])
                best_iters[key].append(int(b.best_iteration))
                oof[key][sc] = b.predict(X[sc])
        models: dict[str, Booster] = {}
        info: dict[str, Any] = {"n_train": int(ok.sum()), "n_estimators": {}}
        for key, (objective, alpha) in specs.items():
            n_rounds = int(round(float(np.mean(best_iters[key])))) if best_iters[key] else 300
            if not best_iters[key]:
                self.notes.setdefault("no_inner_fold_for", []).append(key)
            models[key] = self._booster(objective, alpha, point, seed).fit(X[ok], y[ok], n_rounds=n_rounds)
            info["n_estimators"][key] = n_rounds
            info[f"best_iterations_{key}"] = best_iters[key]
        if masks:
            scored_rows = np.zeros(len(y), dtype=bool)
            for _train, score in masks:
                scored_rows |= score
            oof_frame = pd.DataFrame({"unit_id": unit_ids[scored_rows], "pred": oof["point"][scored_rows],
                                      "q10": oof["q10"][scored_rows], "q90": oof["q90"][scored_rows]})
        else:
            oof_frame = None
        return models, info, oof_frame

    # -- interface -----------------------------------------------------------------------

    def fit(self, train_units, train_transitions, config, rng) -> None:
        if self.model_cards is None:
            raise RuntimeError("GBDT needs the model cards; the runner sets them")
        seed = int(config["seed"])
        self._unit_parents: dict[str, str] | None = dict(zip(train_units["unit_id"], train_units["parent"]))
        if self.llm is not None:
            self.llm.fit(train_units, self.model_cards, config, getattr(self, "split", None), getattr(self, "fold", None))
        X = self._features(train_units)
        parents = train_units["parent"].to_numpy()
        unit_ids = train_units["unit_id"].to_numpy()
        masks = self._inner_masks(train_units)
        y_c4 = self._target_values(train_units, "d_c4")
        point, grid_scores = self._select_point(X, y_c4, parents, masks, seed)
        self.selected_hyperparameters = {"one_shot": {"grid_point": point, "grid_scores": grid_scores, "backend": self.backend,
                                                      "num_threads": self.num_threads,
                                                      "state_mode": self.state_mode, "history_mode": self.history_mode,
                                                      "n_features": int(X.shape[1]), "targets": {}}}
        oof_frames = []
        fitted = self._fit_many(self.targets, lambda target: self._fit_target(X, self._target_values(train_units, target), masks, point, seed, unit_ids))
        for target in self.targets:
            models, info, oof = fitted[target]
            self.models[target] = models
            self.selected_hyperparameters["one_shot"]["targets"][target] = info
            if oof is not None and target in EFFECT_TARGETS:
                oof_frames.append(oof.assign(target=target, mode="one_shot"))
        self.oof = pd.concat(oof_frames, ignore_index=True) if oof_frames else None
        self.n_train = int(len(train_units))
        if self.one_step:
            self._fit_one_step(train_transitions, config, seed)

    # -- one-step models (section 6.4, rollout and last step) ---------------------------------

    @staticmethod
    def _step_columns(field: str) -> tuple[str, str]:
        """Transition-table (dst, src) columns of a full-state field target."""
        if field.startswith("state."):
            f = field[len("state."):]
            return f"dst.{f}", f"src.{f}"
        if field.startswith("nll."):
            t = field[len("nll."):]
            return f"dst.nll_{t}", f"src.nll_{t}"
        task = field[len("acc."):]
        return f"dst.acc_{task}", f"src.acc_{task}"

    def _transition_inner_masks(self, trans: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Inner folds for transitions: a parent takes the inner fold of its score
        units when the folds are parent-level, else the parent permutation rule of
        section 4.6. Parents in no inner score set stay in every training set."""
        parents = trans["parent"].to_numpy()
        if self.model_cards is None:
            return []
        parent_fold: dict[str, int] = {}
        ambiguous = False
        for k, fold in enumerate(self.inner_folds):
            if self._unit_parents is None:
                break
            for p in {self._unit_parents.get(u) for u in fold["score_units"]} - {None}:
                if p in parent_fold and parent_fold[p] != k:
                    ambiguous = True
                parent_fold[p] = k
        if not parent_fold or ambiguous:
            from ..analyses.markov import parent_folds

            folds = parent_folds(parents)
            parent_fold = {p: int(f) for p, f in zip(parents, folds)}
        masks = []
        for k in sorted(set(parent_fold.values())):
            score = np.array([parent_fold.get(p, -1) == k for p in parents])
            train = ~score
            if score.sum() and train.sum() >= 2:
                masks.append((train, score))
        return masks

    def _fit_one_step(self, train_transitions: pd.DataFrame, config: dict, seed: int) -> None:
        trans = train_transitions[train_transitions["avail_src_state"] | (train_transitions["src_node"] == "root")].reset_index(drop=True)
        X, self.step_feature_names = F.transition_features(trans, self.model_cards, self.history_mode, self.state_mode)
        parents = trans["parent"].to_numpy()
        masks = self._transition_inner_masks(trans)
        y_c4 = (trans["dst.nll_c4"] - trans["src.nll_c4"]).to_numpy(dtype=float)
        point, grid_scores = self._select_point(X, y_c4, parents, masks, seed)
        self.step_models: dict[str, dict[str, Booster]] = {}
        info: dict[str, Any] = {"grid_point": point, "grid_scores": grid_scores, "n_transitions": int(len(trans)), "targets": {}}
        ids = trans["dst_node"].to_numpy()

        def fit_field(field: str):
            dst, src = self._step_columns(field)
            y = (trans[dst] - trans[src]).to_numpy(dtype=float)
            if np.isfinite(y).sum() < 2:
                return None, {"n_train": int(np.isfinite(y).sum()), "skipped": True}, None
            return self._fit_target(X, y, masks, point, seed, ids)

        fitted = self._fit_many(list(FULL_STATE_TARGETS), fit_field)
        for field in FULL_STATE_TARGETS:
            models, tinfo, _oof = fitted[field]
            info["targets"][field] = tinfo
            if models is not None:
                self.step_models[field] = models
        self.selected_hyperparameters["one_step"] = info
        self.n_train_transitions = int(len(trans))
        self.rollout_trace: list[dict[str, Any]] = []

    # -- rollout -------------------------------------------------------------------------------------

    def _rollout_unit(self, unit: pd.Series, program: list[dict], path: list[str]) -> dict[str, Any]:
        """Roll the one-step models from the measured root along the program."""
        import json as _json

        from .. import history as H

        root: dict[str, float] = {f"state.{f}": float(unit[f"s0.{f}"]) for f in F.STATE_FIELDS}
        root.update({f"nll.{t}": float(unit[f"y0_{t}"]) for t in F.TEXT_SET_NAMES})
        root.update({f"acc.{task}": float(unit[f"acc0_{task}"]) for task in F.TASKS})
        # Cumulative step deltas are tracked apart from the root value, so that a
        # one-step rollout gives the same effect as the last step from the root.
        cum: dict[str, float] = {k: 0.0 for k in root}
        state: dict[str, float] = dict(root)
        step_half: dict[str, list[float]] = {k: [] for k in state}
        quantized = False
        for k, action in enumerate(program, start=1):
            prefix = program[:k]
            hist = H.program_history(prefix, float(unit["h.eta0"]))
            row: dict[str, Any] = {"parent": unit["parent"], "family": unit["family"], "size_label": unit["size_label"], "seed": unit["seed"],
                                   "stage": unit["stage"], "stage_frac": unit["stage_frac"], "action_json": _json.dumps(action, sort_keys=True),
                                   "prefix_json": _json.dumps(prefix, sort_keys=True)}
            for f in F.STATE_FIELDS:
                row[f"src.{f}"] = state[f"state.{f}"] if not quantized else float("nan")
            for t in F.TEXT_SET_NAMES:
                row[f"src.nll_{t}"] = state[f"nll.{t}"]
                row[f"y0_{t}"] = float(unit[f"y0_{t}"])
            for task in F.TASKS:
                row[f"src.acc_{task}"] = state[f"acc.{task}"]
            for c in ("h.tokens_seen", "h.tokens_seen_source", "h.current_lr", "h.eta0", "h.eta0_source"):
                row[c] = unit[c]
            row.update(hist)
            frame = pd.DataFrame([row])
            Xk, _ = F.transition_features(frame, self.model_cards, self.history_mode, self.state_mode)
            for field, models in self.step_models.items():
                if quantized and field.startswith("state."):
                    continue
                delta = float(models["point"].predict(Xk)[0])
                lo = float(models["q10"].predict(Xk)[0])
                hi = float(models["q90"].predict(Xk)[0])
                cum[field] += delta
                state[field] = root[field] + cum[field]
                # Absolute half width: the two quantile models may cross on a few rows.
                step_half[field].append(abs(hi - lo) / 2.0)
            if action.get("op") == "quant":
                quantized = True
                for f in F.STATE_FIELDS:
                    state[f"state.{f}"] = float("nan")
                    cum[f"state.{f}"] = float("nan")
            self.rollout_trace.append({"unit_id": unit["unit_id"], "parent": unit["parent"], "step": k, "node_id": path[k - 1],
                                       **{f: state[f] for f in state}})
        # math.hypot is the root sum of squares and is exact for a single step, so a
        # one-step rollout has the same bounds as the last step from the root.
        half = {k: (math.hypot(*v) if v else 0.0) for k, v in step_half.items()}
        return {"state": state, "cum": cum, "half": half, "step_half": step_half}

    def _predict_rollout(self, score_units: pd.DataFrame) -> pd.DataFrame:
        import json as _json

        n = len(score_units)
        preds = {t: np.full(n, np.nan) for t in self.targets}
        halves = {t: np.full(n, np.nan) for t in self.targets}
        for i in range(n):
            unit = score_units.iloc[i]
            program = _json.loads(unit["program_json"])
            path = _json.loads(unit["path_json"])
            result = self._rollout_unit(unit, program, path)
            for target in self.targets:
                if target in EFFECT_TARGETS:
                    t = target[2:]
                    preds[target][i] = result["cum"][f"nll.{t}"]
                    halves[target][i] = result["half"][f"nll.{t}"]
                elif target in result["state"]:
                    preds[target][i] = result["state"][target]
                    halves[target][i] = result["half"][target]
        frames = []
        for target in self.targets:
            frames.append(make_rows(score_units, target, "rollout", preds[target], preds[target] - halves[target], preds[target] + halves[target], self.n_train_transitions))
        return pd.concat(frames, ignore_index=True)

    def _predict_last_step(self, score_units: pd.DataFrame, transitions: pd.DataFrame) -> pd.DataFrame:
        n = len(score_units)
        frames = []
        trans = transitions.set_index("dst_node")
        ok = score_units["unit_id"].isin(trans.index).to_numpy()
        sub = trans.loc[score_units.loc[ok, "unit_id"]].reset_index()
        X = F.transition_features(sub, self.model_cards, self.history_mode, self.state_mode)[0] if len(sub) else None
        for target in self.targets:
            pred = np.full(n, np.nan)
            q10 = np.full(n, np.nan)
            q90 = np.full(n, np.nan)
            field = f"nll.{target[2:]}" if target in EFFECT_TARGETS else target
            if X is not None and field in self.step_models:
                _dst, src = self._step_columns(field)
                base = sub[src].to_numpy(dtype=float)
                if target in EFFECT_TARGETS:
                    base = base - sub[f"y0_{target[2:]}"].to_numpy(dtype=float)
                models = self.step_models[field]
                delta = models["point"].predict(X)
                # The step quantile models give the half width of the step, as in the
                # rollout rule, so a one-step rollout and the last step from the
                # measured root give identical rows.
                half = np.abs(models["q90"].predict(X) - models["q10"].predict(X)) / 2.0
                pred[ok] = base + delta
                q10[ok] = base + delta - half
                q90[ok] = base + delta + half
            frames.append(make_rows(score_units, target, "last_step_measured", pred, q10, q90, self.n_train_transitions))
        return pd.concat(frames, ignore_index=True)

    def predict(self, score_units, transitions, mode) -> pd.DataFrame:
        if mode == "rollout":
            return self._predict_rollout(score_units)
        if mode == "last_step_measured":
            return self._predict_last_step(score_units, transitions)
        X = self._features(score_units)
        frames = []
        for target in self.targets:
            models = self.models[target]
            delta = models["point"].predict(X)
            q10 = models["q10"].predict(X)
            q90 = models["q90"].predict(X)
            root = np.zeros(len(score_units)) if target in EFFECT_TARGETS else score_units[root_column(target)].to_numpy(dtype=float)
            frames.append(make_rows(score_units, target, mode, root + delta, root + q10, root + q90, self.n_train))
        return pd.concat(frames, ignore_index=True)
