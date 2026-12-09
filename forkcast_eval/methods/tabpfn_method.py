"""Method 6: TabPFN (spec section 6.6).

Same features as GBDT, the four effect targets in `one_shot` mode, quantile
output for the interval, `n_estimators` in (4, 8) selected by inner
cross-validation on `d_c4`. The `tabpfn` package and `torch` are imported only
when the method is used, so the rest of the package runs without them. The
method is meant to run on the GPU target of the build prompt; on CPU every
predict call takes minutes.

Variants: `tabpfn:fullstate` adds the full-state targets (the `full_state`
switch of section 6.6 under its own name, so the `tabpfn` file is kept), and
`tabpfn:stepwise` is the one-step world model of `tabpfn_stepwise.py`.
`tabpfn:llm` appends the LLM features of `tabpfn_llm.py`.
`tabpfn:finetuned` fine-tunes the weights first (`tabpfn_finetune.py`).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .. import features as F
from ..predictions import EFFECT_TARGETS, FULL_STATE_TARGETS, make_rows, root_column, truth_column
from . import tabpfn_llm as LLM
from .base import Method

PINNED_VERSION = "10.3.0"
CHECKPOINT = "tabpfn-v2-regressor.ckpt"
MAX_ROWS = 10_000
QUANTILES = [0.1, 0.5, 0.9]
DEFAULT_GRID = (4, 8)
# Variant parts that select a TabPFN model rather than a feature set. They come
# first in the name (`tabpfn:stepwise:with_history`), because the name sets the
# results folder. `stepwise` is the one-step world model of `tabpfn_stepwise.py`;
# `fullstate` is this one-shot model with the full-state targets (spec 6.6).
# `finetuned` is this one-shot model with fine-tuned weights (tabpfn_finetune.py).
MODEL_PARTS = ("stepwise", "fullstate", "finetuned")


def split_variant(variant: str) -> tuple[str, str]:
    """Split a variant such as `stepwise:with_history` into the model part
    (`stepwise`, `fullstate` or empty) and the feature parts that
    `features.variant_modes` reads."""
    parts = [p for p in variant.split(":") if p]
    model = [p for p in parts if p in MODEL_PARTS]
    if len(model) > 1:
        raise ValueError(f"tabpfn variant parts {model} do not combine")
    if model and parts[0] != model[0]:
        raise ValueError(f"the tabpfn variant part {model[0]} comes first, as in tabpfn:{model[0]}:with_history")
    return (model[0] if model else ""), ":".join(p for p in parts if p not in MODEL_PARTS)


def _import_tabpfn():
    try:
        import tabpfn  # noqa: F401
        from tabpfn import TabPFNRegressor
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"tabpfn {PINNED_VERSION} and torch are not installed in this environment; "
            "method 6 runs on the GPU target (build log, step 9)"
        ) from exc
    return tabpfn, TabPFNRegressor


def _device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:  # pragma: no cover
        return "cpu"


class TabPFNMethod(Method):
    name = "tabpfn"
    provides_oof = True

    def __new__(cls, method_config: dict[str, Any] | None = None, variant: str = ""):
        # `tabpfn:stepwise` is a separate class in its own module.
        if cls is TabPFNMethod and split_variant(variant)[0] == "stepwise":
            from .tabpfn_stepwise import TabPFNStepwise

            return super().__new__(TabPFNStepwise)
        return super().__new__(cls)

    def __init__(self, method_config: dict[str, Any] | None = None, variant: str = ""):
        super().__init__(method_config, variant)
        self.model_part, feature_parts = split_variant(variant)
        feature_parts, llm_spec = LLM.split_llm_parts(feature_parts, self.model_part)
        self.state_mode, self.history_mode = F.variant_modes(feature_parts)
        self.llm = LLM.LLMFeatures(self.method_config, llm_spec) if llm_spec else None
        if self.llm is not None:
            self.notes["llm_features"] = self.llm.info
        cfg = self.method_config
        self.grid = [int(n) for n in (cfg.get("n_estimators_grid") or DEFAULT_GRID)]
        self.model_path = cfg.get("model_path", CHECKPOINT)
        self.requested_device = str(cfg.get("device", "auto"))
        self.full_state = bool(cfg.get("full_state", False)) or self.model_part == "fullstate"
        self.targets = list(EFFECT_TARGETS) + (list(FULL_STATE_TARGETS) if self.full_state else [])
        self.modes = ["one_shot"]
        self.compute = "gpu"
        self.models: dict[str, Any] = {}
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

    def _regressor(self, n_estimators: int, seed: int):
        _tabpfn, TabPFNRegressor = _import_tabpfn()
        kwargs: dict[str, Any] = {"n_estimators": n_estimators, "device": self.device, "random_state": seed,
                                  "ignore_pretraining_limits": True}
        if self.model_path:
            kwargs["model_path"] = self.model_path
        return TabPFNRegressor(**kwargs)

    def _subsample(self, X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, int]:
        if len(y) <= MAX_ROWS:
            return X, y, 0
        idx = np.sort(rng.choice(len(y), size=MAX_ROWS, replace=False))
        return X[idx], y[idx], int(len(y) - MAX_ROWS)

    def _fit_predict_quantiles(self, X_train, y_train, X_test, n_estimators: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        model = self._regressor(n_estimators, seed)
        model.fit(X_train, y_train)
        q = model.predict(X_test, output_type="quantiles", quantiles=QUANTILES)
        return np.asarray(q[1], dtype=float), np.asarray(q[0], dtype=float), np.asarray(q[2], dtype=float)

    def _inner_masks(self, units: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        ids = units["unit_id"].to_numpy()
        masks = []
        for fold in self.inner_folds:
            train = np.isin(ids, np.asarray(fold["train_units"]))
            score = np.isin(ids, np.asarray(fold["score_units"]))
            if train.sum() >= 2 and score.sum() >= 1:
                masks.append((train, score))
        return masks

    # -- interface -----------------------------------------------------------------------

    def fit(self, train_units, train_transitions, config, rng) -> None:
        if self.model_cards is None:
            raise RuntimeError("TabPFN needs the model cards; the runner sets them")
        tabpfn, _ = _import_tabpfn()
        if self.llm is not None:
            self.llm.fit(train_units, self.model_cards, config, getattr(self, "split", None), getattr(self, "fold", None))
        self.device = _device(self.requested_device)
        seed = int(config["seed"])
        X = self._features(train_units)
        finetune_info = None
        if self.model_part == "finetuned":
            from .tabpfn_finetune import finetune

            self.model_path, finetune_info = finetune(self, X, train_units, config)
        parents = train_units["parent"].to_numpy()
        unit_ids = train_units["unit_id"].to_numpy()
        masks = self._inner_masks(train_units)
        y_c4 = self._target_values(train_units, "d_c4")
        ok = np.isfinite(y_c4)

        # Selection of n_estimators on d_c4: mean over inner folds of the per-parent MAE.
        scores: dict[int, float] = {}
        oof: dict[int, dict[str, np.ndarray]] = {}
        for n in self.grid:
            fold_scores = []
            pred = np.full(len(y_c4), np.nan)
            lo = np.full(len(y_c4), np.nan)
            hi = np.full(len(y_c4), np.nan)
            for train, score in masks:
                tr = train & ok
                if tr.sum() < 2 or score.sum() == 0:
                    continue
                Xtr, ytr, _ = self._subsample(X[tr], y_c4[tr], rng)
                p, l, h = self._fit_predict_quantiles(Xtr, ytr, X[score], n, seed)
                pred[score], lo[score], hi[score] = p, l, h
                sc = score & ok
                err = np.abs(pred[sc] - y_c4[sc])
                fold_scores.append(float(pd.Series(err).groupby(parents[sc]).mean().mean()))
            if fold_scores:
                scores[n] = float(np.mean(fold_scores))
                oof[n] = {"pred": pred, "q10": lo, "q90": hi}
        best = min(scores, key=scores.get) if scores else self.grid[0]
        if not scores:
            self.notes["selection"] = "no usable inner fold; first grid value"

        # Out-of-fold predictions for the other effect targets at the selected size.
        oof_frames = []
        for target in self.targets:
            y = self._target_values(train_units, target)
            if target == "d_c4" and best in oof:
                o = oof[best]
            else:
                o = {"pred": np.full(len(y), np.nan), "q10": np.full(len(y), np.nan), "q90": np.full(len(y), np.nan)}
                for train, score in masks:
                    tr = train & np.isfinite(y)
                    if tr.sum() < 2 or score.sum() == 0:
                        continue
                    Xtr, ytr, _ = self._subsample(X[tr], y[tr], rng)
                    p, l, h = self._fit_predict_quantiles(Xtr, ytr, X[score], best, seed)
                    o["pred"][score], o["q10"][score], o["q90"][score] = p, l, h
            scored = np.isfinite(o["pred"])
            if target in EFFECT_TARGETS and scored.any():
                oof_frames.append(pd.DataFrame({"unit_id": unit_ids[scored], "target": target, "mode": "one_shot",
                                                "pred": o["pred"][scored], "q10": o["q10"][scored], "q90": o["q90"][scored]}))
            # Final model on the full training side.
            fin = np.isfinite(y)
            Xtr, ytr, dropped = self._subsample(X[fin], y[fin], rng)
            model = self._regressor(best, seed)
            model.fit(Xtr, ytr)
            self.models[target] = model
            if dropped:
                self.notes[f"{target}_rows_subsampled_away"] = dropped
        self.oof = pd.concat(oof_frames, ignore_index=True) if oof_frames else None
        self.n_train = int(len(train_units))
        self.selected_hyperparameters = {
            "one_shot": {"n_estimators": best, "grid_scores": {str(k): v for k, v in scores.items()}, "device": self.device,
                         "state_mode": self.state_mode, "history_mode": self.history_mode, "n_features": int(X.shape[1]),
                         "package_version": getattr(tabpfn, "__version__", "unknown"), "pinned_version": PINNED_VERSION,
                         "checkpoint": self.model_path},
        }
        if finetune_info is not None:
            self.selected_hyperparameters["finetune"] = finetune_info
        self.compute = "gpu" if self.device.startswith("cuda") else "cpu"

    def predict(self, score_units, transitions, mode) -> pd.DataFrame:
        X = self._features(score_units)
        frames = []
        for target in self.targets:
            q = self.models[target].predict(X, output_type="quantiles", quantiles=QUANTILES)
            pred, lo, hi = (np.asarray(q[i], dtype=float) for i in (1, 0, 2))
            root = np.zeros(len(score_units)) if target in EFFECT_TARGETS else score_units[root_column(target)].to_numpy(dtype=float)
            frames.append(make_rows(score_units, target, mode, root + pred, root + lo, root + hi, self.n_train))
        return pd.concat(frames, ignore_index=True)
