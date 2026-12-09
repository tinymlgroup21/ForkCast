"""Methods 1 to 3: parent copy, program mean, action mean, lookup (spec
sections 6.1 to 6.3)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from ..predictions import (
    ACC_TARGETS, EFFECT_TARGETS, FULL_STATE_TARGETS, NLL_TARGETS, STATE_TARGETS, make_rows, root_column, truth_column,
)
from .base import Method


def _percentiles(values: np.ndarray) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(values, 10, method="linear")), float(np.percentile(values, 90, method="linear"))


def _delta_column(target: str) -> str | None:
    """Unit-table column holding `truth - root` for a full-state target."""
    if target in EFFECT_TARGETS:
        return target
    if target.startswith("nll."):
        return "d_" + target[len("nll."):]
    if target.startswith("acc."):
        return "dacc_" + target[len("acc."):]
    return None


def _unit_deltas(units: pd.DataFrame, target: str) -> np.ndarray:
    """`truth - root` per training unit for any target (NaN where unavailable)."""
    col = _delta_column(target)
    if col is not None:
        return units[col].to_numpy(dtype=float)
    truth = units[truth_column(target)].to_numpy(dtype=float)
    root = units[root_column(target)].to_numpy(dtype=float)
    return truth - root


def _root_values(score: pd.DataFrame, target: str) -> np.ndarray:
    if target in EFFECT_TARGETS:
        return np.zeros(len(score))
    return score[root_column(target)].to_numpy(dtype=float)


def _step_delta_column(target: str) -> tuple[str, str]:
    """Transition-table columns (dst, src) of a target."""
    if target in EFFECT_TARGETS or target.startswith("nll."):
        t = target.split("_", 1)[1] if target in EFFECT_TARGETS else target[len("nll."):]
        return f"dst.nll_{t}", f"src.nll_{t}"
    if target.startswith("state."):
        f = target[len("state."):]
        return f"dst.{f}", f"src.{f}"
    if target.startswith("acc."):
        task = target[len("acc."):]
        return f"dst.acc_{task}", f"src.acc_{task}"
    raise ValueError(target)


def _measured_source(trans: pd.DataFrame, target: str) -> np.ndarray:
    """The measured value at the node before the last action: `src.*` or, for an
    effect target, `src.nll - y0`."""
    _dst, src = _step_delta_column(target)
    values = trans[src].to_numpy(dtype=float)
    if target in EFFECT_TARGETS:
        t = target.split("_", 1)[1]
        values = values - trans[f"y0_{t}"].to_numpy(dtype=float)
    return values


class TrivialBase(Method):
    targets = list(EFFECT_TARGETS) + list(FULL_STATE_TARGETS)
    min_match = 8

    def _interval_from_matches(self, target: str, pred: np.ndarray, matched: list[np.ndarray], min_match: int) -> tuple[np.ndarray, np.ndarray]:
        """Empirical percentiles of the matched values when enough match, else the
        global residual percentiles around `pred`."""
        q10 = np.full(len(pred), np.nan)
        q90 = np.full(len(pred), np.nan)
        fb10, fb90 = self.fallback_interval(target, pred)
        for i, values in enumerate(matched):
            values = values[np.isfinite(values)] if values is not None else np.array([])
            if values.size >= min_match:
                q10[i], q90[i] = _percentiles(values)
            else:
                q10[i], q90[i] = fb10[i], fb90[i]
        return q10, q90


class ParentCopy(TrivialBase):
    """Method 1: predict no change (section 6.1)."""

    name = "parent_copy"
    modes = ["one_shot", "rollout", "last_step_measured"]

    def fit(self, train_units, train_transitions, config, rng) -> None:
        self.unit_percentiles: dict[str, tuple[float, float, int]] = {}
        for target in self.targets:
            deltas = _unit_deltas(train_units, target)
            q10, q90 = _percentiles(deltas)
            self.unit_percentiles[target] = (q10, q90, int(np.isfinite(deltas).sum()))
        self.step_percentiles: dict[str, tuple[float, float, int]] = {}
        for target in self.targets:
            dst, src = _step_delta_column(target)
            steps = (train_transitions[dst] - train_transitions[src]).to_numpy(dtype=float)
            q10, q90 = _percentiles(steps)
            self.step_percentiles[target] = (q10, q90, int(np.isfinite(steps).sum()))

    def predict(self, score_units, transitions, mode) -> pd.DataFrame:
        frames = []
        if mode in ("one_shot", "rollout"):
            for target in self.targets:
                pred = _root_values(score_units, target)
                q10, q90, n = self.unit_percentiles[target]
                frames.append(make_rows(score_units, target, mode, pred, pred + q10, pred + q90, n))
        else:
            trans = transitions.set_index("dst_node")
            ok = score_units["unit_id"].isin(trans.index).to_numpy()
            for target in self.targets:
                pred = np.full(len(score_units), np.nan)
                src = _measured_source(trans.loc[score_units.loc[ok, "unit_id"]], target)
                pred[ok] = src
                q10, q90, n = self.step_percentiles[target]
                frames.append(make_rows(score_units, target, mode, pred, pred + q10, pred + q90, n))
        return pd.concat(frames, ignore_index=True)


class ProgramMean(TrivialBase):
    """Method 2a: mean effect of the same program on the training side (section 6.2)."""

    name = "program_mean"
    modes = ["one_shot"]
    key_columns = ["program_json"]
    min_match = 8

    def fit(self, train_units, train_transitions, config, rng) -> None:
        self.groups: dict[tuple, dict[str, np.ndarray]] = {}
        keys = list(zip(*[train_units[c] for c in self.key_columns]))
        deltas = {t: _unit_deltas(train_units, t) for t in self.targets}
        index: dict[tuple, list[int]] = {}
        for i, key in enumerate(keys):
            index.setdefault(key, []).append(i)
        for key, rows in index.items():
            self.groups[key] = {t: deltas[t][rows] for t in self.targets}

    def _match(self, score_units: pd.DataFrame) -> list[tuple]:
        return list(zip(*[score_units[c] for c in self.key_columns]))

    def predict(self, score_units, transitions, mode) -> pd.DataFrame:
        frames = []
        keys = self._match(score_units)
        for target in self.targets:
            root = _root_values(score_units, target)
            pred = np.full(len(score_units), np.nan)
            n_train = np.zeros(len(score_units))
            matched: list[np.ndarray | None] = []
            for i, key in enumerate(keys):
                values = self.groups.get(key, {}).get(target)
                if values is None:
                    matched.append(None)
                    continue
                finite = values[np.isfinite(values)]
                matched.append(finite)
                n_train[i] = finite.size
                if finite.size:
                    pred[i] = root[i] + finite.mean()
            q10, q90 = self._interval_from_matches(target, pred - root, matched, self.min_match)
            frames.append(make_rows(score_units, target, mode, pred, root + q10, root + q90, n_train))
        return pd.concat(frames, ignore_index=True)


class Lookup(ProgramMean):
    """Method 3: mean effect of the same program, size and stage on other seeds (section 6.3)."""

    name = "lookup"
    key_columns = ["program_json", "size_label", "stage"]
    min_match = 4


class ActionMean(TrivialBase):
    """Method 2b: mean effect of the same last action (section 6.2)."""

    name = "action_mean"
    modes = ["one_shot", "last_step_measured"]
    min_match = 8

    @staticmethod
    def _last_action_json(units: pd.DataFrame) -> list[str]:
        return [json.dumps(json.loads(pj)[-1], sort_keys=True) for pj in units["program_json"]]

    def fit(self, train_units, train_transitions, config, rng) -> None:
        self.unit_groups: dict[str, dict[str, np.ndarray]] = {}
        keys = self._last_action_json(train_units)
        deltas = {t: _unit_deltas(train_units, t) for t in self.targets}
        index: dict[str, list[int]] = {}
        for i, key in enumerate(keys):
            index.setdefault(key, []).append(i)
        for key, rows in index.items():
            self.unit_groups[key] = {t: deltas[t][rows] for t in self.targets}
        self.step_groups: dict[str, dict[str, np.ndarray]] = {}
        tindex: dict[str, list[int]] = {}
        for i, key in enumerate(train_transitions["action_json"]):
            tindex.setdefault(key, []).append(i)
        for key, rows in tindex.items():
            sub = train_transitions.iloc[rows]
            group = {}
            for target in self.targets:
                dst, src = _step_delta_column(target)
                group[target] = (sub[dst] - sub[src]).to_numpy(dtype=float)
            self.step_groups[key] = group

    def predict(self, score_units, transitions, mode) -> pd.DataFrame:
        frames = []
        keys = self._last_action_json(score_units)
        if mode == "one_shot":
            for target in self.targets:
                root = _root_values(score_units, target)
                groups = self.unit_groups if target in EFFECT_TARGETS else self.step_groups
                pred = np.full(len(score_units), np.nan)
                n_train = np.zeros(len(score_units))
                matched: list[np.ndarray | None] = []
                for i, key in enumerate(keys):
                    values = groups.get(key, {}).get(target)
                    if values is None:
                        matched.append(None)
                        continue
                    finite = values[np.isfinite(values)]
                    matched.append(finite)
                    n_train[i] = finite.size
                    if finite.size:
                        pred[i] = root[i] + finite.mean()
                q10, q90 = self._interval_from_matches(target, pred - root, matched, self.min_match)
                frames.append(make_rows(score_units, target, mode, pred, root + q10, root + q90, n_train))
        else:
            trans = transitions.set_index("dst_node")
            ok = score_units["unit_id"].isin(trans.index).to_numpy()
            sub = trans.loc[score_units.loc[ok, "unit_id"]]
            for target in self.targets:
                base = np.full(len(score_units), np.nan)
                base[ok] = _measured_source(sub, target)
                pred = np.full(len(score_units), np.nan)
                n_train = np.zeros(len(score_units))
                matched: list[np.ndarray | None] = []
                for i, key in enumerate(keys):
                    values = self.step_groups.get(key, {}).get(target) if ok[i] else None
                    if values is None:
                        matched.append(None)
                        continue
                    finite = values[np.isfinite(values)]
                    matched.append(finite)
                    n_train[i] = finite.size
                    if finite.size:
                        pred[i] = base[i] + finite.mean()
                q10, q90 = self._interval_from_matches(target, pred - base, matched, self.min_match)
                frames.append(make_rows(score_units, target, mode, pred, base + q10, base + q90, n_train))
        return pd.concat(frames, ignore_index=True)
