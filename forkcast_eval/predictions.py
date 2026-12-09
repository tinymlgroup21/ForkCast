"""Prediction frames, prediction files, validation, the label firewall and the
optional conformal adjustment (spec sections 6 (common rules) and 7).

A prediction file holds one row per (unit, target, mode) for every score unit
of a split and fold. Methods return partial frames; `finalize_frame` adds the
missing rows as unavailable, applies the widening rule and sorts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import results_root
from .loader import RUNTIME_FIELDS, STATE_FIELDS, TASKS, TEXT_SET_NAMES
from .tableio import Schema, apply_schema, read_csv, write_csv
from .tables_build import TRANSITION_COLUMNS, UNIT_COLUMNS

EFFECT_TARGETS: tuple[str, ...] = tuple(f"d_{t}" for t in TEXT_SET_NAMES)
STATE_TARGETS: tuple[str, ...] = tuple(f"state.{f}" for f in STATE_FIELDS)
NLL_TARGETS: tuple[str, ...] = tuple(f"nll.{t}" for t in TEXT_SET_NAMES)
ACC_TARGETS: tuple[str, ...] = tuple(f"acc.{task}" for task in TASKS)
RUNTIME_TARGETS: tuple[str, ...] = tuple(f"runtime.{f}" for f in RUNTIME_FIELDS)
FULL_STATE_TARGETS: tuple[str, ...] = STATE_TARGETS + NLL_TARGETS + ACC_TARGETS
ALL_TARGETS: tuple[str, ...] = EFFECT_TARGETS + FULL_STATE_TARGETS + RUNTIME_TARGETS
MODES: tuple[str, ...] = ("one_shot", "rollout", "last_step_measured")

PRED_SCHEMA: Schema = [
    ("unit_id", "str"), ("parent", "str"), ("split", "str"), ("fold", "str"), ("method", "str"),
    ("target", "str"), ("mode", "str"), ("pred", "float"), ("q10", "float"), ("q90", "float"),
    ("available", "bool"), ("n_train", "int"),
]
PRED_COLUMNS: list[str] = [c for c, _ in PRED_SCHEMA]


class PredictionError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Target helpers: which unit-table column measures a target
# ---------------------------------------------------------------------------

def truth_column(target: str) -> str | None:
    """Unit-table column holding the measured value of a target, or None."""
    if target in EFFECT_TARGETS:
        return target
    if target.startswith("state."):
        return "sn." + target[len("state."):]
    if target.startswith("nll."):
        return "y_" + target[len("nll."):]
    if target.startswith("acc."):
        return "acc_" + target[len("acc."):]
    if target.startswith("runtime."):
        return "rtn." + target[len("runtime."):]
    return None


def truth_available_column(target: str) -> str | None:
    if target in EFFECT_TARGETS:
        return "avail_" + target
    if target.startswith("state."):
        return "avail_sn"
    if target.startswith("nll."):
        return "avail_d_" + target[len("nll."):]
    if target.startswith("acc."):
        return "avail_acc_" + target[len("acc."):]
    if target.startswith("runtime."):
        return "avail_rtn"
    return None


def root_column(target: str) -> str | None:
    """Unit-table column with the root value a full-state target is relative to."""
    if target.startswith("state."):
        return "s0." + target[len("state."):]
    if target.startswith("nll."):
        return "y0_" + target[len("nll."):]
    if target.startswith("acc."):
        return "acc0_" + target[len("acc."):]
    if target.startswith("runtime."):
        return "rt0." + target[len("runtime."):]
    return None


def text_set_of(target: str) -> str | None:
    for t in TEXT_SET_NAMES:
        if target in (f"d_{t}", f"nll.{t}"):
            return t
    return None


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def method_dirname(method: str) -> str:
    return method.replace(":", "__")


def method_from_dirname(dirname: str) -> str:
    return dirname.replace("__", ":")


def prediction_dir(config: dict, split: str, method: str) -> Path:
    return results_root(config) / "predictions" / split / method_dirname(method)


def prediction_path(config: dict, split: str, method: str, fold: str) -> Path:
    return prediction_dir(config, split, method) / f"{fold}.csv"


def sidecar_path(config: dict, split: str, method: str, fold: str) -> Path:
    return prediction_dir(config, split, method) / f"{fold}.meta.json"


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------

def empty_frame() -> pd.DataFrame:
    return apply_schema(pd.DataFrame(columns=PRED_COLUMNS), PRED_SCHEMA)


def make_rows(units: pd.DataFrame, target: str, mode: str, pred, q10, q90, n_train) -> pd.DataFrame:
    """Rows for one target and mode from arrays aligned with `units`."""
    n = len(units)
    return pd.DataFrame({
        "unit_id": units["unit_id"].to_numpy(),
        "parent": units["parent"].to_numpy(),
        "target": target,
        "mode": mode,
        "pred": np.asarray(pred, dtype=float).reshape(n),
        "q10": np.asarray(q10, dtype=float).reshape(n),
        "q90": np.asarray(q90, dtype=float).reshape(n),
        "n_train": np.asarray(n_train, dtype=float).reshape(n) if np.ndim(n_train) else np.full(n, float(n_train)),
    })


def finalize_frame(frame: pd.DataFrame, split: str, fold: str, method: str, score_units: pd.DataFrame,
                   targets: list[str], modes: list[str]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Complete, widen, flag and sort a method's frame (section 7.2).

    Returns the frame and the number of widened rows per target.
    """
    base = score_units[["unit_id", "parent"]].drop_duplicates()
    grid = pd.MultiIndex.from_product([base["unit_id"], targets, modes], names=["unit_id", "target", "mode"]).to_frame(index=False)
    grid = grid.merge(base, on="unit_id", how="left")
    if len(frame):
        frame = frame[["unit_id", "target", "mode", "pred", "q10", "q90", "n_train"]].copy()
        dup = frame.duplicated(["unit_id", "target", "mode"])
        if dup.any():
            row = frame[dup].iloc[0]
            raise PredictionError(f"method {method} returned a duplicate row {row['unit_id']} {row['target']} {row['mode']}")
        unknown = ~frame["unit_id"].isin(base["unit_id"])
        if unknown.any():
            raise PredictionError(f"method {method} returned an unknown unit {frame.loc[unknown, 'unit_id'].iloc[0]}")
        extra = ~frame["target"].isin(targets) | ~frame["mode"].isin(modes)
        if extra.any():
            row = frame[extra].iloc[0]
            raise PredictionError(f"method {method} returned an undeclared target or mode {row['target']} {row['mode']}")
        out = grid.merge(frame, on=["unit_id", "target", "mode"], how="left")
    else:
        out = grid.assign(pred=np.nan, q10=np.nan, q90=np.nan, n_train=0.0)
    pred = out["pred"].to_numpy(dtype=float)
    q10 = out["q10"].to_numpy(dtype=float)
    q90 = out["q90"].to_numpy(dtype=float)
    finite = np.isfinite(pred)
    widened_mask = finite & ((np.isfinite(q10) & (q10 > pred)) | (np.isfinite(q90) & (q90 < pred)))
    q10 = np.where(finite & np.isfinite(q10), np.minimum(q10, pred), q10)
    q90 = np.where(finite & np.isfinite(q90), np.maximum(q90, pred), q90)
    available = finite & np.isfinite(q10) & np.isfinite(q90)
    out["pred"] = np.where(available, pred, np.nan)
    out["q10"] = np.where(available, q10, np.nan)
    out["q90"] = np.where(available, q90, np.nan)
    out["available"] = available
    out["n_train"] = out["n_train"].fillna(0).astype(int)
    out["split"] = split
    out["fold"] = fold
    out["method"] = method
    out = apply_schema(out, PRED_SCHEMA)
    out = out.sort_values(["unit_id", "target", "mode"], kind="mergesort").reset_index(drop=True)
    widened = {t: int(widened_mask[(out["target"] == t).to_numpy()].sum()) for t in targets}
    return out, widened


def validate_frame(frame: pd.DataFrame, score_unit_ids: list[str]) -> None:
    """Section 7.3. Raises PredictionError naming the first offending row."""
    if list(frame.columns) != PRED_COLUMNS:
        raise PredictionError(f"columns differ from section 7.2: {list(frame.columns)}")
    ids = set(score_unit_ids)
    unknown = ~frame["unit_id"].isin(ids)
    if unknown.any():
        raise PredictionError(f"unknown unit id in row {int(np.flatnonzero(unknown)[0])}: {frame.loc[unknown, 'unit_id'].iloc[0]}")
    dup = frame.duplicated(["unit_id", "target", "mode"])
    if dup.any():
        i = int(np.flatnonzero(dup)[0])
        raise PredictionError(f"duplicate row {i}: {frame.loc[i, 'unit_id']} {frame.loc[i, 'target']} {frame.loc[i, 'mode']}")
    bad_target = ~frame["target"].isin(ALL_TARGETS)
    if bad_target.any():
        i = int(np.flatnonzero(bad_target)[0])
        raise PredictionError(f"unknown target in row {i}: {frame.loc[i, 'target']}")
    bad_mode = ~frame["mode"].isin(MODES)
    if bad_mode.any():
        i = int(np.flatnonzero(bad_mode)[0])
        raise PredictionError(f"unknown mode in row {i}: {frame.loc[i, 'mode']}")
    for (target, mode), g in frame.groupby(["target", "mode"], sort=False):
        missing = ids - set(g["unit_id"])
        if missing:
            raise PredictionError(f"target {target} mode {mode} misses unit {sorted(missing)[0]}")
    avail = frame["available"].to_numpy()
    pred, q10, q90 = (frame[c].to_numpy(dtype=float) for c in ("pred", "q10", "q90"))
    finite_all = np.isfinite(pred) & np.isfinite(q10) & np.isfinite(q90)
    wrong = avail != finite_all
    if wrong.any():
        i = int(np.flatnonzero(wrong)[0])
        raise PredictionError(f"row {i} ({frame.loc[i, 'unit_id']} {frame.loc[i, 'target']}): available flag disagrees with finiteness")
    inverted = avail & (q10 > q90)
    if inverted.any():
        i = int(np.flatnonzero(inverted)[0])
        raise PredictionError(f"row {i} ({frame.loc[i, 'unit_id']} {frame.loc[i, 'target']}): q10 > q90")
    outside = avail & ((q10 > pred) | (q90 < pred))
    if outside.any():
        i = int(np.flatnonzero(outside)[0])
        raise PredictionError(f"row {i} ({frame.loc[i, 'unit_id']} {frame.loc[i, 'target']}): interval does not contain pred")


def write_predictions(config: dict, frame: pd.DataFrame, meta: dict[str, Any]) -> dict[str, str]:
    split, method, fold = meta["split"], meta["method"], meta["fold"]
    path = prediction_path(config, split, method, fold)
    digest = write_csv(frame, path, PRED_SCHEMA)
    meta = dict(meta)
    meta["file_sha256"] = digest
    with open(sidecar_path(config, split, method, fold), "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True, default=str)
    return {"csv": str(path), "meta": str(sidecar_path(config, split, method, fold)), "sha256": digest}


def read_predictions(path: str | Path) -> pd.DataFrame:
    return read_csv(path, PRED_SCHEMA)


def read_sidecar(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def coverage_by_target_mode(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for (target, mode), g in frame.groupby(["target", "mode"], sort=True):
        out.setdefault(target, {})[mode] = int(g["available"].sum())
    return out


# ---------------------------------------------------------------------------
# Label firewall (section 6, common rules)
# ---------------------------------------------------------------------------

def _identity_and_program_columns() -> list[str]:
    end = UNIT_COLUMNS.index("program_seen_any") + 1
    return UNIT_COLUMNS[:end]


SCORE_VIEW_COLUMNS: list[str] = (
    _identity_and_program_columns()
    + [f"y0_{t}" for t in TEXT_SET_NAMES]
    + [f"acc0_{task}" for task in TASKS]
    + [f"s0.{f}" for f in STATE_FIELDS]
    + [f"rt0.{f}" for f in RUNTIME_FIELDS]
    + ["avail_rt0"]
    + [c for c in UNIT_COLUMNS if c.startswith("h.")]
    + ["labelled", "tag_cpt", "tag_magnitude", "n_sealed_on_path", "avail_last_step_measured"]
)
DROPPED_UNIT_COLUMNS: list[str] = [c for c in UNIT_COLUMNS if c not in SCORE_VIEW_COLUMNS]

TRANSITION_VIEW_COLUMNS: list[str] = (
    ["parent", "family", "size_label", "seed", "stage", "stage_frac", "edge_id", "src_node", "dst_node", "k",
     "action_json", "op", "method", "kind", "sparsity", "bits", "budget", "rank", "r", "is_nm", "prefix_json"]
    + [f"y0_{t}" for t in TEXT_SET_NAMES]
    + [c for c in TRANSITION_COLUMNS if c.startswith("src.")]
    + ["avail_src_state"]
    + [c for c in TRANSITION_COLUMNS if c.startswith("h.")]
    + ["steps", "tokens", "lr_integral", "lr", "eta0", "eta0_source", "keep_mask", "slot", "tag_cpt_edge", "tag_cpt_upstream"]
)
DROPPED_TRANSITION_COLUMNS: list[str] = [c for c in TRANSITION_COLUMNS if c not in TRANSITION_VIEW_COLUMNS]

# Columns a method never sees on either side.
FIT_HIDDEN_COLUMNS: list[str] = ["has_replicate"] + [f"d_{t}_rep" for t in TEXT_SET_NAMES]


def fit_view(unit_table: pd.DataFrame, unit_ids: list[str]) -> pd.DataFrame:
    """Training-side units: every column except the replicate columns."""
    sub = unit_table[unit_table["unit_id"].isin(set(unit_ids))]
    return sub.drop(columns=FIT_HIDDEN_COLUMNS).sort_values("unit_id", kind="mergesort").reset_index(drop=True)


def predict_view(unit_table: pd.DataFrame, transition_table: pd.DataFrame, score_unit_ids: list[str],
                 mode: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two frames passed to `predict` (section 6, label firewall).

    `score_units` keeps the identity, program, root and history columns only.
    `transitions` is empty except in `last_step_measured`, where it holds the
    last edge of every score unit whose measured source state may be read.
    """
    ids = set(score_unit_ids)
    score = unit_table.loc[unit_table["unit_id"].isin(ids), SCORE_VIEW_COLUMNS]
    score = score.sort_values("unit_id", kind="mergesort").reset_index(drop=True)
    if mode != "last_step_measured":
        return score, transition_table.loc[[], TRANSITION_VIEW_COLUMNS].copy()
    ok_ids = set(score.loc[score["avail_last_step_measured"], "unit_id"])
    edges = transition_table[transition_table["dst_node"].isin(ok_ids)]
    edges = edges[~edges["src_sealed"]]
    trans = edges[TRANSITION_VIEW_COLUMNS].sort_values("dst_node", kind="mergesort").reset_index(drop=True)
    return score, trans


# ---------------------------------------------------------------------------
# Truth for scoring (used by the tables, never by a method)
# ---------------------------------------------------------------------------

def attach_truth(frame: pd.DataFrame, unit_table: pd.DataFrame) -> pd.DataFrame:
    """Add `truth` and `truth_available` to a prediction frame."""
    by_id = unit_table.set_index("unit_id")
    truth = np.full(len(frame), np.nan)
    avail = np.zeros(len(frame), dtype=bool)
    for target, idx in frame.groupby("target", sort=False).indices.items():
        col = truth_column(target)
        acol = truth_available_column(target)
        if col is None or col not in by_id.columns:
            continue
        ids = frame["unit_id"].to_numpy()[idx]
        truth[idx] = by_id.loc[ids, col].to_numpy(dtype=float)
        avail[idx] = by_id.loc[ids, acol].to_numpy(dtype=bool) if acol in by_id.columns else np.isfinite(truth[idx])
    out = frame.copy()
    out["truth"] = truth
    out["truth_available"] = avail & np.isfinite(truth)
    return out


# ---------------------------------------------------------------------------
# Optional conformal adjustment (section 7.3)
# ---------------------------------------------------------------------------

def conformal_adjustment(scores: np.ndarray) -> float | None:
    """`s_(ceil(0.8 (n + 1)))`, or `s_(n)` when the index exceeds n. None below 4 scores."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = s.size
    if n < 4:
        return None
    index = int(math.ceil(0.8 * (n + 1)))
    return float(s[min(index, n) - 1])


def conformal_adjust(frame: pd.DataFrame, oof: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Widen every interval by the calibration score of its target and mode.

    `oof` has `target`, `mode`, `pred`, `q10`, `q90`, `truth` from the inner folds.
    """
    out = frame.copy()
    info: dict[str, Any] = {"conformal_s": {}, "conformal_n": {}, "conformal_skipped": []}
    for (target, mode), g in oof.groupby(["target", "mode"], sort=True):
        ok = g["q10"].notna() & g["q90"].notna() & g["truth"].notna()
        scores = np.maximum(g.loc[ok, "q10"] - g.loc[ok, "truth"], g.loc[ok, "truth"] - g.loc[ok, "q90"]).to_numpy()
        s = conformal_adjustment(scores)
        key = f"{target}/{mode}"
        info["conformal_n"][key] = int(scores.size)
        if s is None:
            info["conformal_skipped"].append(key)
            continue
        info["conformal_s"][key] = s
        mask = (out["target"] == target) & (out["mode"] == mode) & out["available"]
        out.loc[mask, "q10"] = np.minimum(out.loc[mask, "q10"] - s, out.loc[mask, "pred"])
        out.loc[mask, "q90"] = np.maximum(out.loc[mask, "q90"] + s, out.loc[mask, "pred"])
    return out, info
