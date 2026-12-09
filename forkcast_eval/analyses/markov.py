"""Markov test statistics (spec sections 8.8 and 9.4): residual test, matched
states, history from state. The history ablation itself (T4a) only compares
prediction files and lives in the table module."""

from __future__ import annotations

import json
import math
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from ..loader import STATE_FIELDS, TEXT_SET_NAMES

AUX_PARAMS: dict[str, Any] = {
    "boosting_type": "gbdt", "num_threads": 1, "deterministic": True, "force_row_wise": True, "verbosity": -1,
    "feature_fraction": 0.8, "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 20, "objective": "regression_l2",
}
AUX_ROUNDS = 300
N_FOLDS = 5
# Unit-table columns of the three history fields of section 8.8. `h.stage_frac`
# of section 3.4 is the identity column `stage_frac` of the unit table.
HISTORY_FEATURES = ["stage_frac", "h.tokens_seen", "h.current_lr"]
MATCH_SHARE = 0.05
MIN_FIELDS = 60
N_RANDOM_PAIRS = 10_000


def parent_folds(parents: np.ndarray, n_folds: int = N_FOLDS) -> np.ndarray:
    """Fold index per row: sorted parent ids permuted with rng(0), position i to fold i % 5 (section 4.6)."""
    ids = sorted(set(parents))
    perm = np.random.default_rng(0).permutation(len(ids))
    fold_of = {ids[int(i)]: int(pos % n_folds) for pos, i in enumerate(perm)}
    return np.array([fold_of[p] for p in parents])


def _fit_aux(X: np.ndarray, y: np.ndarray, seed: int = 0):
    import lightgbm as lgb

    params = dict(AUX_PARAMS, seed=seed)
    return lgb.train(params, lgb.Dataset(X, label=y, free_raw_data=False, params={"verbosity": -1}), num_boost_round=AUX_ROUNDS)


def out_of_fold(X: np.ndarray, y: np.ndarray, parents: np.ndarray, seed: int = 0) -> np.ndarray:
    """Out-of-fold predictions of the auxiliary model, 5-fold grouped by parent."""
    folds = parent_folds(parents)
    pred = np.full(len(y), np.nan)
    for k in sorted(set(folds)):
        test = folds == k
        train = ~test
        if train.sum() < 2 or test.sum() == 0:
            continue
        model = _fit_aux(X[train], y[train], seed)
        pred[test] = model.predict(X[test])
    return pred


def r2_and_mae_reduction(y: np.ndarray, y_hat: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(y) & np.isfinite(y_hat)
    y, y_hat = y[ok], y_hat[ok]
    if y.size < 2:
        return {"r2": float("nan"), "mae_reduction": float("nan"), "mae_model": float("nan"), "mae_mean": float("nan"), "n": int(y.size)}
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "mae_reduction": float(np.mean(np.abs(y)) - np.mean(np.abs(y - y_hat))),
        "mae_model": float(np.mean(np.abs(y - y_hat))),
        "mae_mean": float(np.mean(np.abs(y - y.mean()))),
        "n": int(y.size),
    }


# ---------------------------------------------------------------------------
# Residual test (T4b)
# ---------------------------------------------------------------------------

def residual_test(frame: pd.DataFrame, units: pd.DataFrame, seed: int = 0) -> dict[str, Any]:
    """`frame`: scored predictions of the history-free model on score units
    (unit_id, parent, pred, truth). Fits history -> residual out of fold."""
    by_id = units.set_index("unit_id")
    r = (frame["pred"] - frame["truth"]).to_numpy(dtype=float)
    X = by_id.loc[frame["unit_id"], HISTORY_FEATURES].to_numpy(dtype=float)
    parents = frame["parent"].to_numpy()
    ok = np.isfinite(r)
    r_hat = np.full(len(r), np.nan)
    if ok.sum() >= 10 and len(set(parents[ok])) >= 2:
        r_hat[ok] = out_of_fold(X[ok], r[ok], parents[ok], seed)
    stats = r2_and_mae_reduction(r, r_hat)
    stats["mean_abs_residual"] = float(np.mean(np.abs(r[ok]))) if ok.any() else float("nan")
    return stats


# ---------------------------------------------------------------------------
# Matched states (T4c)
# ---------------------------------------------------------------------------

FULL_STATE_DISTANCE_COLS: list[str] = [f"src.{f}" for f in STATE_FIELDS] + [f"src.nll_{t}" for t in TEXT_SET_NAMES]


def matched_states(trans: pd.DataFrame, distance_cols: list[str], noise_floor: float, seed: int = 0,
                   share: float = MATCH_SHARE, min_fields: int = MIN_FIELDS, n_random: int = N_RANDOM_PAIRS) -> pd.DataFrame:
    """Per action (and per action type): mean |d_step_i - d_step_j| over matched pairs
    against random pairs and sqrt(2) times the noise floor.

    `trans` has `action_json`, `op`, `src_node`, `parent`, `d_step_c4` and the
    distance columns. Fields are standardized over all rows of `trans`.
    """
    Z = trans[distance_cols].to_numpy(dtype=float)
    mean = np.nanmean(Z, axis=0)
    sd = np.nanstd(Z, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    Z = (Z - mean) / sd
    d_step = trans["d_step_c4"].to_numpy(dtype=float)
    actions = trans["action_json"].to_numpy()
    ops = trans["op"].to_numpy()
    src = trans["src_node"].to_numpy()
    parent = trans["parent"].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for action in sorted(set(actions)):
        idx = np.flatnonzero((actions == action) & np.isfinite(d_step))
        if len(idx) < 4:
            continue
        pairs = [(i, j) for i, j in combinations(idx, 2) if not (src[i] == src[j] and parent[i] == parent[j])]
        if not pairs:
            continue
        I = np.array([p[0] for p in pairs])
        J = np.array([p[1] for p in pairs])
        diff = Z[I] - Z[J]
        usable = np.isfinite(diff)
        n_fields = usable.sum(axis=1)
        dist = np.sqrt(np.nansum(np.where(usable, diff, 0.0) ** 2, axis=1)) / np.maximum(n_fields, 1)
        keep = n_fields >= min_fields
        n_dropped = int((~keep).sum())
        if keep.sum() == 0:
            continue
        dist_k, I_k, J_k = dist[keep], I[keep], J[keep]
        n_match = max(1, int(math.floor(share * len(dist_k))))
        order = np.argsort(dist_k, kind="mergesort")[:n_match]
        matched_gap = float(np.mean(np.abs(d_step[I_k[order]] - d_step[J_k[order]])))
        ri = rng.integers(0, len(dist_k), size=n_random)
        random_gap = float(np.mean(np.abs(d_step[I_k[ri]] - d_step[J_k[ri]])))
        rows.append({
            "action_json": action, "op": ops[idx[0]], "n_transitions": int(len(idx)), "n_pairs": int(len(dist_k)),
            "n_pairs_dropped": n_dropped, "n_matched": int(n_match), "matched_gap": matched_gap, "random_gap": random_gap,
            "noise_sqrt2": math.sqrt(2.0) * noise_floor, "matched_over_random": matched_gap / random_gap if random_gap > 0 else float("nan"),
        })
    return pd.DataFrame(rows)


def matched_states_by_type(table: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the per-action rows by action type, weighting by matched pairs."""
    if len(table) == 0:
        return table
    rows = []
    for op, g in table.groupby("op"):
        w = g["n_matched"].to_numpy(dtype=float)
        rows.append({
            "op": op, "n_actions": int(len(g)), "n_transitions": int(g["n_transitions"].sum()), "n_pairs": int(g["n_pairs"].sum()),
            "n_matched": int(w.sum()), "matched_gap": float(np.average(g["matched_gap"], weights=w)),
            "random_gap": float(np.average(g["random_gap"], weights=w)), "noise_sqrt2": float(g["noise_sqrt2"].iloc[0]),
        })
    out = pd.DataFrame(rows)
    out["matched_over_random"] = out["matched_gap"] / out["random_gap"]
    return out


# ---------------------------------------------------------------------------
# History from state (T4d)
# ---------------------------------------------------------------------------

HISTORY_TARGETS = {"stage_frac": "h.stage_frac", "log10_tokens_seen": "h.tokens_seen", "log10_current_lr": "h.current_lr"}


def history_from_state(rows: pd.DataFrame, feature_cols: list[str], seed: int = 0) -> dict[str, dict[str, Any]]:
    """`rows` has a `parent` column, the feature columns and the three history
    columns (`h.stage_frac` as `stage_frac`). Returns out-of-fold R^2 and MAE per target."""
    X = rows[feature_cols].to_numpy(dtype=float)
    parents = rows["parent"].to_numpy()
    out: dict[str, dict[str, Any]] = {}
    for name, col in HISTORY_TARGETS.items():
        y = rows[col].to_numpy(dtype=float)
        if name.startswith("log10"):
            y = np.where(np.isfinite(y) & (y > 0), np.log10(np.where(y > 0, y, 1.0)), np.nan)
        ok = np.isfinite(y)
        y_hat = np.full(len(y), np.nan)
        if ok.sum() >= 10 and len(set(parents[ok])) >= 2:
            y_hat[ok] = out_of_fold(X[ok], y[ok], parents[ok], seed)
        stats = r2_and_mae_reduction(y, y_hat)
        stats["oof_prediction"] = y_hat
        out[name] = stats
    return out


def stage_frac_mae_by_stage(rows: pd.DataFrame, oof: np.ndarray) -> dict[str, float]:
    """Out-of-fold MAE of `stage_frac` per stage stratum (section 9.4 reading rule)."""
    y = rows["h.stage_frac"].to_numpy(dtype=float)
    out = {}
    for stage, idx in rows.groupby("stage").indices.items():
        err = np.abs(oof[idx] - y[idx])
        err = err[np.isfinite(err)]
        if err.size:
            out[stage] = float(err.mean())
    return out
