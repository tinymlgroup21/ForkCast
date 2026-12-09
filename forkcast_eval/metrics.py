"""Every metric of spec section 8 on frames with one row per unit.

A scored frame has the columns `unit_id`, `parent`, `pred`, `q10`, `q90`,
`truth` and, for ranking, `target_key`. Unavailable rows are dropped before a
metric is computed. Per-parent aggregation and the bootstrap are in
`bootstrap.py`.
"""

from __future__ import annotations

import math
from itertools import combinations
from math import comb
from typing import Any

import numpy as np
import pandas as pd

from .bootstrap import aggregate, paired_difference, per_parent_apply

MIN_SET_SIZE = 3
REGRET_K = 3
EFFECT_BINS: tuple[tuple[float, float], ...] = ((0.0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, math.inf))


def scored(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows with an available prediction and a measured value."""
    ok = frame["available"].to_numpy(dtype=bool) & np.isfinite(frame["truth"].to_numpy(dtype=float))
    return frame[ok]


# ---------------------------------------------------------------------------
# 8.2 error metrics
# ---------------------------------------------------------------------------

def mae_per_parent(frame: pd.DataFrame) -> pd.Series:
    f = scored(frame)
    return per_parent_apply(f, lambda g: float(np.mean(np.abs(g["pred"].to_numpy() - g["truth"].to_numpy()))))


def rmse_per_parent(frame: pd.DataFrame) -> pd.Series:
    f = scored(frame)
    return per_parent_apply(f, lambda g: float(np.sqrt(np.mean((g["pred"].to_numpy() - g["truth"].to_numpy()) ** 2))))


def effect_mae(frame: pd.DataFrame) -> dict[str, Any]:
    """Per-parent MAE with the bootstrap, plus n_units."""
    f = scored(frame)
    out = aggregate(mae_per_parent(f))
    out["n_units"] = int(len(f))
    return out


def skill(mae_method: float, mae_reference: float) -> float:
    if not (math.isfinite(mae_method) and math.isfinite(mae_reference)) or mae_reference == 0:
        return float("nan")
    return 1.0 - mae_method / mae_reference


def skill_per_parent(method_frame: pd.DataFrame, reference_frame: pd.DataFrame) -> pd.Series:
    """`1 - MAE_method / MAE_reference` per parent on the units both predict."""
    m = scored(method_frame)
    r = scored(reference_frame)
    common = set(m["unit_id"]) & set(r["unit_id"])
    m = m[m["unit_id"].isin(common)]
    r = r[r["unit_id"].isin(common)]
    a = mae_per_parent(m)
    b = mae_per_parent(r)
    idx = sorted(set(a.index) & set(b.index))
    return pd.Series([skill(a[p], b[p]) for p in idx], index=idx, dtype=float)


def noise_ratio(nf: float, mae: float) -> float:
    if not (math.isfinite(nf) and math.isfinite(mae)) or mae == 0:
        return float("nan")
    return nf / mae


# ---------------------------------------------------------------------------
# 8.3 ranking metrics
# ---------------------------------------------------------------------------

def kendall_tau_b(mu: np.ndarray, d: np.ndarray, tau_tie: float = 0.0) -> float:
    """Tie-corrected Kendall tau with a tie threshold on the measured values."""
    n = len(mu)
    P = Q = T = U = 0
    for i, j in combinations(range(n), 2):
        dd = d[i] - d[j]
        dm = mu[i] - mu[j]
        tied_d = abs(dd) < tau_tie or dd == 0
        tied_m = dm == 0
        if tied_d and tied_m:
            continue
        if tied_d:
            T += 1
        elif tied_m:
            U += 1
        elif (dd > 0) == (dm > 0):
            P += 1
        else:
            Q += 1
    denom = math.sqrt((P + Q + T) * (P + Q + U))
    if denom == 0:
        return float("nan")
    return (P - Q) / denom


def top1(mu: np.ndarray, d: np.ndarray, tau_tie: float) -> float:
    best = mu == mu.min()
    return float(np.mean(d[best] <= d.min() + tau_tie))


def regret_at_1(mu: np.ndarray, d: np.ndarray) -> float:
    best = mu == mu.min()
    return float(np.mean(d[best]) - d.min())


def regret_at_k(mu: np.ndarray, d: np.ndarray, k: int = REGRET_K) -> float:
    """Expected min of d over the k lowest predictions minus min(d).

    Ties at the k-th position are resolved by the expectation over a uniform
    choice among the tied units. Only for sets with n > k (else NaN).
    """
    n = len(mu)
    if n <= k:
        return float("nan")
    order = np.argsort(mu, kind="mergesort")
    mu_sorted = mu[order]
    boundary = mu_sorted[k - 1]
    strictly_lower = order[mu_sorted < boundary]
    tied = order[mu_sorted == boundary]
    a = len(strictly_lower)
    need = k - a
    base_min = d[strictly_lower].min() if a else math.inf
    g = len(tied)
    if need >= g:
        chosen_min = min(base_min, d[tied].min())
        return float(chosen_min - d.min())
    tied_d = np.sort(d[tied])
    total = comb(g, need)
    expected = 0.0
    for j in range(g):
        # probability that tied_d[j] is the smallest chosen value
        prob = comb(g - j - 1, need - 1) / total
        expected += prob * min(base_min, tied_d[j])
    return float(expected - d.min())


def sibling_mae(mu: np.ndarray, d: np.ndarray) -> float:
    return float(np.mean(np.abs((mu - mu.mean()) - (d - d.mean()))))


def set_metrics(mu: np.ndarray, d: np.ndarray, tau_tie: float, k: int = REGRET_K) -> dict[str, float]:
    return {
        "sibling_mae": sibling_mae(mu, d),
        "kendall_tau": kendall_tau_b(mu, d, tau_tie),
        "top1": top1(mu, d, tau_tie),
        "regret_at_1": regret_at_1(mu, d),
        "regret_at_k": regret_at_k(mu, d, k),
    }


def candidate_sets(main_units: pd.DataFrame) -> dict[tuple[str, str], list[str]]:
    """(parent, target_key) -> unit ids, over the main score units (section 8.3)."""
    out: dict[tuple[str, str], list[str]] = {}
    for (parent, key), g in main_units.groupby(["parent", "target_key"], sort=True):
        out[(parent, key)] = sorted(g["unit_id"])
    return out


def ranking_per_parent(frame: pd.DataFrame, sets: dict[tuple[str, str], list[str]], tau_tie: dict[str, float],
                       min_size: int = MIN_SET_SIZE, k: int = REGRET_K) -> tuple[dict[str, pd.Series], dict[str, int]]:
    """Per-parent means of every set metric over the sets where the frame is
    available on at least `min_size` units. Returns the series and the counts."""
    f = scored(frame).set_index("unit_id")
    per_metric: dict[str, dict[str, list[float]]] = {m: {} for m in ("sibling_mae", "kendall_tau", "top1", "regret_at_1", "regret_at_k")}
    counts = {"n_sets": 0, "n_sets_dropped": 0, "n_sets_size2": 0, "n_sets_regret_k": 0, "n_units": 0, "tied_pairs": 0, "pairs": 0}
    for (parent, _key), ids in sets.items():
        present = [u for u in ids if u in f.index]
        if len(present) < min_size:
            counts["n_sets_dropped"] += 1
            if len(present) == 2:
                counts["n_sets_size2"] += 1
            continue
        mu = f.loc[present, "pred"].to_numpy(dtype=float)
        d = f.loc[present, "truth"].to_numpy(dtype=float)
        tau = float(tau_tie.get(parent, 0.0))
        m = set_metrics(mu, d, tau, k)
        counts["n_sets"] += 1
        counts["n_units"] += len(present)
        for i, j in combinations(range(len(d)), 2):
            counts["pairs"] += 1
            counts["tied_pairs"] += int(abs(d[i] - d[j]) < tau)
        if not math.isnan(m["regret_at_k"]):
            counts["n_sets_regret_k"] += 1
        for name, v in m.items():
            if not math.isnan(v):
                per_metric[name].setdefault(parent, []).append(v)
    series = {name: pd.Series({p: float(np.mean(v)) for p, v in by.items()}, dtype=float) for name, by in per_metric.items()}
    return series, counts


def coverage_per_parent(frame: pd.DataFrame) -> pd.Series:
    f = scored(frame)
    return per_parent_apply(f, lambda g: float(np.mean((g["q10"] <= g["truth"]) & (g["truth"] <= g["q90"]))))


def width_per_parent(frame: pd.DataFrame) -> pd.Series:
    f = scored(frame)
    return per_parent_apply(f, lambda g: float(np.mean(g["q90"] - g["q10"])))


# ---------------------------------------------------------------------------
# 8.5 tail strata
# ---------------------------------------------------------------------------

def effect_bin(value: float) -> str:
    a = abs(value)
    for lo, hi in EFFECT_BINS:
        if lo <= a < hi:
            return f"[{lo:g}, {'inf' if math.isinf(hi) else format(hi, 'g')})"
    return ""


def top10_threshold(abs_effects: np.ndarray) -> float:
    """Smallest value of the top 10 percent (90th percentile, method `higher`)."""
    a = np.asarray(abs_effects, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(np.percentile(a, 90, method="higher"))


def effect_strata(truth: pd.Series, threshold: float) -> pd.DataFrame:
    """Stratum labels per unit: the bin of |d| and the top-10 flag."""
    t = truth.to_numpy(dtype=float)
    return pd.DataFrame({
        "effect_bin": [effect_bin(v) if math.isfinite(v) else "" for v in t],
        "top10": np.isfinite(t) & (np.abs(t) >= threshold),
    }, index=truth.index)


# ---------------------------------------------------------------------------
# Convenience: a whole cell
# ---------------------------------------------------------------------------

def cell_from_series(series: pd.Series, n_units: int | None = None) -> dict[str, Any]:
    out = aggregate(series)
    if n_units is not None:
        out["n_units"] = n_units
    return out


def paired_cell(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    return paired_difference(a, b)
