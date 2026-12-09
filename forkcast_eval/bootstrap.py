"""Per-parent aggregation and the parent bootstrap (spec section 8.1)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

N_RESAMPLES = 2000
MIN_PARENTS_FOR_INTERVAL = 6
BOOTSTRAP_SEED = 0


def bootstrap_indices(n_parents: int, resamples: int = N_RESAMPLES) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.integers(0, n_parents, size=(resamples, n_parents))


def aggregate(per_parent: pd.Series, resamples: int = N_RESAMPLES) -> dict[str, Any]:
    """Mean over parents with equal weight and the percentile bootstrap.

    `per_parent` is indexed by parent id. Missing values are parents with no
    value for the cell and are dropped. The interval needs 6 parents.
    """
    values = per_parent.dropna()
    values = values.reindex(sorted(values.index))
    n = int(values.size)
    out: dict[str, Any] = {"value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_parents": n, "status": "ok"}
    if n == 0:
        out["status"] = "no_data"
        return out
    arr = values.to_numpy(dtype=float)
    out["value"] = float(arr.mean())
    if n < MIN_PARENTS_FOR_INTERVAL:
        out["status"] = "too_few_parents"
        return out
    idx = bootstrap_indices(n, resamples)
    means = arr[idx].mean(axis=1)
    out["ci_low"] = float(np.percentile(means, 2.5, method="linear"))
    out["ci_high"] = float(np.percentile(means, 97.5, method="linear"))
    return out


def paired_difference(a: pd.Series, b: pd.Series, resamples: int = N_RESAMPLES) -> dict[str, Any]:
    """Bootstrap of the per-parent difference `a - b` on the common parents."""
    common = sorted(set(a.dropna().index) & set(b.dropna().index))
    return aggregate(pd.Series(a.loc[common].to_numpy(dtype=float) - b.loc[common].to_numpy(dtype=float), index=common), resamples)


def per_parent_mean(frame: pd.DataFrame, value_col: str, parent_col: str = "parent") -> pd.Series:
    """Mean of `value_col` per parent over the rows with a finite value."""
    sub = frame[np.isfinite(frame[value_col].to_numpy(dtype=float))]
    if len(sub) == 0:
        return pd.Series(dtype=float)
    return sub.groupby(parent_col)[value_col].mean().astype(float)


def per_parent_apply(frame: pd.DataFrame, func, parent_col: str = "parent") -> pd.Series:
    """Apply `func(sub_frame) -> float or NaN` per parent. NaN results are dropped."""
    out = {}
    for parent, g in frame.groupby(parent_col, sort=True):
        v = func(g)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            out[parent] = float(v)
    return pd.Series(out, dtype=float)
