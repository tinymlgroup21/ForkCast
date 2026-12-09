"""Rollout versus one-shot (spec section 9.6)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import metrics as M
from ..bootstrap import aggregate
from ..loader import STATE_FIELDS, TASKS, TEXT_SET_NAMES
from ..noise import FIELD_GROUPS
from ..predictions import prediction_path
from ..tables.common import SplitData

MODES = [("one_shot", "One-shot"), ("rollout", "Rollout"), ("last_step_measured", "Last step from measured state")]


def mae_by_length(data: SplitData, method: str, target: str = "d_c4") -> dict[int, dict[str, Any]]:
    """Per program length: per-parent MAE aggregate for each mode, with counts."""
    main = data.main_units()
    units = data.units.set_index("unit_id")
    out: dict[int, dict[str, Any]] = {}
    for n in sorted(set(units.loc[main, "n_actions"].astype(int))):
        ids = [u for u in main if int(units.loc[u, "n_actions"]) == n]
        parents = sorted(units.loc[ids, "parent"].unique())
        row: dict[str, Any] = {"units": len(ids), "parents": parents, "modes": {}}
        for mode, _label in MODES:
            if not data.has(method, target, mode):
                row["modes"][mode] = {"status": "no_method_output"}
                continue
            frame = data.frame(method, target, mode, ids)
            scored = M.scored(frame)
            agg = aggregate(M.mae_per_parent(scored))
            agg["n_units"] = int(len(scored))
            if len(scored) == 0:
                agg["status"] = "no_data"
            row["modes"][mode] = agg
        out[n] = row
    return out


def read_trace(config: dict, split: str, method: str, fold: str) -> pd.DataFrame | None:
    path = prediction_path(config, split, method, fold).with_suffix(".rollout_trace.parquet")
    return pd.read_parquet(path) if path.is_file() else None


def cumulative_state_error(trace: pd.DataFrame, transitions: pd.DataFrame, sigma: dict[str, float], main_units: list[str]) -> pd.DataFrame:
    """Standardized full-state error of the predicted state after each rollout step
    against the measured state of the intermediate node, non-quantized nodes,
    per field group (section 8.7), for steps 1 to 3."""
    t = trace[trace["unit_id"].isin(set(main_units))]
    dst = transitions.set_index("dst_node")
    rows = []
    for step in (1, 2, 3):
        sub = t[t["step"] == step]
        sub = sub[sub["node_id"].isin(dst.index)]
        if len(sub) == 0:
            continue
        measured = dst.loc[sub["node_id"]]
        ok = measured["avail_dst_state"].to_numpy(dtype=bool) & ~measured["dst_sealed"].to_numpy(dtype=bool)
        sub = sub[ok]
        measured = measured[ok]
        if len(sub) == 0:
            continue
        for group in ("quality", "weights", "activations", "gradients", "sparsity", "nll"):
            field_errors = []
            for field, g in FIELD_GROUPS.items():
                if g != group or field not in sub.columns:
                    continue
                s = sigma.get(field, float("nan"))
                if not (isinstance(s, float) and math.isfinite(s)) or s <= 0:
                    continue
                if field.startswith("state."):
                    col = "dst." + field[len("state."):]
                elif field.startswith("nll."):
                    col = "dst.nll_" + field[len("nll."):]
                else:
                    continue
                err = (sub[field].to_numpy(dtype=float) - measured[col].to_numpy(dtype=float))
                fin = np.isfinite(err)
                if fin.sum() == 0:
                    continue
                per_parent = pd.Series(np.abs(err[fin]) / s).groupby(sub["parent"].to_numpy()[fin]).mean()
                field_errors.append(float(per_parent.mean()))
            rows.append({"step": step, "group": group, "n_nodes": int(len(sub)), "n_fields": len(field_errors),
                         "error": float(np.median(field_errors)) if field_errors else float("nan")})
    return pd.DataFrame(rows)
