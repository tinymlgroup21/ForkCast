"""Sibling interactions (spec sections 8.6 and 9.5, table T5b)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from ..history import sparsity_label
from ..tables_build import sibling_triples

SHARE_UNDER_NOISE = 0.10


def _setting_text(action: dict) -> str:
    op = action.get("op")
    if op == "prune":
        return f"{action.get('method')} {sparsity_label(action.get('sparsity'))}"
    if op == "quant":
        return f"{action.get('method')} {action.get('bits')}"
    return f"{action.get('kind')} " + (f"r {action.get('r')}" if "r" in action else (f"rank {action.get('rank')}" if "rank" in action else "")) + f" budget {action.get('budget')}"


def interaction_triples(lab: pd.DataFrame, text_set: str = "c4") -> pd.DataFrame:
    """One row per triple with I = d(A then B) - d(A) - d(B)."""
    triples = sibling_triples(lab)
    by_id = lab.set_index("unit_id")
    col = f"d_{text_set}"
    rows = []
    for _, t in triples.iterrows():
        d_ab, d_a, d_b = (float(by_id.loc[t[k], col]) for k in ("unit_ab", "unit_a", "unit_b"))
        program = json.loads(by_id.loc[t["unit_ab"], "program_json"])
        rows.append({
            **t.to_dict(),
            "method_pair": f"{_setting_text(program[0])} then {_setting_text(program[1])}",
            "stage": by_id.loc[t["unit_ab"], "stage"], "size_label": by_id.loc[t["unit_ab"], "size_label"],
            "d_ab": d_ab, "d_a": d_a, "d_b": d_b, "interaction": d_ab - d_a - d_b, "additive": d_a + d_b,
        })
    return pd.DataFrame(rows)


def summarize_interaction(triples: pd.DataFrame, tau_90_triple: dict[str, float], value_col: str = "interaction") -> dict[str, Any]:
    if len(triples) == 0:
        return {"triples": 0}
    v = triples[value_col].to_numpy(dtype=float)
    thr = triples["parent"].map(tau_90_triple).to_numpy(dtype=float)
    above = np.abs(v) > thr
    return {
        "triples": int(len(v)),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "mean_abs": float(np.mean(np.abs(v))),
        "share_above_noise": float(np.mean(above[np.isfinite(thr)])) if np.isfinite(thr).any() else float("nan"),
        "expected_under_noise": SHARE_UNDER_NOISE,
    }


def predicted_interactions(triples: pd.DataFrame, pred_by_unit: dict[str, float]) -> pd.DataFrame:
    rows = []
    for _, t in triples.iterrows():
        p = [pred_by_unit.get(t[k]) for k in ("unit_ab", "unit_a", "unit_b")]
        if any(v is None or not math.isfinite(v) for v in p):
            continue
        rows.append({**t.to_dict(), "interaction_pred": p[0] - p[1] - p[2], "d_ab_pred": p[0]})
    return pd.DataFrame(rows)


def predicted_summary(pred: pd.DataFrame) -> dict[str, Any]:
    if len(pred) == 0:
        return {"triples": 0}
    err = np.abs(pred["interaction_pred"] - pred["interaction"])
    sign = np.sign(pred["interaction_pred"]) == np.sign(pred["interaction"])
    return {"triples": int(len(pred)), "mae": float(err.mean()), "sign_agreement": float(sign.mean()),
            "mae_d_ab": float(np.abs(pred["d_ab_pred"] - pred["d_ab"]).mean())}


def additive_null_summary(triples: pd.DataFrame) -> dict[str, Any]:
    """`d(A) + d(B)` as a predictor of `d(A then B)`."""
    if len(triples) == 0:
        return {"triples": 0}
    err = np.abs(triples["additive"] - triples["d_ab"])
    return {"triples": int(len(triples)), "mae_d_ab": float(err.mean()), "mean_abs_interaction": float(np.abs(triples["interaction"]).mean())}
