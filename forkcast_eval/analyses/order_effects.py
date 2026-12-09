"""Order effects (spec sections 8.6 and 9.5, table T5)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from ..tables_build import action_method, swapped_pairs

SHARE_UNDER_NOISE = 0.10


def _single_action_effects(lab: pd.DataFrame) -> dict[tuple[str, str], float]:
    """(parent, canonical action) -> d_c4 of the single-action unit."""
    out = {}
    single = lab[lab["n_actions"] == 1]
    for parent, pj, d in zip(single["parent"], single["program_json"], single["d_c4"]):
        out[(parent, json.dumps(json.loads(pj)[0], sort_keys=True))] = float(d)
    return out


def order_effect_pairs(lab: pd.DataFrame, text_set: str = "c4") -> pd.DataFrame:
    """One row per swapped-order pair with Omega oriented as section 8.6 says."""
    pairs = swapped_pairs(lab)
    by_id = lab.set_index("unit_id")
    singles = _single_action_effects(lab)
    rows = []
    for _, p in pairs.iterrows():
        a, b = p["unit_a"], p["unit_b"]
        prog_a, prog_b = json.loads(p["program_a"]), json.loads(p["program_b"])
        kind = p["kind"]
        if kind.startswith("prune_"):
            # orient as d(prune first) - d(train first)
            if prog_a[0]["op"] != "prune":
                a, b, prog_a, prog_b = b, a, prog_b, prog_a
            row_type = "prune then train versus train then prune"
        elif kind == "three_action":
            row_type = "other (same multiset, three actions)"
        else:
            row_type = "other"
        d_first = float(by_id.loc[a, f"d_{text_set}"])
        d_second = float(by_id.loc[b, f"d_{text_set}"])
        omega = d_first - d_second
        milder_first_better = float("nan")
        if len(prog_a) == 2:
            x = singles.get((p["parent"], json.dumps(prog_a[0], sort_keys=True)))
            y = singles.get((p["parent"], json.dumps(prog_a[1], sort_keys=True)))
            if x is not None and y is not None and x != y:
                milder_is_first = x < y
                better_is_first = omega < 0
                milder_first_better = float(milder_is_first == better_is_first)
        rows.append({
            "parent": p["parent"], "row_type": row_type, "kind": kind, "unit_first": a, "unit_second": b,
            "program_first": json.dumps(prog_a, sort_keys=True), "program_second": json.dumps(prog_b, sort_keys=True),
            "first_method": action_method(prog_a[0]), "second_method": action_method(prog_a[1]) if len(prog_a) > 1 else "",
            "stage": by_id.loc[a, "stage"], "size_label": by_id.loc[a, "size_label"], "family": by_id.loc[a, "family"],
            "omega": omega, "milder_first_better": milder_first_better,
        })
    return pd.DataFrame(rows)


def summarize_omega(pairs: pd.DataFrame, tau_90: dict[str, float], value_col: str = "omega") -> dict[str, Any]:
    if len(pairs) == 0:
        return {"pairs": 0}
    v = pairs[value_col].to_numpy(dtype=float)
    thr = pairs["parent"].map(tau_90).to_numpy(dtype=float)
    above = np.abs(v) > thr
    milder = pairs["milder_first_better"].to_numpy(dtype=float) if "milder_first_better" in pairs else np.array([])
    milder = milder[np.isfinite(milder)]
    return {
        "pairs": int(len(v)),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "mean_abs": float(np.mean(np.abs(v))),
        "share_above_noise": float(np.mean(above[np.isfinite(thr)])) if np.isfinite(thr).any() else float("nan"),
        "expected_under_noise": SHARE_UNDER_NOISE,
        "share_milder_first_better": float(np.mean(milder)) if milder.size else float("nan"),
        "n_milder_defined": int(milder.size),
    }


def predicted_omega(pairs: pd.DataFrame, pred_by_unit: dict[str, float]) -> pd.DataFrame:
    """Omega from a method's predictions for the pairs where both units are predicted."""
    rows = []
    for _, p in pairs.iterrows():
        a, b = pred_by_unit.get(p["unit_first"]), pred_by_unit.get(p["unit_second"])
        if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)):
            continue
        rows.append({**p.to_dict(), "omega_pred": a - b})
    return pd.DataFrame(rows)


def predicted_summary(pred_pairs: pd.DataFrame) -> dict[str, Any]:
    if len(pred_pairs) == 0:
        return {"pairs": 0}
    err = np.abs(pred_pairs["omega_pred"] - pred_pairs["omega"])
    sign = np.sign(pred_pairs["omega_pred"]) == np.sign(pred_pairs["omega"])
    return {"pairs": int(len(pred_pairs)), "mae": float(err.mean()), "sign_agreement": float(sign.mean()),
            "mean_pred": float(pred_pairs["omega_pred"].mean())}
