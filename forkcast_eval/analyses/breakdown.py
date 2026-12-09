"""Error breakdown by stratum (spec sections 8.5 and 9.8)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .. import metrics as M
from ..bootstrap import aggregate
from ..tables.common import SplitData

STAGE_ORDER = ["step4000", "step16000", "step64000", "step100000", "step120000", "step143000", "final"]
LAST_METHOD_ORDER = ["wanda", "sparsegpt", "magnitude", "rtn", "gptq", "awq", "ft", "lora", "cpt"]


def strata_for_split(data: SplitData) -> list[tuple[str, str, list[str]]]:
    """(stratum group, stratum label, unit ids) over the main units of the split."""
    main_ids = data.main_units()
    main = data.units[data.units["unit_id"].isin(set(main_ids))]
    thr = M.top10_threshold(main["d_c4"].abs().to_numpy())
    strata = M.effect_strata(main["d_c4"], thr)
    out: list[tuple[str, str, list[str]]] = []
    for op in ("prune", "quant", "train"):
        out.append(("Last action type", op, sorted(main.loc[main["last_op"] == op, "unit_id"])))
    for m in [m for m in LAST_METHOD_ORDER if m in set(main["last_method"])]:
        out.append(("Last method", m, sorted(main.loc[main["last_method"] == m, "unit_id"])))
    for size in sorted(set(main["size_label"]), key=lambda s: (len(s), s)):
        out.append(("Size", size, sorted(main.loc[main["size_label"] == size, "unit_id"])))
    for stage in [s for s in STAGE_ORDER if s in set(main["stage"])]:
        out.append(("Stage", stage, sorted(main.loc[main["stage"] == stage, "unit_id"])))
    for n in sorted(set(main["n_actions"].astype(int))):
        out.append(("Length", str(n), sorted(main.loc[main["n_actions"] == n, "unit_id"])))
    for lo, hi in M.EFFECT_BINS:
        label = M.effect_bin(lo)
        out.append(("Effect stratum", label, sorted(main.loc[(strata["effect_bin"] == label).to_numpy(), "unit_id"])))
    out.append(("Top 10 percent of effects", f"|d| >= {thr:.4f}", sorted(main.loc[strata["top10"].to_numpy(), "unit_id"])))
    return out


def stratum_cells(data: SplitData, methods: list[str], unit_ids: list[str], target: str = "d_c4", mode: str = "one_shot") -> dict[str, dict[str, Any]]:
    """Per method: MAE aggregate and skill aggregate on the units of one stratum."""
    out: dict[str, dict[str, Any]] = {}
    ref = data.frame("parent_copy", target, mode, unit_ids) if data.has("parent_copy", target, mode) else None
    for method in methods:
        frame = data.frame(method, target, mode, unit_ids)
        if len(frame) == 0:
            out[method] = {"mae": {"status": "no_method_output"}, "skill": {"status": "no_method_output"}, "n_units": 0}
            continue
        scored = M.scored(frame)
        mae = aggregate(M.mae_per_parent(scored))
        if len(scored) == 0:
            mae["status"] = "no_data"
        skill: dict[str, Any] = {"status": "no_method_output"}
        if ref is not None and len(scored):
            skill = aggregate(M.skill_per_parent(frame, ref))
        out[method] = {"mae": mae, "skill": skill, "n_units": int(len(scored)), "n_total": len(unit_ids)}
    return out
