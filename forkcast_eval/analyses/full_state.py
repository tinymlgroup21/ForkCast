"""Full-state error (spec sections 8.7 and 9.7)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .. import metrics as M
from ..bootstrap import aggregate
from ..noise import FIELD_GROUPS
from ..predictions import FULL_STATE_TARGETS, RUNTIME_TARGETS, truth_available_column, truth_column
from ..tables.common import SplitData

GROUP_ORDER = ["quality", "weights", "activations", "gradients", "sparsity", "nll", "downstream", "runtime"]


def field_errors(data: SplitData, method: str, mode: str, unit_ids: list[str], sigma: dict[str, float]) -> pd.DataFrame:
    """Per field: the per-parent averaged standardized error of a method, with counts."""
    rows = []
    for field in FULL_STATE_TARGETS:
        s = sigma.get(field, float("nan"))
        if not (isinstance(s, float) and math.isfinite(s)) or s <= 0:
            rows.append({"field": field, "group": FIELD_GROUPS[field], "error": float("nan"), "n_units": 0, "n_parents": 0, "status": "no_data", "skipped": True})
            continue
        frame = data.frame(method, field, mode, unit_ids) if data.has(method, field, mode) else pd.DataFrame()
        if len(frame) == 0:
            rows.append({"field": field, "group": FIELD_GROUPS[field], "error": float("nan"), "n_units": 0, "n_parents": 0, "status": "no_method_output", "skipped": False})
            continue
        scored = M.scored(frame)
        if len(scored) == 0:
            rows.append({"field": field, "group": FIELD_GROUPS[field], "error": float("nan"), "n_units": 0, "n_parents": 0, "status": "no_data", "skipped": False})
            continue
        err = (scored["pred"] - scored["truth"]).abs() / s
        per_parent = err.groupby(scored["parent"].to_numpy()).mean()
        rows.append({"field": field, "group": FIELD_GROUPS[field], "error": float(per_parent.mean()), "n_units": int(len(scored)),
                     "n_parents": int(per_parent.size), "status": "ok", "skipped": False})
    for field in RUNTIME_TARGETS:
        rows.append({"field": field, "group": "runtime", "error": float("nan"), "n_units": 0, "n_parents": 0, "status": "no_data", "skipped": True})
    return pd.DataFrame(rows)


def group_errors(fields: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Median over the fields of the group of the per-field averaged error."""
    out = {}
    for group in GROUP_ORDER:
        g = fields[fields["group"] == group]
        ok = g[g["status"] == "ok"]
        out[group] = {
            "n_fields": int(len(g)),
            "n_ok": int(len(ok)),
            "n_skipped": int(g["skipped"].sum()),
            "error": float(np.median(ok["error"])) if len(ok) else float("nan"),
            "status": "ok" if len(ok) else ("no_data" if g["skipped"].all() or group == "runtime" else "no_method_output"),
        }
    return out
