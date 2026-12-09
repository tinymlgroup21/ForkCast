"""T8 error breakdown (spec section 9.8)."""

from __future__ import annotations

import math
from typing import Any

from ..analyses.breakdown import strata_for_split, stratum_cells
from .common import coverage_text, is_full_coverage, load_split
from .render import Cell, Table, write_table
from .t2_accuracy import method_sort_key

SPLITS = ["heldout_seed", "loso"]
# Smallest number of parents for a shown point value without an interval (G3 and G4 of
# the table-gaps decisions, build log). Below 6 parents a cell has no interval (spec 8.1).
SHOW_FEW_PARENTS = 3


def build_t8(config: dict) -> Table:
    table = Table(name="T8_breakdown", title="T8. Error breakdown by stratum, `d_c4`, mode `one_shot`, main units",
                  show_few_parents=SHOW_FEW_PARENTS)
    for split in SPLITS:
        try:
            data = load_split(config, split)
        except KeyError:
            continue
        methods = sorted([m for m in data.methods if data.has(m, "d_c4", "one_shot")], key=method_sort_key)
        for version, key, title in (("mae", "mae", "per-parent effect MAE"), ("skill", "skill", "skill versus parent_copy")):
            block = f"{split}: {version}"
            table.block_titles[block] = f"Split `{split}`, {title}"
            for group, label, ids in strata_for_split(data):
                row = f"{group}: {label}"
                parents = sorted(data.units.loc[data.units["unit_id"].isin(set(ids)), "parent"].unique())
                table.add(Cell(block, row, "Units", value=float(len(ids)), n_units=len(ids), n_parents=len(parents), kind="count"))
                nf = data.noise_floor(parents, "c4")
                table.add(Cell(block, row, "Noise floor", value=nf["value"], n_parents=nf["n_parents"], status="ok" if not math.isnan(nf["value"]) else "no_data"))
                cells = stratum_cells(data, methods, ids)
                for method in methods:
                    c = cells[method]
                    agg = c[key]
                    status = agg.get("status", "no_data")
                    if version == "skill" and method == "parent_copy":
                        continue
                    cov = ""
                    if c.get("n_units") is not None and c.get("n_total") and (not is_full_coverage(method) or c["n_units"] < c["n_total"]):
                        cov = coverage_text(c["n_units"], c["n_total"])
                    table.add(Cell(block, row, method, value=agg.get("value", float("nan")), ci_low=agg.get("ci_low", float("nan")),
                                   ci_high=agg.get("ci_high", float("nan")), n_units=c.get("n_units"), n_parents=agg.get("n_parents"),
                                   coverage=cov, config_hash=data.config_hash(method), status=status))
    table.notes.append("Per-parent averaging within each stratum (spec section 9.8). On `heldout_seed` the stage strata hold 3 parents and the size strata 6, so stage rows carry no interval there; `loso` has 18 parents per stage.")
    table.notes.append(f"A cell with {SHOW_FEW_PARENTS} to 5 parents shows its point value, the mean over its parents, with the number of parents and no interval, for example `0.0548 (3 parents, no interval)`. The CSV keeps its status `too_few_parents`. Read such a value as the mean over 3 to 5 parents, without a measure of its uncertainty. A cell with fewer than {SHOW_FEW_PARENTS} parents stays `n/a (too_few_parents)`. Only T8 shows these values.")
    table.notes.append("Effect strata are on the measured |d_c4| (spec section 8.5). The top-10 percent threshold is the 90th percentile of |d_c4| over the main units of the split, pooled over folds for `loso`, and is printed in the row label.")
    return table


def write_t8(config: dict) -> dict[str, str]:
    return write_table(config, build_t8(config))
