"""T2s: label accuracy on single-action programs (an addition to the spec,
not a table of the spec). Same cells as T2, restricted to the main units with
one action, so the baselines can be read next to a single-action predictor."""

from __future__ import annotations

from typing import Any

from .. import metrics as M
from ..bootstrap import aggregate
from .common import SplitData, coverage_text, is_full_coverage, load_split, write_per_parent
from .render import Cell, Table, write_table
from .t2_accuracy import MAIN_COLUMNS, companion_cell, mae_cell, method_sort_key


def _single_action_units(data: SplitData, stratum: str | None) -> list[str]:
    main = data.main_units()
    units = data.units.set_index("unit_id")
    ids = [u for u in main if int(units.loc[u, "n_actions"]) == 1]
    if stratum is None:
        return ids
    strata = data.strata("all")
    return [u for u in ids if strata.get(u) == stratum]


def build_t2s(config: dict) -> tuple[Table, list[dict[str, Any]]]:
    datasets: dict[str, SplitData] = {}
    for split in sorted({s for s, _, _ in MAIN_COLUMNS}):
        try:
            datasets[split] = load_split(config, split)
        except KeyError:
            continue
    table = Table(name="T2s_single_action", title="T2s. Label accuracy on single-action programs: per-parent effect MAE and Kendall tau, main units with one action")
    rows: list[dict[str, Any]] = []
    methods = sorted({m for d in datasets.values() for m in d.methods}, key=method_sort_key)
    for block, target in (("mae", "d_c4"),):
        table.block_titles[block] = "Per-parent effect MAE on `d_c4`, `one_shot`, nats per token"
        for split, label, stratum in MAIN_COLUMNS:
            data = datasets.get(split)
            if data is None:
                table.add(Cell(block, "noise floor", label, status="no_data"))
                continue
            units = _single_action_units(data, stratum)
            parents = sorted(data.units.loc[data.units["unit_id"].isin(set(units)), "parent"].unique())
            nf = data.noise_floor(parents, "c4")
            table.add(Cell(block, "noise floor", label, value=nf["value"], ci_low=nf["low"], ci_high=nf["high"], n_units=len(units), n_parents=nf["n_parents"],
                           status="ok" if units and nf["n_parents"] else "no_data"))
            table.add(Cell(block, "units", label, value=float(len(units)), kind="count"))
        for method in methods:
            for split, label, stratum in MAIN_COLUMNS:
                data = datasets.get(split)
                if data is None or method not in data.predictions:
                    table.add(Cell(block, method, label, status="no_method_output"))
                    continue
                units = _single_action_units(data, stratum)
                cell, _s, scored = mae_cell(data, method, target, "one_shot", units, block=block, column=label, row=method, per_parent_rows=rows)
                table.add(cell)
                if not is_full_coverage(method):
                    covered = sorted(scored["unit_id"]) if len(scored) else []
                    table.add(companion_cell(data, "parent_copy", target, "one_shot", covered, block, label, f"parent_copy on {method} units", rows))
    # Kendall tau over all single-action programs of a parent (the team's parent-level definition, for comparison)
    block = "tau_parent"
    table.block_titles[block] = "Kendall tau-b over all single-action programs of a parent (parent-level, no tie threshold), then averaged over parents"
    for method in methods:
        for split, label, stratum in MAIN_COLUMNS:
            data = datasets.get(split)
            if data is None or not data.has(method, "d_c4", "one_shot"):
                table.add(Cell(block, method, label, status="no_method_output"))
                continue
            units = _single_action_units(data, stratum)
            frame = M.scored(data.frame(method, "d_c4", "one_shot", units))
            series = M.per_parent_apply(frame, lambda g: M.kendall_tau_b(g["pred"].to_numpy(dtype=float), g["truth"].to_numpy(dtype=float), 0.0) if len(g) >= 2 else float("nan"))
            agg = aggregate(series)
            table.add(Cell(block, method, label, value=agg["value"], ci_low=agg["ci_low"], ci_high=agg["ci_high"], n_units=int(len(frame)), n_parents=agg["n_parents"],
                           coverage=coverage_text(len(frame), len(units)) if len(frame) < len(units) else "", config_hash=data.config_hash(method),
                           status=agg["status"] if len(frame) else "no_data"))
    table.notes.append("An addition to the spec, not one of its tables: the cells of T2 restricted to main units with one action, next to a parent-level Kendall tau that matches the definition in code/wm/metrics.py (all programs of a parent, tau-b, no tie threshold). The spec's set-level ranking metrics are in T3.")
    return table, rows


def write_t2s(config: dict) -> dict[str, str]:
    table, rows = build_t2s(config)
    paths = write_table(config, table)
    paths["per_parent"] = str(write_per_parent(config, table.name, rows))
    return paths
