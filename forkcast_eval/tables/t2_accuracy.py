"""T2 label accuracy, the main result (spec section 9.2)."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from .. import metrics as M
from ..bootstrap import aggregate
from ..loader import TEXT_SET_NAMES
from .common import SplitData, coverage_text, is_full_coverage, load_split, write_per_parent
from .render import Cell, Table, write_table

MAIN_COLUMNS: list[tuple[str, str, str | None]] = [
    ("heldout_seed", "Held-out seed", None),
    ("loso", "Leave one seed out", None),
    ("new_programs", "New programs, seen", "seen"),
    ("new_programs", "New programs, new", "new"),
    ("heldout_stage", "Held-out stage", None),
    ("heldout_size", "Held-out size", None),
    ("new_family", "New family", None),
]
EXTRA_COLUMNS: list[tuple[str, str, str | None]] = [
    ("heldout_stage_b", "Held-out stage, variant b", None),
    ("new_programs_other", "New programs, other families, seen", "seen"),
    ("new_programs_other", "New programs, other families, new", "new"),
]
METHOD_ORDER = ["parent_copy", "program_mean", "action_mean", "lookup", "gbdt", "scaling_law", "tabpfn", "fewshot_llm", "latent_wm", "forkcast"]


def method_sort_key(name: str) -> tuple[int, str]:
    base = name.split(":")[0]
    return (METHOD_ORDER.index(base) if base in METHOD_ORDER else len(METHOD_ORDER), name)


def _units_for(data: SplitData, stratum: str | None, population: str) -> list[str]:
    if population == "cpt":
        return data.cpt_units()
    main = data.main_units()
    if stratum is None:
        return main
    strata = data.strata("all")
    return [u for u in main if strata.get(u) == stratum]


def mae_cell(data: SplitData, method: str, target: str, mode: str, unit_ids: list[str], reference: pd.DataFrame | None = None,
             per_parent_rows: list | None = None, block: str = "", column: str = "", row: str = "") -> tuple[Cell, pd.Series, pd.DataFrame]:
    """One MAE cell for a method on the given units. Returns the cell, the
    per-parent series and the scored frame (for companion cells)."""
    frame = data.frame(method, target, mode, unit_ids)
    if len(frame) == 0:
        return Cell(block, row, column, status="no_method_output"), pd.Series(dtype=float), frame
    scored_frame = M.scored(frame)
    n_total = len(unit_ids)
    series = M.mae_per_parent(scored_frame)
    agg = aggregate(series)
    status = agg["status"]
    cov = ""
    if not is_full_coverage(method) or len(scored_frame) < n_total:
        cov = coverage_text(len(scored_frame), n_total)
    if len(scored_frame) == 0:
        status = "no_data"
    cell = Cell(block, row, column, value=agg["value"], ci_low=agg["ci_low"], ci_high=agg["ci_high"], n_units=len(scored_frame),
                n_parents=agg["n_parents"], coverage=cov, config_hash=data.config_hash(method), status=status)
    if per_parent_rows is not None:
        for parent, v in series.items():
            per_parent_rows.append({"block": block, "row": row, "column": column, "parent": parent, "value": v})
    return cell, series, scored_frame


def companion_cell(data: SplitData, reference: str, target: str, mode: str, covered_units: list[str], block: str, column: str, row: str,
                   per_parent_rows: list | None = None) -> Cell:
    """`parent_copy` (or another reference) on the units a partial method covers."""
    if not covered_units or not data.has(reference, target, mode):
        return Cell(block, row, column, status="no_method_output" if covered_units else "no_data")
    cell, _, _ = mae_cell(data, reference, target, mode, covered_units, block=block, column=column, row=row, per_parent_rows=per_parent_rows)
    cell.coverage = coverage_text(cell.n_units or 0, len(covered_units))
    return cell


def fill_block(table: Table, block: str, datasets: dict[str, SplitData], columns: list[tuple[str, str, str | None]], target: str,
               population: str, per_parent_rows: list, skill: bool = False) -> None:
    methods = sorted({m for d in datasets.values() for m in d.methods}, key=method_sort_key)
    mode = "one_shot"
    # noise floor row
    for split, label, stratum in columns:
        data = datasets.get(split)
        if data is None:
            table.add(Cell(block, "noise floor", label, status="no_data"))
            continue
        units = _units_for(data, stratum, population)
        parents = sorted(data.units.loc[data.units["unit_id"].isin(set(units)), "parent"].unique())
        text_set = target[2:] if target.startswith("d_") else "c4"
        nf = data.noise_floor(parents, text_set)
        table.add(Cell(block, "noise floor", label, value=nf["value"], ci_low=nf["low"], ci_high=nf["high"], n_units=len(units),
                       n_parents=nf["n_parents"], status="ok" if not math.isnan(nf["value"]) else "no_data"))
    for method in methods:
        for split, label, stratum in columns:
            data = datasets.get(split)
            row = method
            if data is None or method not in data.predictions:
                table.add(Cell(block, row, label, status="no_method_output"))
                if not is_full_coverage(method):
                    table.add(Cell(block, f"parent_copy on {method} units", label, status="no_method_output"))
                continue
            units = _units_for(data, stratum, population)
            if skill:
                frame = data.frame(method, target, mode, units)
                ref = data.frame("parent_copy", target, mode, units) if data.has("parent_copy", target, mode) else None
                if len(frame) == 0 or ref is None or len(ref) == 0:
                    table.add(Cell(block, row, label, status="no_method_output"))
                    continue
                series = M.skill_per_parent(frame, ref)
                agg = aggregate(series)
                n_units = len(set(M.scored(frame)["unit_id"]) & set(M.scored(ref)["unit_id"]))
                table.add(Cell(block, row, label, value=agg["value"], ci_low=agg["ci_low"], ci_high=agg["ci_high"], n_units=n_units,
                               n_parents=agg["n_parents"], config_hash=data.config_hash(method), status=agg["status"] if n_units else "no_data"))
                for parent, v in series.items():
                    per_parent_rows.append({"block": block, "row": row, "column": label, "parent": parent, "value": v})
                continue
            cell, _series, scored_frame = mae_cell(data, method, target, mode, units, block=block, column=label, row=row, per_parent_rows=per_parent_rows)
            table.add(cell)
            if not is_full_coverage(method):
                covered = sorted(scored_frame["unit_id"]) if len(scored_frame) else []
                table.add(companion_cell(data, "parent_copy", target, mode, covered, block, label, f"parent_copy on {method} units", per_parent_rows))
            elif method.split(":")[0] == "gbdt" and data.has("lookup", target, mode):
                lookup_frame = M.scored(data.frame("lookup", target, mode, units))
                covered = sorted(lookup_frame["unit_id"]) if len(lookup_frame) else []
                table.add(companion_cell(data, method, target, mode, covered, block, label, f"{method} on lookup units", per_parent_rows))


def build_t2(config: dict) -> tuple[Table, list[dict[str, Any]]]:
    splits = sorted({s for s, _, _ in MAIN_COLUMNS + EXTRA_COLUMNS})
    datasets: dict[str, SplitData] = {}
    for split in splits:
        try:
            datasets[split] = load_split(config, split)
        except KeyError:
            continue
    table = Table(name="T2_label_accuracy", title="T2. Label accuracy: per-parent effect MAE on the main units")
    per_parent_rows: list[dict[str, Any]] = []
    table.block_titles["d_c4"] = "Main result: `d_c4`, mode `one_shot`, main units, nats per token"
    fill_block(table, "d_c4", datasets, MAIN_COLUMNS, "d_c4", "main", per_parent_rows)
    for t in TEXT_SET_NAMES:
        if t == "c4":
            continue
        table.block_titles[f"d_{t}"] = f"Other text set: `d_{t}`, main units"
        fill_block(table, f"d_{t}", datasets, MAIN_COLUMNS, f"d_{t}", "main", per_parent_rows)
    table.block_titles["cpt"] = "cpt units (continue-training programs), `d_c4`"
    fill_block(table, "cpt", datasets, MAIN_COLUMNS, "d_c4", "cpt", per_parent_rows)
    table.block_titles["extra_splits"] = "Further splits: `heldout_stage_b` and `new_programs_other`, `d_c4`, main units"
    fill_block(table, "extra_splits", datasets, EXTRA_COLUMNS, "d_c4", "main", per_parent_rows)
    table.block_titles["skill"] = "Skill versus `parent_copy` on `d_c4` (1 is perfect, 0 is no better than copying)"
    fill_block(table, "skill", datasets, MAIN_COLUMNS, "d_c4", "main", per_parent_rows, skill=True)
    table.notes.append("Cell: per-parent effect MAE with the 95 percent parent bootstrap interval (spec section 8.1). `loso` pools the per-parent values of the six folds. Columns with fewer than 6 parents carry no interval (status `too_few_parents`); their per-parent values are in `T2_label_accuracy.per_parent.csv`.")
    table.notes.append("The noise floor row is the mean `tau_tie` over the score parents (spec section 5.6) with the means of its pair-bootstrap bounds, which do not cover the seed-transfer assumption.")
    table.notes.append("Partial-coverage methods show their coverage as `available of score units` and are followed by `parent_copy` on the same units. A full-coverage method with unavailable rows shows its coverage too.")
    return table, per_parent_rows


def write_t2(config: dict) -> dict[str, str]:
    table, rows = build_t2(config)
    paths = write_table(config, table)
    paths["per_parent"] = str(write_per_parent(config, table.name, rows))
    return paths
