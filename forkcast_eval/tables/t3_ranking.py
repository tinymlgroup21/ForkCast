"""T3 program ranking (spec sections 5.3, 8.3 and 9.3)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .. import metrics as M
from ..bootstrap import aggregate
from .common import SplitData, coverage_text, is_full_coverage, load_split, write_per_parent
from .render import Cell, Table, write_table
from .t2_accuracy import method_sort_key

SPLITS = ["heldout_seed", "loso", "new_programs", "new_programs_other", "heldout_stage", "heldout_stage_b", "heldout_size", "new_family"]
METRIC_COLUMNS = [("sibling_mae", "Sibling MAE"), ("kendall_tau", "Kendall tau"), ("top1", "Top-1"),
                  ("regret_at_1", "Regret at 1"), ("regret_at_k", "Regret at 3")]
REPLICATE_FILTER: dict[str, dict[str, str]] = {
    "heldout_size": {"size_label": "410m"},
    "heldout_stage": {"stage": "step143000"},
    "heldout_stage_b": {"stage": "step143000"},
}
NO_REPLICATE_ROW = ("new_programs", "new_programs_other")


def _frame_for_ranking(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[["unit_id", "parent", "pred", "q10", "q90", "truth", "available"]]


def _add_metric_cells(table: Table, block: str, row: str, series: dict[str, pd.Series], counts: dict[str, int],
                      config_hash: str = "", coverage: str = "", per_parent_rows: list | None = None) -> None:
    for key, label in METRIC_COLUMNS:
        s = series[key]
        agg = aggregate(s)
        n_sets = counts["n_sets_regret_k"] if key == "regret_at_k" else counts["n_sets"]
        status = agg["status"] if n_sets > 0 else "insufficient_sets"
        if key == "kendall_tau" and len(s) == 0 and counts["n_sets"] > 0:
            status = "no_data"
        table.add(Cell(block, row, label, value=agg["value"], ci_low=agg["ci_low"], ci_high=agg["ci_high"], n_units=counts["n_units"],
                       n_parents=agg["n_parents"], n_sets=n_sets, coverage=coverage, config_hash=config_hash, status=status))
        if per_parent_rows is not None:
            for parent, v in s.items():
                per_parent_rows.append({"block": block, "row": row, "column": label, "parent": parent, "value": v})


def noise_floor_ranking(data: SplitData, split: str, tau: dict[str, float]) -> tuple[dict[str, pd.Series], dict[str, int]] | None:
    """Section 5.3: replicate effects as the prediction on the replicate parents' sets."""
    if split in NO_REPLICATE_ROW:
        return None
    u = data.units
    mask = u["labelled"] & ~u["tag_cpt"] & u["has_replicate"] & u["d_c4_rep"].notna()
    for col, value in REPLICATE_FILTER.get(split, {}).items():
        mask &= u[col] == value
    rep = u[mask]
    if len(rep) == 0:
        return None
    frame = pd.DataFrame({"unit_id": rep["unit_id"].to_numpy(), "parent": rep["parent"].to_numpy(), "pred": rep["d_c4_rep"].to_numpy(dtype=float),
                          "q10": np.nan, "q90": np.nan, "truth": rep["d_c4"].to_numpy(dtype=float), "available": True})
    sets = M.candidate_sets(rep)
    return M.ranking_per_parent(frame, sets, tau)


def build_t3(config: dict) -> tuple[Table, list[dict[str, Any]]]:
    table = Table(name="T3_ranking", title="T3. Program ranking within candidate sets (target `d_c4`, mode `one_shot`, main units)")
    per_parent_rows: list[dict[str, Any]] = []
    for split in SPLITS:
        try:
            data = load_split(config, split)
        except KeyError:
            continue
        block = split
        table.block_titles[block] = f"Split `{split}`"
        main_ids = data.main_units()
        main = data.units[data.units["unit_id"].isin(set(main_ids))]
        sets = M.candidate_sets(main)
        tau = data.tau_tie("c4")
        tau_low = dict(zip(data.tau.loc[data.tau["text_set"] == "c4", "parent"], data.tau.loc[data.tau["text_set"] == "c4", "tau_tie_low"]))
        tau_high = dict(zip(data.tau.loc[data.tau["text_set"] == "c4", "parent"], data.tau.loc[data.tau["text_set"] == "c4", "tau_tie_high"]))
        n_total_sets = sum(1 for ids in sets.values() if len(ids) >= 3)

        nf = noise_floor_ranking(data, split, tau)
        if nf is None:
            for _key, label in METRIC_COLUMNS:
                table.add(Cell(block, "noise floor", label, status="no_data"))
        else:
            series, counts = nf
            _add_metric_cells(table, block, "noise floor", series, counts, per_parent_rows=per_parent_rows)
        for label in ("80 percent coverage", "Interval width"):
            table.add(Cell(block, "noise floor", label, status="no_data"))

        methods = sorted(data.methods, key=method_sort_key)
        for method in methods:
            if not data.has(method, "d_c4", "one_shot"):
                continue
            row = "chance (parent_copy)" if method == "parent_copy" else method
            frame = _frame_for_ranking(data.frame(method, "d_c4", "one_shot", main_ids))
            series, counts = M.ranking_per_parent(frame, sets, tau)
            cov = ""
            if not is_full_coverage(method):
                cov = f"{counts['n_sets']} of {n_total_sets} sets"
            _add_metric_cells(table, block, row, series, counts, data.config_hash(method), cov, per_parent_rows)
            cov_series = M.coverage_per_parent(frame)
            wid_series = M.width_per_parent(frame)
            n_scored = int(len(M.scored(frame)))
            for label, s in (("80 percent coverage", cov_series), ("Interval width", wid_series)):
                agg = aggregate(s)
                table.add(Cell(block, row, label, value=agg["value"], ci_low=agg["ci_low"], ci_high=agg["ci_high"], n_units=n_scored,
                               n_parents=agg["n_parents"], coverage=coverage_text(n_scored, len(main_ids)) if n_scored < len(main_ids) else "",
                               config_hash=data.config_hash(method), status=agg["status"] if n_scored else "no_data"))
            # sensitivity block: tie threshold at its bootstrap bounds
            sens = f"{split}: tie threshold sensitivity"
            table.block_titles[sens] = f"Split `{split}`: Kendall tau and top-1 with `tau_tie_low` and `tau_tie_high`, and the share of within-set measured pairs counted as tied"
            for name, tt in (("tau_tie", tau), ("tau_tie_low", tau_low), ("tau_tie_high", tau_high)):
                s2, c2 = M.ranking_per_parent(frame, sets, tt)
                for key, label in (("kendall_tau", "Kendall tau"), ("top1", "Top-1")):
                    agg = aggregate(s2[key])
                    table.add(Cell(sens, row, f"{label} ({name})", value=agg["value"], ci_low=agg["ci_low"], ci_high=agg["ci_high"],
                                   n_sets=c2["n_sets"], n_parents=agg["n_parents"], config_hash=data.config_hash(method),
                                   status=agg["status"] if c2["n_sets"] else "insufficient_sets"))
                share = c2["tied_pairs"] / c2["pairs"] if c2["pairs"] else float("nan")
                table.add(Cell(sens, row, f"Tied pairs share ({name})", value=share, n_sets=c2["n_sets"],
                               status="ok" if c2["pairs"] else "insufficient_sets"))
            # size-2 sets block
            two = f"{split}: sets of size 2"
            table.block_titles[two] = f"Split `{split}`: candidate sets of exactly 2 units (dropped from the main block, Q3)"
            s3, c3 = M.ranking_per_parent(frame, {k: v for k, v in sets.items() if len(v) == 2}, tau, min_size=2)
            for key, label in (("sibling_mae", "Sibling MAE"), ("top1", "Top-1"), ("regret_at_1", "Regret at 1")):
                agg = aggregate(s3[key])
                table.add(Cell(two, row, label, value=agg["value"], ci_low=agg["ci_low"], ci_high=agg["ci_high"], n_sets=c3["n_sets"],
                               n_parents=agg["n_parents"], config_hash=data.config_hash(method), status=agg["status"] if c3["n_sets"] else "insufficient_sets"))
        table.notes.append(f"`{split}`: {n_total_sets} candidate sets of size 3 or more on the main units, {sum(1 for ids in sets.values() if len(ids) == 2)} of size 2, {sum(1 for ids in sets.values() if len(ids) == 1)} of size 1.")
    table.notes.append("Cells follow spec section 8.3: per set, then per parent, then the parent mean with the bootstrap of section 8.1. `n_sets` is in the CSV. Regret at 3 uses sets with more than 3 units only.")
    table.notes.append("The noise floor row uses the replicate effect as the prediction on the candidate sets of the replicate parents (spec section 5.3): the 410M replicate parents for `heldout_size`, the 143k parents for the stage splits, and no row for the program splits.")
    table.notes.append("The chance row is `parent_copy`: every prediction equal, so its sibling MAE is the within-set mean absolute deviation of the measured effects and its Kendall tau is undefined.")
    table.notes.append("Partial-coverage methods are scored on the subset of each set where they are available, keeping sets with 3 or more such units; their cells state the number of sets kept.")
    return table, per_parent_rows


def write_t3(config: dict) -> dict[str, str]:
    table, rows = build_t3(config)
    paths = write_table(config, table)
    paths["per_parent"] = str(write_per_parent(config, table.name, rows))
    return paths
