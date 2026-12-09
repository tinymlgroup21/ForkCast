"""T5 order effects and T5b sibling interactions (spec section 9.5)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .. import metrics as M
from .. import noise as N
from ..analyses import interactions as I
from ..analyses import order_effects as O
from ..config import results_root
from ..tableio import read_parquet
from .common import is_full_coverage, load_split
from .render import Cell, Table, write_table

STAGE_ORDER = ["step4000", "step16000", "step64000", "step100000", "step120000", "step143000", "final"]
# Methods scored in a predicted block of their own besides the best full-coverage method
# (decision G1 of the table-gaps build and choice 97, build log). A config overrides the
# list with `tables.predicted_methods`.
DEFAULT_PREDICTED_METHODS = ["gbdt:with_history", "forkcast:effects", "forkcast", "forkcast:effects:oneshot", "forkcast:oneshot"]
T5B_PAIRS = (("prune", "quant"), ("prune", "train"), ("train", "quant"), ("train", "prune"))
T5B_CPT_PAIRS = (("train", "prune"), ("train", "quant"))


def _labelled_main(config: dict) -> pd.DataFrame:
    units = read_parquet(results_root(config) / "data" / "unit_table.parquet")
    return units[units["labelled"]]


def _tau_maps(config: dict) -> tuple[dict[str, float], dict[str, float]]:
    tau = N.read_tau_tie(config)
    c4 = tau[tau["text_set"] == "c4"]
    return dict(zip(c4["parent"], c4["tau_90"])), dict(zip(c4["parent"], c4["tau_90_triple"]))


def best_full_coverage_method(config: dict) -> tuple[str | None, str]:
    """The full-coverage method with the lowest `loso` MAE, else on `heldout_seed`."""
    for split in ("loso", "heldout_seed"):
        try:
            data = load_split(config, split)
        except KeyError:
            continue
        best, best_mae = None, math.inf
        for method in data.methods:
            if not is_full_coverage(method) or not data.has(method, "d_c4", "one_shot"):
                continue
            frame = data.frame(method, "d_c4", "one_shot", data.main_units())
            if len(frame) == 0 or not frame["available"].all():
                continue
            agg = M.effect_mae(frame)
            if agg["value"] < best_mae:
                best, best_mae = method, agg["value"]
        if best is not None:
            return best, split
    return None, ""


def predicted_methods(config: dict) -> list[str]:
    """The methods with a predicted block of their own besides the best one (`tables.predicted_methods`)."""
    value = (config.get("tables") or {}).get("predicted_methods")
    return list(DEFAULT_PREDICTED_METHODS if value is None else value)


def _pred_by_unit(data, method: str) -> dict[str, float]:
    frame = data.frame(method, "d_c4", "one_shot")
    return dict(zip(frame.loc[frame["available"], "unit_id"], frame.loc[frame["available"], "pred"]))


def _heldout_seed(config: dict):
    try:
        return load_split(config, "heldout_seed")
    except KeyError:
        return None


def _stat_cells(table: Table, block: str, row: str, stats: dict[str, Any], count_key: str, count_label: str) -> None:
    n = stats.get(count_key, 0)
    table.add(Cell(block, row, count_label, value=float(n), kind="count"))
    for key, label in (("mean", "Mean"), ("median", "Median"), ("mean_abs", "Mean absolute"), ("share_above_noise", "Share above noise")):
        v = stats.get(key, float("nan"))
        table.add(Cell(block, row, label, value=v, n_units=n, status="ok" if n and not (isinstance(v, float) and math.isnan(v)) else "no_data"))
    if "share_milder_first_better" in stats:
        v = stats["share_milder_first_better"]
        table.add(Cell(block, row, "Share where the milder step first is better", value=v, n_units=stats.get("n_milder_defined", 0),
                       status="ok" if stats.get("n_milder_defined", 0) and not math.isnan(v) else "no_data"))


def build_t5(config: dict) -> Table:
    lab = _labelled_main(config)
    tau_90, _ = _tau_maps(config)
    pairs = O.order_effect_pairs(lab)
    table = Table(name="T5_order_effects", title="T5. Order effects Omega = d(A then B) - d(B then A), `d_c4`, nats per token")
    block = "measured"
    table.block_titles[block] = "Measured, all labelled train and val units"
    rows = [("prune then train versus train then prune", pairs[pairs["row_type"] == "prune then train versus train then prune"]),
            ("prune then quant versus quant then prune", pairs.iloc[0:0]),
            ("other (same multiset, three actions)", pairs[pairs["row_type"] == "other (same multiset, three actions)"])]
    for name, sub in rows:
        _stat_cells(table, block, name, O.summarize_omega(sub, tau_90), "pairs", "Pairs")
    pt = pairs[pairs["row_type"] == "prune then train versus train then prune"]
    for kind, label in (("prune_lora", "prune and LoRA"), ("prune_ft", "prune and full fine-tuning")):
        _stat_cells(table, block, f"  by recovery kind: {label}", O.summarize_omega(pt[pt["kind"] == kind], tau_90), "pairs", "Pairs")
    for stage in [s for s in STAGE_ORDER if s in set(pt["stage"])]:
        _stat_cells(table, block, f"  by stage: {stage}", O.summarize_omega(pt[pt["stage"] == stage], tau_90), "pairs", "Pairs")
    for size in sorted(set(pt["size_label"])):
        _stat_cells(table, block, f"  by size: {size}", O.summarize_omega(pt[pt["size_label"] == size], tau_90), "pairs", "Pairs")
    table.notes.append("The second row is empty by construction: no registered program quantizes before another action (spec section 2.2).")
    table.notes.append("Share above noise: share of pairs with |Omega| above `tau_90` of the parent (spec section 5.6), to be read against the 10 percent expected under pure noise.")
    table.notes.append("Milder step first: the single action with the smaller single-action `d_c4` on the same parent is the milder one; the share counts pairs where the ordering with that action first has the lower effect, over pairs where both single-action units exist and differ.")

    best, split_used = best_full_coverage_method(config)
    pblock = "predicted"
    data = None
    if best is None:
        table.block_titles[pblock] = "Predicted: no full-coverage method available"
        table.add(Cell(pblock, "prune then train versus train then prune", "Pairs", status="no_method_output"))
    else:
        data = load_split(config, "heldout_seed")
        _predicted_t5_block(table, pblock, f"Predicted by `{best}` (lowest `{split_used}` MAE among full-coverage methods), pairs with both units scored on `heldout_seed`",
                            best, data, rows, tau_90)
    named = [m for m in predicted_methods(config) if m != best]
    if named and data is None:
        data = _heldout_seed(config)
    for method in named:
        block = f"predicted: {method}"
        title = f"Predicted by `{method}`, pairs with both units scored on `heldout_seed`"
        if data is None or not data.has(method, "d_c4", "one_shot"):
            table.block_titles[block] = title
            table.add(Cell(block, "prune then train versus train then prune", "Pairs", status="no_method_output"))
            continue
        _predicted_t5_block(table, block, title, method, data, rows, tau_90)
    if named:
        table.notes.append("Blocks `predicted: <method>` score the methods of `tables.predicted_methods` in the config on the same pairs, whatever their `loso` error. A method without a one-shot `d_c4` file on `heldout_seed` shows `no_method_output`.")
    return table


def _predicted_t5_block(table: Table, block: str, title: str, method: str, data, rows: list[tuple[str, pd.DataFrame]], tau_90: dict[str, float]) -> None:
    """The predicted Omega of one method on the pairs with both units scored, and its summary in block `<block> omega`."""
    pred_by_unit = _pred_by_unit(data, method)
    table.block_titles[block] = title
    for name, sub in rows:
        pp = O.predicted_omega(sub, pred_by_unit)
        stats = O.predicted_summary(pp)
        n = stats.get("pairs", 0)
        table.add(Cell(block, name, "Pairs", value=float(n), kind="count"))
        for key, label in (("mae", "MAE of predicted Omega"), ("sign_agreement", "Sign agreement"), ("mean_pred", "Mean predicted Omega")):
            table.add(Cell(block, name, label, value=stats.get(key, float("nan")), n_units=n, config_hash=data.config_hash(method), status="ok" if n else "no_data"))
        if len(pp):
            _stat_cells(table, block + " omega", name, O.summarize_omega(pp.assign(milder_first_better=np.nan), tau_90, "omega_pred"), "pairs", "Pairs")
    table.block_titles[block + " omega"] = f"Summary of the predicted Omega of `{method}` on the same pairs"


def build_t5b(config: dict) -> Table:
    lab = _labelled_main(config)
    _, tau_90_triple = _tau_maps(config)
    triples = I.interaction_triples(lab)
    table = Table(name="T5b_interactions", title="T5b. Sibling interactions I = d(A then B) - d(A) - d(B), `d_c4`, nats per token")
    block = "measured"
    table.block_titles[block] = "Measured, all labelled train and val units, triples without a cpt action"
    no_cpt = triples[~triples["with_cpt"]]
    for first, second in (("prune", "quant"), ("prune", "train"), ("train", "quant"), ("train", "prune")):
        sub = no_cpt[(no_cpt["first_op"] == first) & (no_cpt["second_op"] == second)]
        _stat_cells(table, block, f"{first} then {second}", I.summarize_interaction(sub, tau_90_triple), "triples", "Triples")
    cpt = triples[triples["with_cpt"]]
    cblock = "cpt"
    table.block_titles[cblock] = "Measured, triples with a cpt action"
    _stat_cells(table, cblock, "all cpt triples", I.summarize_interaction(cpt, tau_90_triple), "triples", "Triples")
    for (first, second), sub in cpt.groupby(["first_op", "second_op"]):
        _stat_cells(table, cblock, f"{first} then {second}", I.summarize_interaction(sub, tau_90_triple), "triples", "Triples")
    mblock = "by method pair"
    table.block_titles[mblock] = "Measured, by method pair (triples without a cpt action)"
    for pair, sub in sorted(no_cpt.groupby("method_pair"), key=lambda kv: (-len(kv[1]), kv[0])):
        _stat_cells(table, mblock, pair, I.summarize_interaction(sub, tau_90_triple), "triples", "Triples")
    sblock = "by stage and size"
    table.block_titles[sblock] = "Measured, by stage and by size (triples without a cpt action)"
    for stage in [s for s in STAGE_ORDER if s in set(no_cpt["stage"])]:
        _stat_cells(table, sblock, f"stage {stage}", I.summarize_interaction(no_cpt[no_cpt["stage"] == stage], tau_90_triple), "triples", "Triples")
    for size in sorted(set(no_cpt["size_label"])):
        _stat_cells(table, sblock, f"size {size}", I.summarize_interaction(no_cpt[no_cpt["size_label"] == size], tau_90_triple), "triples", "Triples")

    ablock = "additive null"
    table.block_titles[ablock] = "Additive null model d(A) + d(B) as a predictor of d(A then B)"
    for first, second in (("prune", "quant"), ("prune", "train"), ("train", "quant"), ("train", "prune")):
        sub = no_cpt[(no_cpt["first_op"] == first) & (no_cpt["second_op"] == second)]
        stats = I.additive_null_summary(sub)
        n = stats.get("triples", 0)
        table.add(Cell(ablock, f"{first} then {second}", "Triples", value=float(n), kind="count"))
        table.add(Cell(ablock, f"{first} then {second}", "MAE of d(A) + d(B) against d(A then B)", value=stats.get("mae_d_ab", float("nan")), n_units=n, status="ok" if n else "no_data"))

    best, split_used = best_full_coverage_method(config)
    pblock = "predicted"
    main_rows = [(f"{first} then {second}", no_cpt[(no_cpt["first_op"] == first) & (no_cpt["second_op"] == second)]) for first, second in T5B_PAIRS]
    cpt_rows = [(f"{first} then {second}", cpt[(cpt["first_op"] == first) & (cpt["second_op"] == second)]) for first, second in T5B_CPT_PAIRS]
    data = None
    if best is None:
        table.block_titles[pblock] = "Predicted: no full-coverage method available"
        table.add(Cell(pblock, "prune then quant", "Triples", status="no_method_output"))
    else:
        data = load_split(config, "heldout_seed")
        _predicted_t5b_block(table, pblock, f"Predicted by `{best}` (lowest `{split_used}` MAE among full-coverage methods), triples with all three units scored on `heldout_seed`",
                             best, data, main_rows)
    named = [m for m in predicted_methods(config) if m != best]
    if named and data is None:
        data = _heldout_seed(config)
    blocks = [(pblock + ": " + m, m, f"Predicted by `{m}`, triples with all three units scored on `heldout_seed`", main_rows) for m in named]
    cpt_title = "triples with a cpt action and all three units scored on `heldout_seed`"
    if best is not None:
        blocks.append(("predicted cpt", best, f"Predicted by `{best}` (lowest `{split_used}` MAE among full-coverage methods), {cpt_title}", cpt_rows))
    blocks += [("predicted cpt: " + m, m, f"Predicted by `{m}`, {cpt_title}", cpt_rows) for m in named]
    for block, method, title, block_rows in blocks:
        if data is None or not data.has(method, "d_c4", "one_shot"):
            table.block_titles[block] = title
            table.add(Cell(block, block_rows[0][0], "Triples", status="no_method_output"))
            continue
        _predicted_t5b_block(table, block, title, method, data, block_rows)
    table.notes.append("Share above noise: share of triples with |I| above `tau_90_triple` of the parent (spec section 5.6), against the 10 percent expected under pure noise.")
    if named:
        table.notes.append("Blocks `predicted: <method>` score the methods of `tables.predicted_methods` in the config on the same triples, whatever their `loso` error. A method without a one-shot `d_c4` file on `heldout_seed` shows `no_method_output`.")
    table.notes.append("Blocks `predicted cpt` score the two rows of the measured cpt block, continued training then pruning and continued training then quantization, on the triples whose three units are all scored on `heldout_seed`.")
    return table


def _predicted_t5b_block(table: Table, block: str, title: str, method: str, data, rows: list[tuple[str, pd.DataFrame]]) -> None:
    """The predicted interactions of one method on the triples with all three units scored."""
    pred_by_unit = _pred_by_unit(data, method)
    table.block_titles[block] = title
    for row, sub in rows:
        pp = I.predicted_interactions(sub, pred_by_unit)
        stats = I.predicted_summary(pp)
        n = stats.get("triples", 0)
        table.add(Cell(block, row, "Triples", value=float(n), kind="count"))
        for key, label in (("mae", "MAE of predicted I"), ("sign_agreement", "Sign agreement"), ("mae_d_ab", "MAE of predicted d(A then B)")):
            table.add(Cell(block, row, label, value=stats.get(key, float("nan")), n_units=n, config_hash=data.config_hash(method), status="ok" if n else "no_data"))
        add = I.additive_null_summary(pp) if len(pp) else {}
        table.add(Cell(block, row, "MAE of d(A) + d(B) on the same triples", value=add.get("mae_d_ab", float("nan")), n_units=n, status="ok" if n else "no_data"))


def write_t5(config: dict) -> dict[str, str]:
    return write_table(config, build_t5(config))


def write_t5b(config: dict) -> dict[str, str]:
    return write_table(config, build_t5b(config))
