"""T4a to T4d, the Markov tests (spec section 9.4)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .. import metrics as M
from ..analyses import markov as MK
from ..bootstrap import aggregate, paired_difference
from ..config import results_root
from ..loader import STATE_FIELDS, TEXT_SET_NAMES
from ..splits import read_manifest
from ..tableio import read_parquet
from .common import SplitData, load_split
from .render import Cell, Table, write_table

STAGE_ORDER = ["step4000", "step16000", "step64000", "step100000", "step120000", "step143000", "final"]
RECOVERABLE_MAE = 0.042  # half the stage_frac spacing between 4k and 16k (section 9.4)
T4A_SPLITS = ["heldout_seed", "loso", "heldout_stage", "heldout_size", "new_family"]
VARIANTS = {"Full state": ("gbdt", "gbdt:with_history"), "Reduced state": ("gbdt:reduced", "gbdt:reduced:with_history")}
# The Markov test with the LLM: each ForkCast variant against the same variant reading a History
# block, on the splits where a history run is planned. Rows show `no_method_output` until both files exist.
LLM_VARIANTS = {"ForkCast state model (`forkcast`)": ("forkcast", "forkcast:with_history"),
                "ForkCast effect model (`forkcast:effects`)": ("forkcast:effects", "forkcast:effects:with_history")}
LLM_SPLITS = ("heldout_seed",)
RATIO_COL = "Gap divided by noise floor"

FULL_FEATURES_ROOT = [f"s0.{f}" for f in STATE_FIELDS] + [f"y0_{t}" for t in TEXT_SET_NAMES] + ["log10_params"]
REDUCED_FEATURES_ROOT = ["log10_params", "y0_c4"]


def _mae_cells(data: SplitData, method: str, unit_ids: list[str]) -> tuple[dict[str, Any], pd.Series]:
    if method not in data.predictions:
        return {"status": "no_method_output", "value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_parents": 0}, pd.Series(dtype=float)
    frame = data.frame(method, "d_c4", "one_shot", unit_ids)
    if len(frame) == 0:
        return {"status": "no_method_output", "value": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_parents": 0}, pd.Series(dtype=float)
    s = M.mae_per_parent(M.scored(frame))
    agg = aggregate(s)
    agg["n_units"] = int(len(M.scored(frame)))
    return agg, s


def _add(table: Table, block: str, row: str, col: str, agg: dict[str, Any], **kw) -> None:
    table.add(Cell(block, row, col, value=agg.get("value", float("nan")), ci_low=agg.get("ci_low", float("nan")),
                   ci_high=agg.get("ci_high", float("nan")), n_units=agg.get("n_units"), n_parents=agg.get("n_parents"),
                   status=agg.get("status", "no_data"), **kw))


def history_from_state_results(config: dict) -> dict[str, Any]:
    """T4d statistics, also used by T4a for the recoverability marks."""
    units = read_parquet(results_root(config) / "data" / "unit_table.parquet")
    trans = read_parquet(results_root(config) / "data" / "transition_table.parquet")
    pythia = units[(units["family"] == "pythia") & units["labelled"]]
    roots = pythia.drop_duplicates("parent").copy()
    roots["log10_params"] = np.log10(roots["params_exact"].to_numpy(dtype=float))
    roots["h.stage_frac"] = roots["stage_frac"]
    out: dict[str, Any] = {}
    for state_name, cols in (("full", FULL_FEATURES_ROOT), ("reduced", REDUCED_FEATURES_ROOT)):
        res = MK.history_from_state(roots, cols, int(config["seed"]))
        out[f"roots:{state_name}"] = {"n": len(roots), "stats": res,
                                     "stage_frac_mae_by_stage": MK.stage_frac_mae_by_stage(roots, res["stage_frac"]["oof_prediction"])}
    # roots and nodes: every labelled non-quantized node state plus the roots
    nodes = trans[(trans["family"] == "pythia") & trans["avail_dst_state"] & ~trans["dst_sealed"]].copy()
    node_rows = pd.DataFrame({"parent": nodes["parent"].to_numpy(), "stage": nodes["stage"].to_numpy(),
                              "h.stage_frac": nodes["stage_frac"].to_numpy(dtype=float), "h.tokens_seen": nodes["h.tokens_seen"].to_numpy(dtype=float),
                              "h.current_lr": nodes["h.current_lr"].to_numpy(dtype=float)})
    for f in STATE_FIELDS:
        node_rows[f"s0.{f}"] = nodes[f"dst.{f}"].to_numpy(dtype=float)
    for t in TEXT_SET_NAMES:
        node_rows[f"y0_{t}"] = nodes[f"dst.nll_{t}"].to_numpy(dtype=float)
    cards = read_parquet(results_root(config) / "data" / "model_cards.parquet").set_index("parent")
    node_rows["log10_params"] = np.log10(cards.loc[node_rows["parent"], "params_exact"].to_numpy(dtype=float))
    root_rows = roots[["parent", "stage", "h.stage_frac", "h.tokens_seen", "h.current_lr", "log10_params"] + [f"s0.{f}" for f in STATE_FIELDS] + [f"y0_{t}" for t in TEXT_SET_NAMES]]
    both = pd.concat([root_rows, node_rows[root_rows.columns]], ignore_index=True)
    for state_name, cols in (("full", FULL_FEATURES_ROOT), ("reduced", REDUCED_FEATURES_ROOT)):
        res = MK.history_from_state(both, cols, int(config["seed"]))
        out[f"roots_and_nodes:{state_name}"] = {"n": len(both), "stats": res,
                                                "stage_frac_mae_by_stage": MK.stage_frac_mae_by_stage(both, res["stage_frac"]["oof_prediction"])}
    return out


def build_t4a(config: dict, t4d: dict[str, Any] | None = None) -> Table:
    t4d = t4d or history_from_state_results(config)
    recover = t4d["roots:full"]["stage_frac_mae_by_stage"]
    recover_reduced = t4d["roots:reduced"]["stage_frac_mae_by_stage"]
    table = Table(name="T4a_history_ablation", title="T4a. History ablation: `gbdt` with and without history features, `d_c4`, main units")
    for split in T4A_SPLITS:
        try:
            data = load_split(config, split)
        except KeyError:
            continue
        block = split
        table.block_titles[block] = f"Split `{split}`, pooled"
        main = data.main_units()
        parents = sorted(data.units.loc[data.units["unit_id"].isin(set(main)), "parent"].unique())
        nf = data.noise_floor(parents)
        pairs = dict(VARIANTS)
        if split in LLM_SPLITS:
            pairs.update(LLM_VARIANTS)
        for row, (without, with_h) in pairs.items():
            a, sa = _mae_cells(data, without, main)
            b, sb = _mae_cells(data, with_h, main)
            _add(table, block, row, "Without history", a, config_hash=data.config_hash(without) if without in data.predictions else "")
            _add(table, block, row, "With history", b, config_hash=data.config_hash(with_h) if with_h in data.predictions else "")
            if len(sa) and len(sb):
                gap = paired_difference(sb, sa)
                _add(table, block, row, "Gap, with minus without", gap)
                ratio = gap["value"] / nf["value"] if math.isfinite(gap["value"]) and math.isfinite(nf["value"]) and nf["value"] > 0 else float("nan")
                table.add(Cell(block, row, RATIO_COL, value=ratio, n_parents=gap.get("n_parents"),
                               status="ok" if math.isfinite(ratio) else (gap.get("status") if gap.get("status") != "ok" else "no_data")))
            else:
                table.add(Cell(block, row, "Gap, with minus without", status="no_method_output"))
                table.add(Cell(block, row, RATIO_COL, status="no_method_output"))
        table.add(Cell(block, "Noise floor", "Without history", value=nf["value"], ci_low=nf["low"], ci_high=nf["high"], n_parents=nf["n_parents"], status="ok" if not math.isnan(nf["value"]) else "no_data"))
        lk, _ = _mae_cells(data, "lookup", main)
        table.add(Cell(block, "Lookup (history only)", "Without history", status="no_data", text="n/a"))
        _add(table, block, "Lookup (history only)", "With history", lk, coverage=f"{lk.get('n_units', 0)} of {len(main)}" if lk.get("n_units") else "")
        # per stage stratum
        sblock = f"{split}: by stage"
        table.block_titles[sblock] = f"Split `{split}`, per stage stratum of the score parents, with the T4d root `stage_frac` MAE of the stratum"
        units = data.units.set_index("unit_id")
        stages = [s for s in STAGE_ORDER if s in set(units.loc[main, "stage"])]
        for stage in stages:
            ids = [u for u in main if units.loc[u, "stage"] == stage]
            for row, (without, with_h) in VARIANTS.items():
                a, sa = _mae_cells(data, without, ids)
                b, sb = _mae_cells(data, with_h, ids)
                label = f"{row}, {stage}"
                _add(table, sblock, label, "Without history", a)
                _add(table, sblock, label, "With history", b)
                if len(sa) and len(sb):
                    _add(table, sblock, label, "Gap, with minus without", paired_difference(sb, sa))
                else:
                    table.add(Cell(sblock, label, "Gap, with minus without", status="no_method_output"))
                mae_map = recover if row == "Full state" else recover_reduced
                mae = mae_map.get(stage, float("nan"))
                mark = "history recoverable" if math.isfinite(mae) and mae < RECOVERABLE_MAE else ("not recoverable" if math.isfinite(mae) else "n/a")
                table.add(Cell(sblock, label, "T4d root stage_frac MAE", value=mae, status="ok" if math.isfinite(mae) else "no_data"))
                table.add(Cell(sblock, label, "Reading", text=mark, kind="text", status="ok" if mark != "n/a" else "no_data"))
    table.notes.append("Reading rule (spec section 9.4): a gap above its paired bootstrap interval is evidence against the Markov hypothesis for that state. A gap inside the interval supports it only where the history fields are not recoverable from the state, so strata marked `history recoverable` (root `stage_frac` out-of-fold MAE below 0.042) do not count as evidence for the hypothesis. The noise floor is shown for scale only.")
    table.notes.append(f"{RATIO_COL}: the point value of the gap over the noise floor of the split, for scale. It has no interval of its own. The pooled blocks only.")
    table.notes.append("The ForkCast rows (`heldout_seed` only) compare a ForkCast variant with the same variant reading a History block in every state record "
                       "(`forkcast:with_history`, `forkcast:effects:with_history`). They show `no_method_output` until both prediction files exist.")
    return table


def build_t4b(config: dict) -> Table:
    table = Table(name="T4b_residual", title="T4b. Residual test: history fields predicting the residuals of the history-free `gbdt`, out of fold")
    units = read_parquet(results_root(config) / "data" / "unit_table.parquet")
    for split in ("heldout_seed", "loso"):
        try:
            data = load_split(config, split)
        except KeyError:
            continue
        block = split
        table.block_titles[block] = f"Split `{split}`, score units"
        main = data.main_units()
        parents = sorted(data.units.loc[data.units["unit_id"].isin(set(main)), "parent"].unique())
        nf = data.noise_floor(parents)["value"]
        units_idx = units.set_index("unit_id")
        for row, method in (("Full state", "gbdt"), ("Reduced state", "gbdt:reduced")):
            frame = data.frame(method, "d_c4", "one_shot", main)
            if len(frame) == 0:
                for col in ("Out-of-fold R^2", "MAE reduction", "Mean absolute residual", "Noise floor"):
                    table.add(Cell(block, row, col, status="no_method_output"))
                continue
            scored = M.scored(frame)
            stats = MK.residual_test(scored, units, int(config["seed"]))
            table.add(Cell(block, row, "Out-of-fold R^2", value=stats["r2"], n_units=stats["n"], status="ok" if math.isfinite(stats["r2"]) else "no_data"))
            table.add(Cell(block, row, "MAE reduction", value=stats["mae_reduction"], n_units=stats["n"], status="ok" if math.isfinite(stats["mae_reduction"]) else "no_data"))
            table.add(Cell(block, row, "Mean absolute residual", value=stats["mean_abs_residual"], n_units=stats["n"]))
            table.add(Cell(block, row, "Noise floor", value=nf, status="ok" if math.isfinite(nf) else "no_data"))
            # per stage
            sblock = f"{split}: by stage"
            table.block_titles[sblock] = f"Split `{split}`, per stage stratum"
            for stage in [s for s in STAGE_ORDER if s in set(units_idx.loc[main, "stage"])]:
                ids = set(u for u in main if units_idx.loc[u, "stage"] == stage)
                sub = scored[scored["unit_id"].isin(ids)]
                st = MK.residual_test(sub, units, int(config["seed"])) if len(sub) >= 10 else {"r2": float("nan"), "mae_reduction": float("nan"), "n": len(sub)}
                label = f"{row}, {stage}"
                table.add(Cell(sblock, label, "Out-of-fold R^2", value=st["r2"], n_units=st["n"], status="ok" if math.isfinite(st["r2"]) else "no_data"))
                table.add(Cell(sblock, label, "MAE reduction", value=st["mae_reduction"], n_units=st["n"], status="ok" if math.isfinite(st["mae_reduction"]) else "no_data"))
    table.notes.append("Auxiliary LightGBM of spec section 8.8 from `h.stage_frac`, `h.tokens_seen`, `h.current_lr` to the residual `pred - d`, 5-fold grouped by parent. R^2 near zero means history explains none of the residual.")
    return table


def build_t4c(config: dict) -> Table:
    table = Table(name="T4c_matched_states", title="T4c. Matched states: step effects of transitions with the same action and the closest source states")
    data = load_split(config, "heldout_seed", with_transitions=True)
    manifest, _ = read_manifest(config)
    entry = manifest["heldout_seed"]["all"]
    unit_ids = set(entry["train_units"]) | set(entry["score_units"])
    trans = data.transitions
    units = data.units.set_index("unit_id")
    # transitions on the paths of the labelled training-side and score-side units
    paths = set()
    for uid in unit_ids:
        import json as _json

        paths.update(_json.loads(units.loc[uid, "path_json"]))
    t = trans[trans["dst_node"].isin(paths) & trans["dst_labelled"] & ~trans["src_sealed"] & trans["d_step_c4"].notna()].copy()
    t = t[t["avail_src_state"] | (t["src_node"] == "root")]
    parents = sorted(units.loc[list(entry["score_units"]), "parent"].unique())
    nf = data.noise_floor(parents)["value"]
    cards = read_parquet(results_root(config) / "data" / "model_cards.parquet").set_index("parent")
    t["log10_params"] = np.log10(cards.loc[t["parent"], "params_exact"].to_numpy(dtype=float))
    from ..history import program_history, sparsity_num
    import json as _json

    cur_s, cur_b = [], []
    for pj in t["prefix_json"]:
        before = program_history(_json.loads(pj)[:-1], float("nan"))
        cur_s.append(sparsity_num(before["h.cur_sparsity"]) if before["h.cur_sparsity"] != "0" else 0.0)
        cur_b.append(float(before["h.cur_bits"]))
    t["cur_sparsity_num"], t["cur_bits"] = cur_s, cur_b
    reduced_cols = ["log10_params", "cur_sparsity_num", "cur_bits", "src.nll_c4"]
    for state_name, cols, min_fields in (("full", MK.FULL_STATE_DISTANCE_COLS, MK.MIN_FIELDS), ("reduced", reduced_cols, len(reduced_cols))):
        per_action = MK.matched_states(t, cols, nf, int(config["seed"]), min_fields=min_fields)
        by_type = MK.matched_states_by_type(per_action)
        block = f"{state_name} state"
        table.block_titles[block] = f"{state_name.capitalize()}-state distance, by action type (matched pairs are the lowest 5 percent of distances per action)"
        for _, r in by_type.iterrows():
            row = r["op"]
            table.add(Cell(block, row, "Transitions", value=float(r["n_transitions"]), kind="count"))
            table.add(Cell(block, row, "Pairs", value=float(r["n_pairs"]), kind="count"))
            table.add(Cell(block, row, "Matched pairs", value=float(r["n_matched"]), kind="count"))
            table.add(Cell(block, row, "Matched gap", value=r["matched_gap"], n_units=int(r["n_matched"])))
            table.add(Cell(block, row, "Random gap", value=r["random_gap"]))
            table.add(Cell(block, row, "sqrt(2) x noise floor", value=r["noise_sqrt2"]))
            table.add(Cell(block, row, "Matched over random", value=r["matched_over_random"]))
        ablock = f"{state_name} state: by action"
        table.block_titles[ablock] = f"{state_name.capitalize()}-state distance, by canonical action"
        for _, r in per_action.sort_values("n_transitions", ascending=False).iterrows():
            row = r["action_json"]
            table.add(Cell(ablock, row, "Transitions", value=float(r["n_transitions"]), kind="count"))
            table.add(Cell(ablock, row, "Matched pairs", value=float(r["n_matched"]), kind="count"))
            table.add(Cell(ablock, row, "Matched gap", value=r["matched_gap"]))
            table.add(Cell(ablock, row, "Random gap", value=r["random_gap"]))
            table.add(Cell(ablock, row, "Pairs dropped (under 60 fields)", value=float(r["n_pairs_dropped"]), kind="count"))
    table.notes.append("Spec section 8.8: fields standardized over all transitions, NaN fields excluded per pair, distance divided by the number of fields used, pairs with fewer than 60 usable fields dropped. Random gap: mean over 10,000 random pairs with the same action, seed 0. Transitions on the paths of the labelled training-side and score-side units of `heldout_seed`.")
    return table


def build_t4d(config: dict, t4d: dict[str, Any] | None = None) -> Table:
    t4d = t4d or history_from_state_results(config)
    table = Table(name="T4d_history_from_state", title="T4d. History from state: out-of-fold R^2 and MAE of predicting the history fields from the state, Pythia parents")
    for key, res in t4d.items():
        source, state_name = key.split(":")
        block = source
        table.block_titles[block] = {"roots": "Roots only (the state the one-shot models read)", "roots_and_nodes": "Roots and nodes"}[source]
        for target, stats in res["stats"].items():
            row = f"{state_name} state: {target}"
            table.add(Cell(block, row, "Rows", value=float(stats["n"]), kind="count"))
            table.add(Cell(block, row, "Out-of-fold R^2", value=stats["r2"], status="ok" if math.isfinite(stats["r2"]) else "no_data"))
            table.add(Cell(block, row, "Out-of-fold MAE", value=stats["mae_model"], status="ok" if math.isfinite(stats["mae_model"]) else "no_data"))
            table.add(Cell(block, row, "MAE of predicting the mean", value=stats["mae_mean"], status="ok" if math.isfinite(stats["mae_mean"]) else "no_data"))
        sblock = f"{source}: stage_frac MAE by stage"
        table.block_titles[sblock] = f"{table.block_titles[block]}: out-of-fold MAE of `stage_frac` per stage (recoverable below {RECOVERABLE_MAE})"
        for stage in [s for s in STAGE_ORDER if s in res["stage_frac_mae_by_stage"]]:
            mae = res["stage_frac_mae_by_stage"][stage]
            table.add(Cell(sblock, f"{state_name} state", stage, value=mae, text=f"{mae:.4f} ({'recoverable' if mae < RECOVERABLE_MAE else 'not recoverable'})"))
    table.notes.append("Full state: the 80 state fields, the four NLL values and log10 parameters. Reduced state: log10 parameters and the C4 NLL. Auxiliary LightGBM of spec section 8.8, 5-fold grouped by parent, seed 0. Targets: `stage_frac`, log10 tokens seen, log10 current learning rate.")
    return table


def write_t4(config: dict) -> dict[str, str]:
    t4d = history_from_state_results(config)
    paths: dict[str, str] = {}
    for table in (build_t4a(config, t4d), build_t4b(config), build_t4c(config), build_t4d(config, t4d)):
        p = write_table(config, table)
        paths[table.name] = p["md"]
    return paths
