"""T6 rollout versus one-shot and T7 full-state prediction (spec sections 9.6 and 9.7)."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from .. import noise as N
from ..analyses import full_state as FS
from ..analyses import rollout as R
from ..config import results_root
from .common import load_split
from .render import Cell, Table, write_table

# The methods with rollout and last-step modes, in table order. Spec section 9.6 names
# `gbdt` and `parent_copy`; the stepwise world models are added when their files exist,
# so that every method that rolls out step by step is compared under the same rule.
# The ForkCast one-shot variants have a one-shot column only; it sits next to the
# rollout column of their stepwise counterpart. So does the one-shot `tabpfn`, next to
# `tabpfn:stepwise`.
ROLLOUT_METHODS = ("gbdt", "parent_copy", "latent_wm", "tabpfn", "tabpfn:stepwise", "forkcast:effects", "forkcast:effects:oneshot", "forkcast", "forkcast:oneshot")
# Methods whose rollout trace holds intermediate full states (section 9.6, last block).
TRACE_METHODS = ("gbdt", "tabpfn:stepwise", "forkcast")
ONESHOT_METHODS = ("forkcast:effects:oneshot", "forkcast:oneshot")
# Full-state methods of T7 beyond the two of spec section 9.7, with their column labels.
EXTRA_FULL_STATE = (("latent_wm", "Latent world model"), ("tabpfn:fullstate", "TabPFN one-shot"), ("tabpfn:stepwise", "TabPFN stepwise"),
                    ("forkcast", "ForkCast"), ("forkcast:oneshot", "ForkCast one-shot"))


def _sigma(config: dict) -> dict[str, float]:
    fields = N.read_field_noise(config)
    return {f: (float(s) if a else float("nan")) for f, s, a in zip(fields["field"], fields["sigma"], fields["available"])}


def build_t6(config: dict) -> Table:
    table = Table(name="T6_rollout", title="T6. Rollout versus one-shot, `d_c4`, main units, per-parent MAE")
    sigma = _sigma(config)
    oneshot_shown = False
    tabpfn_shown = False
    for split in ("heldout_seed", "loso"):
        try:
            data = load_split(config, split, with_transitions=True)
        except KeyError:
            continue
        for method in ROLLOUT_METHODS:
            if method not in data.predictions:
                continue
            oneshot_shown |= method in ONESHOT_METHODS
            tabpfn_shown |= method == "tabpfn"
            block = f"{split}: {method}"
            table.block_titles[block] = f"Split `{split}`, method `{method}`"
            by_len = R.mae_by_length(data, method)
            for n, row in by_len.items():
                label = f"Length {n}"
                table.add(Cell(block, label, "Units", value=float(row["units"]), kind="count"))
                for mode, col in R.MODES:
                    agg = row["modes"][mode]
                    table.add(Cell(block, label, col, value=agg.get("value", float("nan")), ci_low=agg.get("ci_low", float("nan")),
                                   ci_high=agg.get("ci_high", float("nan")), n_units=agg.get("n_units"), n_parents=agg.get("n_parents"),
                                   coverage=f"{agg.get('n_units', 0)} of {row['units']}" if mode == "last_step_measured" and agg.get("n_units") is not None else "",
                                   config_hash=data.config_hash(method), status=agg.get("status", "no_data")))
                nf = data.noise_floor(row["parents"])
                table.add(Cell(block, label, "Noise floor", value=nf["value"], ci_low=nf["low"], ci_high=nf["high"], n_parents=nf["n_parents"],
                               status="ok" if not math.isnan(nf["value"]) else "no_data"))
            if method in TRACE_METHODS:
                traces = [R.read_trace(config, split, method, fold) for fold in data.folds]
                traces = [t for t in traces if t is not None]
                sblock = f"{split}: cumulative state error" + ("" if method == "gbdt" else f", {method}")
                table.block_titles[sblock] = f"Split `{split}`: standardized full-state error of the `{method}` rollout after each step, non-quantized intermediate nodes (median over the fields of the group)"
                if traces:
                    err = R.cumulative_state_error(pd.concat(traces, ignore_index=True), data.transitions, sigma, data.main_units())
                    for _, r in err.iterrows():
                        table.add(Cell(sblock, f"Step {int(r['step'])}", r["group"], value=r["error"], n_units=int(r["n_nodes"]),
                                       status="ok" if math.isfinite(r["error"]) else "no_data"))
                else:
                    table.add(Cell(sblock, "Step 1", "quality", status="no_method_output"))
    table.notes.append("For length 1 the rollout and last-step cells of `gbdt` apply the same one-step model to the same measured root and are identical; the one-shot cell comes from the one-shot model fitted on units of every length (spec section 9.6). For `parent_copy` the three cells are identical.")
    table.notes.append("The last-step column uses only units with `avail_last_step_measured` true and states the count.")
    table.notes.append("`latent_wm`, `tabpfn:stepwise`, `forkcast:effects` and `forkcast` are stepwise world models: their one-shot cell is their rollout from the measured root, so the one-shot and rollout cells are identical, and for length 1 all three cells are.")
    if tabpfn_shown:
        table.notes.append("`tabpfn` is the one-shot TabPFN of spec section 6.6, fitted on units of every length. Only its one-shot cell is filled. Its one-shot cell against the rollout cell of `tabpfn:stepwise`, which applies TabPFN one-step models with the same features and package, is the test of stepwise prediction for TabPFN.")
    if oneshot_shown:
        table.notes.append("`forkcast:effects:oneshot` and `forkcast:oneshot` are separate one-shot models that read the whole program in one prompt, not a rollout. Only their one-shot cell is filled. Their one-shot cell against the rollout cell of `forkcast:effects` and `forkcast` is the test of stepwise prediction, with the same base model, adapter settings, state text and sampling.")
    return table


def build_t7(config: dict) -> tuple[Table, pd.DataFrame]:
    table = Table(name="T7_full_state", title="T7. Full-state prediction on `heldout_seed`, `gbdt` one-shot from the root, errors standardized by replicate noise")
    sigma = _sigma(config)
    data = load_split(config, "heldout_seed")
    main = data.main_units()
    units = data.units.set_index("unit_id")
    non_quant = [u for u in main if units.loc[u, "last_op"] != "quant"]
    per_field_frames = []
    block = "groups"
    table.block_titles[block] = "Field groups (state fields on non-quantized endpoints, NLL on all main units, accuracy on endpoints with downstream labels)"
    results: dict[str, dict[str, dict[str, Any]]] = {}
    extra = [(m, label) for m, label in EXTRA_FULL_STATE if m in data.predictions]
    for method in ("parent_copy", "gbdt") + tuple(m for m, _ in extra):
        if method not in data.predictions:
            results[method] = {}
            continue
        state_fields = FS.field_errors(data, method, "one_shot", non_quant, sigma)
        other = FS.field_errors(data, method, "one_shot", main, sigma)
        fields = pd.concat([state_fields[state_fields["group"].isin(["quality", "weights", "activations", "gradients", "sparsity"])],
                            other[~other["group"].isin(["quality", "weights", "activations", "gradients", "sparsity"])]], ignore_index=True)
        fields["method"] = method
        per_field_frames.append(fields)
        results[method] = FS.group_errors(fields)
    for group in FS.GROUP_ORDER:
        n_fields = {"quality": 8, "weights": 40, "activations": 16, "gradients": 8, "sparsity": 8, "nll": 4, "downstream": 6, "runtime": 3}[group]
        table.add(Cell(block, group, "Fields", value=float(n_fields), kind="count"))
        pc = results.get("parent_copy", {}).get(group)
        gb = results.get("gbdt", {}).get(group)
        for label, res, method in (("Parent copy error", pc, "parent_copy"), ("Gradient-boosted trees error", gb, "gbdt")):
            if res is None:
                table.add(Cell(block, group, label, status="no_method_output" if group != "runtime" else "no_data"))
            else:
                table.add(Cell(block, group, label, value=res["error"], n_units=res["n_ok"], config_hash=data.config_hash(method) if method in data.predictions else "", status=res["status"]))
        if pc and gb and pc["status"] == "ok" and gb["status"] == "ok" and pc["error"] > 0:
            table.add(Cell(block, group, "Skill versus copy", value=1.0 - gb["error"] / pc["error"]))
        else:
            table.add(Cell(block, group, "Skill versus copy", status="no_data" if group == "runtime" else "no_method_output"))
        for method, name in extra:
            res = results.get(method, {}).get(group)
            if res is None:
                table.add(Cell(block, group, f"{name} error", status="no_method_output" if group != "runtime" else "no_data"))
                table.add(Cell(block, group, f"{name} skill versus copy", status="no_method_output" if group != "runtime" else "no_data"))
                continue
            table.add(Cell(block, group, f"{name} error", value=res["error"], n_units=res["n_ok"], config_hash=data.config_hash(method), status=res["status"]))
            if pc and pc["status"] == "ok" and res["status"] == "ok" and pc["error"] > 0:
                table.add(Cell(block, group, f"{name} skill versus copy", value=1.0 - res["error"] / pc["error"]))
            else:
                table.add(Cell(block, group, f"{name} skill versus copy", status="no_method_output"))
        skipped = (gb or pc or {}).get("n_skipped", n_fields if group == "runtime" else 0)
        table.add(Cell(block, group, "Fields skipped", value=float(skipped), kind="count", text=f"{skipped}, no data" if group == "runtime" else str(skipped)))
    table.notes.append("Error of a field: mean over units of |prediction - measurement| / sigma_f (spec section 8.7), per parent then averaged; group error: median over the fields of the group. The runtime fields are absent from the dataset.")
    table.notes.append("The sparsity group is deterministic given the program for pruned nodes, so a method that fills it by rule scores near zero error.")
    per_field = pd.concat(per_field_frames, ignore_index=True) if per_field_frames else pd.DataFrame()
    return table, per_field


def write_t6(config: dict) -> dict[str, str]:
    return write_table(config, build_t6(config))


def write_t7(config: dict) -> dict[str, str]:
    table, per_field = build_t7(config)
    paths = write_table(config, table)
    out = results_root(config) / "tables" / "T7_full_state.per_field.csv"
    per_field.to_csv(out, index=False, lineterminator="\n")
    paths["per_field"] = str(out)
    return paths
