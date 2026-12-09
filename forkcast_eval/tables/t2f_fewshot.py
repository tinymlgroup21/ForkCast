"""T2f: few-shot adaptation on the derived splits (an addition to the spec,
not a table of the spec).

A derived split `<base>_k<k>` moves k measured units of every score parent of a
base split to the training side and scores the units that remain
(scripts/fewshot/make_splits.py). Every derived split of a base split scores the
same evaluation units, so the cells of one block row rest on the same units.

Per base split: one block with the per-parent `d_c4` MAE of every method by k,
one with the paired difference of each k against k = 0 for `tabpfn` and `gbdt`,
and one with the paired difference `tabpfn` minus `gbdt` at every k.

The table reads the results root of the few-shot config and writes to
`tables.t2f_out_dir` of that config (results/v3/tables for configs/v3_fewshot.yaml),
as T2t does for the single-action views.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .. import metrics as M
from ..bootstrap import paired_difference
from ..config import results_root
from ..splits import read_manifest
from .common import SPLIT_LABELS, SplitData, is_full_coverage, load_split, write_per_parent
from .render import Cell, Table, write_table
from .t2_accuracy import companion_cell, mae_cell, method_sort_key

log = logging.getLogger(__name__)

NAME = "T2f_fewshot"
BASE_ORDER = ("new_family", "heldout_stage", "heldout_size")
# Decision K8: the rows every block shows, with `no_method_output` while a file is missing.
METHODS = ("parent_copy", "program_mean", "action_mean", "lookup", "gbdt", "scaling_law", "tabpfn", "latent_wm")
# Decision K10: the methods of the difference blocks.
DIFF_METHODS = ("tabpfn", "gbdt")
TARGET = "d_c4"
MODE = "one_shot"
_DERIVED = re.compile(r"^(?P<base>.+)_k(?P<k>\d+)$")


def derived_splits(manifest: dict) -> dict[str, list[tuple[int, str]]]:
    """Base split -> sorted (k, derived split name) for every `<base>_k<k>` in the manifest."""
    out: dict[str, list[tuple[int, str]]] = {}
    for name in manifest:
        m = _DERIVED.match(name)
        if m:
            out.setdefault(m["base"], []).append((int(m["k"]), name))
    order = {b: i for i, b in enumerate(BASE_ORDER)}
    return {b: sorted(out[b]) for b in sorted(out, key=lambda b: (order.get(b, len(order)), b))}


def column(k: int) -> str:
    return f"k = {k}"


def _series(data: SplitData, method: str, units: list[str]) -> tuple[pd.Series, set[str]]:
    """Per-parent MAE of a method on the given units, and the units it scored."""
    if not data.has(method, TARGET, MODE):
        return pd.Series(dtype=float), set()
    frame = M.scored(data.frame(method, TARGET, MODE, units))
    return M.mae_per_parent(frame), set(frame["unit_id"])


def _diff_cell(block: str, row: str, col: str, a: tuple[pd.Series, set[str]], b: tuple[pd.Series, set[str]],
               rows: list[dict[str, Any]]) -> Cell:
    (sa, ua), (sb, ub) = a, b
    if sa.empty or sb.empty:
        return Cell(block, row, col, status="no_method_output")
    agg = paired_difference(sa, sb)
    common = sorted(set(sa.dropna().index) & set(sb.dropna().index))
    for parent in common:
        rows.append({"block": block, "row": row, "column": col, "parent": parent, "value": float(sa[parent] - sb[parent])})
    return Cell(block, row, col, value=agg["value"], ci_low=agg["ci_low"], ci_high=agg["ci_high"], n_units=len(ua & ub),
                n_parents=agg["n_parents"], status=agg["status"])


def build_t2f(config: dict) -> tuple[Table, list[dict[str, Any]]] | None:
    manifest, _digest = read_manifest(config)
    bases = derived_splits(manifest)
    if not bases:
        return None
    table = Table(name=NAME, title="T2f. Few-shot adaptation: per-parent effect MAE after k measured programs of every new checkpoint")
    rows: list[dict[str, Any]] = []
    for base, derived in bases.items():
        label = SPLIT_LABELS.get(base, base)
        datasets = {k: load_split(config, name) for k, name in derived}
        ks = [k for k, _ in derived]
        evaluation = datasets[ks[0]].main_units()
        for k in ks[1:]:
            if datasets[k].main_units() != evaluation:
                raise ValueError(f"T2f: {base}_k{k} does not score the same main units as {base}_k{ks[0]}")
        parents = sorted(datasets[ks[0]].units.loc[datasets[ks[0]].units["unit_id"].isin(set(evaluation)), "parent"].unique())
        table.header.append(f"`{base}`: {len(evaluation):,} main evaluation units on {len(parents)} parents, derived splits {', '.join(f'`{n}`' for _, n in derived)}.")

        block = f"mae:{base}"
        table.block_titles[block] = f"{label}: per-parent effect MAE on `d_c4`, `one_shot`, main evaluation units, nats per token, by shots per parent k"
        for k in ks:
            data = datasets[k]
            nf = data.noise_floor(parents, "c4")
            table.add(Cell(block, "noise floor", column(k), value=nf["value"], ci_low=nf["low"], ci_high=nf["high"], n_units=len(evaluation),
                           n_parents=nf["n_parents"], status="ok" if not math.isnan(nf["value"]) else "no_data"))
        for k in ks:
            table.add(Cell(block, "main evaluation units", column(k), value=float(len(evaluation)), kind="count"))
        for k in ks:
            table.add(Cell(block, "shots per parent", column(k), value=float(k), kind="count"))
        present = {m for d in datasets.values() for m in d.methods}
        methods = sorted(set(METHODS) | present, key=method_sort_key)
        for method in methods:
            for k in ks:
                data = datasets[k]
                if method not in data.predictions:
                    table.add(Cell(block, method, column(k), status="no_method_output"))
                    if not is_full_coverage(method):
                        table.add(Cell(block, f"parent_copy on {method} units", column(k), status="no_method_output"))
                    continue
                cell, _s, scored_frame = mae_cell(data, method, TARGET, MODE, evaluation, block=block, column=column(k), row=method, per_parent_rows=rows)
                table.add(cell)
                if not is_full_coverage(method):
                    covered = sorted(scored_frame["unit_id"]) if len(scored_frame) else []
                    table.add(companion_cell(data, "parent_copy", TARGET, MODE, covered, block, column(k), f"parent_copy on {method} units", rows))

        series = {(m, k): _series(datasets[k], m, evaluation) for m in DIFF_METHODS for k in ks}
        block = f"diff_k:{base}"
        table.block_titles[block] = f"{label}: change of the per-parent MAE against k = 0 (the method at k minus the same method at k = 0), paired over parents"
        for m in DIFF_METHODS:
            for k in ks[1:]:
                table.add(_diff_cell(block, f"{m}: k minus k = 0", column(k), series[(m, k)], series[(m, ks[0])], rows))
        block = f"diff_m:{base}"
        a, b = DIFF_METHODS
        table.block_titles[block] = f"{label}: `{a}` minus `{b}` at each k, paired over parents"
        for k in ks:
            table.add(_diff_cell(block, f"{a} minus {b}", column(k), series[(a, k)], series[(b, k)], rows))

    table.notes.append("An addition to the spec, not one of its tables. Development-split numbers only: the derived splits are built from the development splits, and no sealed unit is used.")
    table.notes.append("Shots: k measured units of every score parent moved to the training side, drawn from the parent's main units with one action in a fixed seeded order (scripts/fewshot/make_splits.py, results/v3_fewshot/shots.json). The shots of a smaller k are among the shots of every larger k. Inner folds follow the base split's rule on the derived training side, so the shot parents take part in the hyperparameter selection.")
    table.notes.append("Evaluation units: the base split's score units minus the shots of the largest k. Every column of a block scores the same units, and no shot is ever scored. So the k = 0 column is not the T2 cell: it scores the T2 units minus the shot units.")
    table.notes.append("Cell: per-parent effect MAE with the 95 percent parent bootstrap interval (spec section 8.1). Partial-coverage methods show their coverage as `available of evaluation units` and are followed by `parent_copy` on the same units. The noise floor row is the mean `tau_tie` over the evaluation parents (spec section 5.6) and is the same in every column.")
    table.notes.append("Difference blocks: the bootstrap of the per-parent difference over the parents both cells score (spec section 8.1, paired comparison). A negative value means a lower error than the reference: than k = 0 in the second block, than `gbdt` in the third.")
    if any(c.row.startswith("forkcast") and c.status != "no_method_output" for c in table.cells):
        table.notes.append("A `forkcast` row rests on one fine-tuning run per derived split. Fine-tuning on the GPU is not deterministic, and the parent bootstrap does not cover the spread between runs, which the build log's few-shot section measures on `new_family_k0`.")
    return table, rows


def _out_dir(config: dict) -> Path | None:
    value = (config.get("tables") or {}).get("t2f_out_dir")
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else Path(config["repo_root"]) / path


def write_t2f(config: dict) -> dict[str, str]:
    built = build_t2f(config)
    if built is None:
        log.info("T2f skipped: the manifest of %s has no derived few-shot split", config.get("config_path", ""))
        return {}
    table, rows = built
    extra: dict[str, Any] = {"source_config": config.get("config_path", ""), "source_results_root": str(results_root(config))}
    shots = results_root(config) / "shots.json"
    if shots.is_file():
        raw = shots.read_bytes()
        extra["shots_file_sha256"] = hashlib.sha256(raw).hexdigest()
        record = json.loads(raw)
        extra["fewshot_decisions"] = record.get("decisions", {})
        extra["base_splits_manifest_hash"] = record.get("base_splits_manifest_hash", "")
    extra["prediction_config_hashes"] = sorted({c.config_hash for c in table.cells if c.config_hash})
    paths = write_table(config, table, extra, out_dir=_out_dir(config))
    paths["per_parent"] = str(write_per_parent(config, table.name, rows))
    return paths
