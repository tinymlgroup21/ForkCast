"""Build the unit table and the transition table (spec section 3) and the
build report with every count of spec Appendix A.1 and A.2.

Both tables are built once per dataset revision and written to
results/data/. Every later step reads them and never the raw folders.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import history as H
from .config import config_hash, results_root
from .loader import (
    RUNTIME_FIELDS, STATE_FIELDS, TASKS, TEXT_SET_NAMES, FolderRecord, Loader, size_label,
)
from .registry import DEV_SPLITS, Registry, Unit, load_registry
from .tableio import Schema, apply_schema, write_csv, write_parquet
from .tree import ROOT, Tree, build_trees, check_node_parent_paths
from .util import (
    action_json, append_timing, git_commit, package_versions, program_json, utc_now,
    write_environment,
)

log = logging.getLogger(__name__)

MAX_ACTIONS = 4
ACTION_STR_KEYS = ("op", "method", "kind")
ACTION_NUM_KEYS = ("sparsity", "bits", "budget", "rank", "r")

# The 12 anchor programs of spec Appendix A.4, as canonical JSON.
ANCHOR_PROGRAMS_A4: tuple[str, ...] = tuple(
    program_json(p)
    for p in [
        [{"method": "wanda", "op": "prune", "sparsity": 0.5}],
        [{"method": "sparsegpt", "op": "prune", "sparsity": "2:4"}],
        [{"bits": 4, "method": "rtn", "op": "quant"}],
        [{"act_order": True, "bits": 4, "method": "gptq", "op": "quant"}],
        [{"budget": 1, "kind": "lora", "op": "train", "rank": 16}],
        [{"budget": 1, "kind": "ft", "op": "train", "r": 0.1}],
        [{"budget": 1, "kind": "cpt", "op": "train"}],
        [{"method": "sparsegpt", "op": "prune", "sparsity": 0.5},
         {"act_order": True, "bits": 4, "method": "gptq", "op": "quant"}],
        [{"method": "wanda", "op": "prune", "sparsity": 0.5},
         {"budget": 1, "kind": "lora", "op": "train", "rank": 16}],
        [{"budget": 1, "kind": "lora", "op": "train", "rank": 16},
         {"act_order": True, "bits": 4, "method": "gptq", "op": "quant"}],
        [{"budget": 1, "kind": "cpt", "op": "train"},
         {"method": "wanda", "op": "prune", "sparsity": 0.5}],
        [{"method": "sparsegpt", "op": "prune", "sparsity": 0.5},
         {"budget": 1, "kind": "lora", "op": "train", "rank": 16},
         {"act_order": True, "bits": 4, "method": "gptq", "op": "quant"}],
    ]
)


# ---------------------------------------------------------------------------
# Schemas (spec sections 3.1 and 3.2)
# ---------------------------------------------------------------------------

HISTORY_KINDS: dict[str, str] = {
    "h.tokens_seen": "float",
    "h.tokens_seen_source": "str",
    "h.current_lr": "float",
    "h.eta0": "float",
    "h.eta0_source": "str",
    "h.steps_since_parent": "float",
    "h.tokens_since_parent": "float",
    "h.lr_integral_since_parent": "float",
    "h.has_mask": "bool",
    "h.has_quant": "bool",
    "h.cur_sparsity": "str",
    "h.cur_bits": "Int64",
}


def _history_schema() -> Schema:
    return [(c, HISTORY_KINDS[c]) for c in H.HISTORY_COLUMNS]


def unit_schema() -> Schema:
    s: Schema = [
        ("unit_id", "str"), ("parent", "str"), ("family", "str"), ("model_family", "str"),
        ("params_nominal", "float"), ("params_exact", "Int64"), ("size_label", "str"),
        ("seed", "Int64"), ("stage", "str"), ("stage_frac", "float"), ("stage_step", "Int64"),
        ("split", "str"), ("is_sealed", "bool"),
        ("program_json", "str"), ("n_actions", "Int64"), ("path_json", "str"),
    ]
    for k in range(1, MAX_ACTIONS + 1):
        s += [(f"a{k}_{key}", "str") for key in ACTION_STR_KEYS]
    for k in range(1, MAX_ACTIONS + 1):
        s += [(f"a{k}_{key}", "float") for key in ACTION_NUM_KEYS]
    for k in range(1, MAX_ACTIONS + 1):
        s.append((f"a{k}_is_nm", "bool"))
    s += [
        ("last_op", "str"), ("last_method", "str"), ("final_sparsity", "str"),
        ("final_bits", "Int64"), ("target_key", "str"), ("is_anchor", "bool"),
        ("program_seen_any", "bool"),
    ]
    for t in TEXT_SET_NAMES:
        s += [(f"y0_{t}", "float"), (f"y_{t}", "float"), (f"d_{t}", "float"),
              (f"d_{t}_se", "float"), (f"avail_d_{t}", "bool")]
    for task in TASKS:
        s += [(f"acc0_{task}", "float"), (f"acc_{task}", "float"), (f"dacc_{task}", "float"),
              (f"avail_acc_{task}", "bool")]
    s += [(f"s0.{f}", "float") for f in STATE_FIELDS]
    s += [(f"sn.{f}", "float") for f in STATE_FIELDS]
    s.append(("avail_sn", "bool"))
    s += [(f"rt0.{f}", "float") for f in RUNTIME_FIELDS]
    s += [(f"rtn.{f}", "float") for f in RUNTIME_FIELDS]
    s += [("avail_rt0", "bool"), ("avail_rtn", "bool")]
    s += _history_schema()
    s += [
        ("labelled", "bool"), ("tag_cpt", "bool"), ("tag_magnitude", "bool"),
        ("n_sealed_on_path", "Int64"), ("avail_last_step_measured", "bool"),
        ("has_replicate", "bool"),
    ]
    s += [(f"d_{t}_rep", "float") for t in TEXT_SET_NAMES]
    s += [("gpu_seconds_path", "float"), ("avail_gpu_seconds_path", "bool")]
    return s


def transition_schema() -> Schema:
    s: Schema = [
        ("edge_id", "str"), ("parent", "str"), ("family", "str"), ("size_label", "str"),
        ("seed", "Int64"), ("stage", "str"), ("stage_frac", "float"),
        ("src_node", "str"), ("dst_node", "str"), ("k", "Int64"), ("action_json", "str"),
        ("op", "str"), ("method", "str"), ("kind", "str"),
        ("sparsity", "float"), ("bits", "float"), ("budget", "float"), ("rank", "float"),
        ("r", "float"), ("is_nm", "bool"), ("prefix_json", "str"),
        ("src_sealed", "bool"), ("dst_sealed", "bool"), ("src_labelled", "bool"),
        ("dst_labelled", "bool"), ("dst_is_endpoint", "bool"), ("dst_unit_split", "str"),
        ("splits_through_dst", "str"),
    ]
    s += [(f"y0_{t}", "float") for t in TEXT_SET_NAMES]
    s += [(f"src.{f}", "float") for f in STATE_FIELDS]
    s += [(f"src.nll_{t}", "float") for t in TEXT_SET_NAMES]
    s += [(f"src.acc_{task}", "float") for task in TASKS]
    s += [(f"dst.{f}", "float") for f in STATE_FIELDS]
    s += [(f"dst.nll_{t}", "float") for t in TEXT_SET_NAMES]
    s += [(f"dst.acc_{task}", "float") for task in TASKS]
    s += [(f"d_step_{t}", "float") for t in TEXT_SET_NAMES]
    s += [(f"d_cum_{t}", "float") for t in TEXT_SET_NAMES]
    s += [
        ("steps", "float"), ("tokens", "float"), ("lr_integral", "float"), ("lr", "float"),
        ("eta0", "float"), ("slot", "float"), ("final_loss", "float"),
        ("eta0_source", "str"), ("keep_mask", "bool"), ("check_json", "str"),
        ("gpu_seconds_action", "float"),
    ]
    s += _history_schema()
    s += [
        ("avail_src_state", "bool"), ("avail_dst_state", "bool"), ("avail_dst_nll", "bool"),
        ("avail_dst_acc", "bool"), ("tag_cpt_edge", "bool"), ("tag_cpt_upstream", "bool"),
    ]
    return s


UNIT_SCHEMA: Schema = unit_schema()
TRANSITION_SCHEMA: Schema = transition_schema()
UNIT_COLUMNS: list[str] = [c for c, _ in UNIT_SCHEMA]
TRANSITION_COLUMNS: list[str] = [c for c, _ in TRANSITION_SCHEMA]


# ---------------------------------------------------------------------------
# Helpers on actions and programs
# ---------------------------------------------------------------------------

def action_method(action: dict) -> str:
    """`method` for prune and quant, `kind` for train."""
    if action.get("op") == "train":
        return str(action.get("kind", ""))
    return str(action.get("method", ""))


def final_sparsity_label(program: list[dict]) -> str:
    label = "0"
    for action in program:
        if action.get("op") == "prune":
            label = H.sparsity_label(action.get("sparsity"))
    return label


def final_bits(program: list[dict]) -> int:
    bits = 16
    for action in program:
        if action.get("op") == "quant":
            bits = int(action["bits"])
    return bits


def target_key(program: list[dict]) -> str:
    return f"{final_sparsity_label(program)}|{final_bits(program)}"


def has_cpt(program: list[dict]) -> bool:
    return any(a.get("kind") == "cpt" for a in program)


def has_magnitude(program: list[dict]) -> bool:
    return any(a.get("method") == "magnitude" for a in program)


def _num(value: Any) -> float:
    if value is None:
        return float("nan")
    return float(value)


def action_columns(prefix: str, action: dict | None) -> dict[str, Any]:
    """The `op`, `method`, `kind`, numeric settings and `is_nm` of one action."""
    out: dict[str, Any] = {}
    if action is None:
        for key in ACTION_STR_KEYS:
            out[f"{prefix}{key}"] = ""
        for key in ACTION_NUM_KEYS:
            out[f"{prefix}{key}"] = float("nan")
        out[f"{prefix}is_nm"] = False
        return out
    out[f"{prefix}op"] = str(action.get("op", ""))
    out[f"{prefix}method"] = action_method(action)
    out[f"{prefix}kind"] = str(action.get("kind", "")) if action.get("op") == "train" else ""
    out[f"{prefix}sparsity"] = H.sparsity_num(action.get("sparsity")) if "sparsity" in action else float("nan")
    out[f"{prefix}bits"] = _num(action.get("bits"))
    out[f"{prefix}budget"] = _num(action.get("budget"))
    out[f"{prefix}rank"] = _num(action.get("rank"))
    out[f"{prefix}r"] = _num(action.get("r"))
    out[f"{prefix}is_nm"] = H.is_nm(action.get("sparsity"))
    return out


def paired_se(rows_end: np.ndarray, rows_root: np.ndarray) -> float:
    """Standard deviation (ddof 1) of the row differences over sqrt(n)."""
    if rows_end.shape != rows_root.shape or rows_end.size < 2:
        return float("nan")
    diff = rows_end - rows_root
    return float(np.std(diff, ddof=1) / math.sqrt(diff.size))


# ---------------------------------------------------------------------------
# Per-node information
# ---------------------------------------------------------------------------

@dataclass
class NodeInfo:
    node_id: str
    sealed: bool
    has_folder: bool
    labelled: bool
    record: FolderRecord | None

    @property
    def has_state(self) -> bool:
        return self.record is not None and self.record.has_state


class BuildChecks:
    """Counters and lists of the consistency checks run during the build."""

    def __init__(self) -> None:
        self.node_parent_violations: list[dict] = []
        self.eta0_mismatches: list[dict] = []
        self.lr_integral_mismatches: list[dict] = []
        self.nll_rows_mean_mismatches: list[dict] = []
        self.nll_rows_max_abs_diff: float = 0.0
        self.nll_rows_shape_mismatches: list[dict] = []
        self.state_field_order_violations: list[dict] = []
        self.visible_nodes_without_folder: list[dict] = []
        self.unknown_parent_folders: list[str] = []
        self.model_dict_mismatches: list[dict] = []

    def as_dict(self) -> dict[str, Any]:
        return {
            "node_parent_violations": len(self.node_parent_violations),
            "node_parent_violation_examples": self.node_parent_violations[:10],
            "eta0_mismatches": len(self.eta0_mismatches),
            "eta0_mismatch_examples": self.eta0_mismatches[:10],
            "lr_integral_mismatches": len(self.lr_integral_mismatches),
            "lr_integral_mismatch_examples": self.lr_integral_mismatches[:10],
            "nll_rows_mean_mismatches": len(self.nll_rows_mean_mismatches),
            "nll_rows_max_abs_diff": self.nll_rows_max_abs_diff,
            "nll_rows_shape_mismatches": len(self.nll_rows_shape_mismatches),
            "state_field_order_violations": len(self.state_field_order_violations),
            "visible_nodes_without_folder": len(self.visible_nodes_without_folder),
            "visible_nodes_without_folder_magnitude_only": sum(
                1 for v in self.visible_nodes_without_folder if v["magnitude_only"]
            ),
            "visible_nodes_without_folder_other": [
                v for v in self.visible_nodes_without_folder if not v["magnitude_only"]
            ],
            "unknown_parent_folders": self.unknown_parent_folders,
            "model_dict_mismatches": len(self.model_dict_mismatches),
        }


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------

MODEL_CARD_SCHEMA: Schema = [
    ("parent", "str"), ("model_family", "str"), ("params_exact", "Int64"), ("layers", "Int64"), ("width", "Int64"),
    ("heads", "Int64"), ("kv_heads", "Int64"), ("mlp_type", "str"), ("vocab", "Int64"), ("linear_attn_layers", "Int64"),
]


def model_cards(loader: Loader, parents: list[str]) -> pd.DataFrame:
    """One row per parent with the `model` dict of its root labels.json. These
    architecture fields feed the feature vector of section 3.3 and the few-shot
    prompt. They carry no label."""
    rows = []
    for parent in parents:
        model = loader.root(parent).model
        rows.append({"parent": parent, "model_family": model.get("family", ""), "params_exact": model.get("params"),
                     "layers": model.get("layers"), "width": model.get("width"), "heads": model.get("heads"),
                     "kv_heads": model.get("kv_heads"), "mlp_type": model.get("mlp_type", ""), "vocab": model.get("vocab"),
                     "linear_attn_layers": model.get("linear_attn_layers")})
    return apply_schema(rows, MODEL_CARD_SCHEMA).sort_values("parent", kind="mergesort").reset_index(drop=True)


@dataclass
class BuildResult:
    unit_table: pd.DataFrame
    transition_table: pd.DataFrame
    report: dict[str, Any]
    model_cards: pd.DataFrame | None = None


class TableBuilder:
    def __init__(self, config: dict, registry: Registry, loader: Loader):
        self.config = config
        self.registry = registry
        self.loader = loader
        self.checks = BuildChecks()
        self.parents: list[str] = list(loader.parents_with_folder)
        self.trees: dict[str, Tree] = build_trees(registry, self.parents)
        self.node_info: dict[str, NodeInfo] = {}
        self.parent_hist: dict[str, dict] = {}
        self._root_rows_checked: set[str] = set()

    # -- node information ---------------------------------------------------

    def _collect_nodes(self) -> None:
        reg = self.registry
        for parent in self.parents:
            tree = self.trees[parent]
            for node_id in tree.nodes:
                sealed = reg.is_sealed_node(node_id)
                has_folder = self.loader.has_folder(parent, node_id)
                labelled = (not sealed) and self.loader.folder_has_labels(parent, node_id)
                record = self.loader.node(parent, node_id) if labelled else None
                if not sealed and not has_folder:
                    units_here = [reg.unit_by_id[u] for u in tree.units_through.get(node_id, [])]
                    magnitude_only = all(has_magnitude(u.program) for u in units_here)
                    self.checks.visible_nodes_without_folder.append(
                        {"parent": parent, "node": node_id, "magnitude_only": magnitude_only}
                    )
                if record is not None:
                    self._check_record(parent, node_id, record, tree)
                self.node_info[node_id] = NodeInfo(node_id, sealed, has_folder, labelled, record)
            root = self.loader.root(parent)
            if not root.state_field_order_ok():
                self.checks.state_field_order_violations.append({"parent": parent, "node": "root"})
            self._check_rows_mean(parent, "root", root)
        self.checks.unknown_parent_folders = list(self.loader.unknown_parent_folders)

    def _check_rows_mean(self, parent: str, node_id: str, record: FolderRecord) -> None:
        for t in TEXT_SET_NAMES:
            stored = record.nll_mean(t)
            if math.isnan(stored):
                continue
            rows = record.nll_rows(t)
            diff = abs(float(rows.mean()) - stored)
            self.checks.nll_rows_max_abs_diff = max(self.checks.nll_rows_max_abs_diff, diff)
            if diff > 1e-6:
                self.checks.nll_rows_mean_mismatches.append(
                    {"parent": parent, "node": node_id, "text_set": t, "diff": diff}
                )

    def _check_record(self, parent: str, node_id: str, record: FolderRecord, tree: Tree) -> None:
        if record.has_state and not record.state_field_order_ok():
            self.checks.state_field_order_violations.append({"parent": parent, "node": node_id})
        root = self.loader.root(parent)
        if record.model != root.model:
            self.checks.model_dict_mismatches.append({"parent": parent, "node": node_id})
        node = record.node
        if node is None:
            return
        action = node.get("action", {})
        if action.get("op") == "train":
            hist = self.parent_history(parent)
            eta0 = hist["h.eta0"]
            if "eta0" in action and not (
                math.isnan(eta0) or math.isclose(float(action["eta0"]), eta0, rel_tol=1e-6)
            ) or (
                "eta0_source" in action and action["eta0_source"] != hist["h.eta0_source"]
            ):
                self.checks.eta0_mismatches.append(
                    {"parent": parent, "node": node_id, "node_json": [action.get("eta0"), action.get("eta0_source")],
                     "config": [eta0, hist["h.eta0_source"]]}
                )
            if all(k in node for k in ("lr_integral", "steps")) and "lr" in action and "budget" in action:
                expected = H.lr_integral_constant(float(action["budget"])) * float(action["lr"]) * float(node["steps"])
                if not math.isclose(expected, float(node["lr_integral"]), rel_tol=5e-6):
                    self.checks.lr_integral_mismatches.append(
                        {"parent": parent, "node": node_id, "node_json": node["lr_integral"], "expected": expected}
                    )

    def parent_history(self, parent: str) -> dict:
        if parent not in self.parent_hist:
            self.parent_hist[parent] = H.parent_history(self.registry.parents[parent], self.config)
        return self.parent_hist[parent]

    # -- labelled flags, anchors, seen programs ---------------------------

    def _unit_labelled(self, unit: Unit) -> bool:
        if unit.is_sealed:
            return False
        info = self.node_info.get(unit.unit_id)
        return info is not None and info.labelled

    def _program_sets(self) -> tuple[set[str], dict[str, set[str]]]:
        """Anchor programs and, per program, the parents with a labelled train unit."""
        training_parents = {
            p for p in self.parents
            if any(u.split in DEV_SPLITS for u in self.registry.units_by_parent.get(p, []))
        }
        parents_by_program: dict[str, set[str]] = defaultdict(set)
        train_parents_by_program: dict[str, set[str]] = defaultdict(set)
        for parent in self.parents:
            for unit in self.registry.units_by_parent.get(parent, []):
                if not self._unit_labelled(unit):
                    continue
                pj = unit.program_json
                parents_by_program[pj].add(parent)
                if unit.split == "train":
                    train_parents_by_program[pj].add(parent)
        anchors = {
            pj for pj, ps in parents_by_program.items()
            if training_parents and training_parents <= ps
        }
        return anchors, train_parents_by_program

    # -- rows -------------------------------------------------------------------

    def _parent_identity(self, parent: str) -> dict[str, Any]:
        p = self.registry.parents[parent]
        root = self.loader.root(parent)
        seed = p.get("seed")
        return {
            "parent": parent,
            "family": p["family"],
            "model_family": root.model["family"],
            "params_nominal": float(p["params"]),
            "params_exact": int(root.model["params"]),
            "size_label": size_label(p["params"]),
            "seed": seed if isinstance(seed, int) and not isinstance(seed, bool) else None,
            "stage": p["stage"],
            "stage_frac": _num(p.get("stage_frac")),
            "stage_step": H.stage_step(p["stage"]),
        }

    def unit_row(self, unit: Unit, anchors: set[str], train_parents_by_program: dict[str, set[str]]) -> dict[str, Any]:
        parent = unit.parent
        ident = self._parent_identity(parent)
        root = self.loader.root(parent)
        info = self.node_info[unit.unit_id]
        labelled = self._unit_labelled(unit)
        record = info.record if labelled else None
        program = unit.program
        pj = unit.program_json
        hist = self.parent_history(parent)

        row: dict[str, Any] = {"unit_id": unit.unit_id, **ident, "split": unit.split, "is_sealed": unit.is_sealed}
        row.update({"program_json": pj, "n_actions": len(program), "path_json": json.dumps(unit.path)})
        for k in range(1, MAX_ACTIONS + 1):
            row.update(action_columns(f"a{k}_", program[k - 1] if k <= len(program) else None))
        last = program[-1]
        row.update({
            "last_op": last.get("op", ""),
            "last_method": action_method(last),
            "final_sparsity": final_sparsity_label(program),
            "final_bits": final_bits(program),
            "target_key": target_key(program),
            # Spec section 3.1: one of the 12 programs of Appendix A.4. The build
            # report checks that these are the programs present on every
            # training parent.
            "is_anchor": pj in ANCHOR_PROGRAMS_A4,
            "program_seen_any": any(p != parent for p in train_parents_by_program.get(pj, ())),
        })

        for t in TEXT_SET_NAMES:
            y0 = root.nll_mean(t)
            y = record.nll_mean(t) if record is not None else float("nan")
            se = float("nan")
            if record is not None and not math.isnan(y):
                rows_end = record.nll_rows(t)
                rows_root = root.nll_rows(t)
                if rows_end.shape != rows_root.shape:
                    self.checks.nll_rows_shape_mismatches.append(
                        {"parent": parent, "unit": unit.unit_id, "text_set": t}
                    )
                se = paired_se(rows_end, rows_root)
            row[f"y0_{t}"] = y0
            row[f"y_{t}"] = y
            row[f"d_{t}"] = y - y0
            row[f"d_{t}_se"] = se
            row[f"avail_d_{t}"] = bool(labelled and math.isfinite(y) and math.isfinite(y0))
        if record is not None:
            self._check_rows_mean(parent, unit.unit_id, record)

        for task in TASKS:
            acc0 = root.acc(task)
            acc = record.acc(task) if record is not None else float("nan")
            row[f"acc0_{task}"] = acc0
            row[f"acc_{task}"] = acc
            row[f"dacc_{task}"] = acc - acc0
            row[f"avail_acc_{task}"] = bool(labelled and record is not None and record.has_downstream)

        for f in STATE_FIELDS:
            row[f"s0.{f}"] = root.state(f)
            row[f"sn.{f}"] = record.state(f) if record is not None else float("nan")
        row["avail_sn"] = bool(labelled and record is not None and record.has_state)
        for f in RUNTIME_FIELDS:
            row[f"rt0.{f}"] = root.runtime(f)
            row[f"rtn.{f}"] = record.runtime(f) if record is not None else float("nan")
        row["avail_rt0"] = root.has_runtime
        row["avail_rtn"] = bool(labelled and record is not None and record.has_runtime)

        row.update(hist)
        row.update(H.program_history(program, hist["h.eta0"]))

        n_sealed_on_path = sum(self.node_info[n].sealed for n in unit.path[:-1])
        if len(program) == 1:
            source_has_state = True
        else:
            src_info = self.node_info[unit.path[-2]]
            source_has_state = src_info.labelled and src_info.has_state
        row.update({
            "labelled": labelled,
            "tag_cpt": has_cpt(program),
            "tag_magnitude": has_magnitude(program),
            "n_sealed_on_path": n_sealed_on_path,
            "avail_last_step_measured": bool(labelled and n_sealed_on_path == 0 and source_has_state),
        })

        from .noise import replicate_record

        rep = replicate_record(self.loader, parent, unit.unit_id) if labelled else None
        row["has_replicate"] = rep is not None
        for t in TEXT_SET_NAMES:
            row[f"d_{t}_rep"] = (rep.nll_mean(t) - root.nll_mean(t)) if rep is not None else float("nan")

        gpu_total = 0.0
        gpu_ok = True
        for node_id in unit.path:
            ninfo = self.node_info[node_id]
            if not ninfo.labelled or ninfo.record is None or ninfo.record.node is None:
                gpu_ok = False
                break
            gpu_total += sum(float(v) for v in ninfo.record.node.get("gpu_seconds", {}).values())
        row["gpu_seconds_path"] = gpu_total if gpu_ok else float("nan")
        row["avail_gpu_seconds_path"] = gpu_ok
        return row

    def transition_row(self, tree: Tree, node_id: str) -> dict[str, Any]:
        parent = tree.parent
        edge = tree.edges[node_id]
        ident = self._parent_identity(parent)
        root = self.loader.root(parent)
        hist = self.parent_history(parent)
        dst = self.node_info[node_id]
        if edge.src == ROOT:
            src_sealed, src_labelled, src_record = False, True, root
        else:
            src_info = self.node_info[edge.src]
            src_sealed, src_labelled, src_record = src_info.sealed, src_info.labelled, src_info.record
        dst_record = dst.record if dst.labelled else None
        action = edge.action

        row: dict[str, Any] = {
            "edge_id": f"{parent}/{edge.src}/{node_id}",
            "parent": parent,
            "family": ident["family"],
            "size_label": ident["size_label"],
            "seed": ident["seed"],
            "stage": ident["stage"],
            "stage_frac": ident["stage_frac"],
            "src_node": edge.src,
            "dst_node": node_id,
            "k": edge.k,
            "action_json": action_json(action),
        }
        cols = action_columns("", action)
        row.update({k: v for k, v in cols.items()})
        row["prefix_json"] = program_json(edge.prefix)
        splits_through = sorted({self.registry.unit_by_id[u].split for u in tree.units_through.get(node_id, [])})
        endpoint_unit = self.registry.unit_by_id.get(node_id)
        row.update({
            "src_sealed": src_sealed,
            "dst_sealed": dst.sealed,
            "src_labelled": bool(src_labelled),
            "dst_labelled": bool(dst.labelled),
            "dst_is_endpoint": endpoint_unit is not None,
            "dst_unit_split": endpoint_unit.split if endpoint_unit is not None else "",
            "splits_through_dst": "|".join(splits_through),
        })
        for t in TEXT_SET_NAMES:
            row[f"y0_{t}"] = root.nll_mean(t)
        for f in STATE_FIELDS:
            row[f"src.{f}"] = src_record.state(f) if src_record is not None else float("nan")
        for t in TEXT_SET_NAMES:
            row[f"src.nll_{t}"] = src_record.nll_mean(t) if src_record is not None else float("nan")
        for task in TASKS:
            row[f"src.acc_{task}"] = src_record.acc(task) if src_record is not None else float("nan")
        for f in STATE_FIELDS:
            row[f"dst.{f}"] = dst_record.state(f) if dst_record is not None else float("nan")
        for t in TEXT_SET_NAMES:
            row[f"dst.nll_{t}"] = dst_record.nll_mean(t) if dst_record is not None else float("nan")
        for task in TASKS:
            row[f"dst.acc_{task}"] = dst_record.acc(task) if dst_record is not None else float("nan")
        for t in TEXT_SET_NAMES:
            row[f"d_step_{t}"] = row[f"dst.nll_{t}"] - row[f"src.nll_{t}"]
            row[f"d_cum_{t}"] = row[f"dst.nll_{t}"] - row[f"y0_{t}"]

        node_json = dst_record.node if dst_record is not None else None
        train_fields = {"steps": float("nan"), "tokens": float("nan"), "lr_integral": float("nan"),
                        "lr": float("nan"), "eta0": float("nan"), "slot": float("nan"),
                        "final_loss": float("nan"), "eta0_source": "", "keep_mask": False}
        if node_json is not None and action.get("op") == "train":
            a = node_json.get("action", {})
            train_fields.update({
                "steps": _num(node_json.get("steps")),
                "tokens": _num(node_json.get("tokens")),
                "lr_integral": _num(node_json.get("lr_integral")),
                "lr": _num(a.get("lr")),
                "eta0": _num(a.get("eta0")),
                "slot": _num(a.get("slot")),
                "final_loss": _num(node_json.get("final_loss")),
                "eta0_source": str(a.get("eta0_source", "")),
                "keep_mask": bool(a.get("keep_mask", False)),
            })
        row.update(train_fields)
        row["check_json"] = json.dumps(node_json["check"], sort_keys=True) if node_json is not None and "check" in node_json else ""
        gpu = node_json.get("gpu_seconds", {}) if node_json is not None else {}
        row["gpu_seconds_action"] = _num(gpu.get("action", gpu.get("train")))

        row.update(hist)
        row.update(H.program_history(edge.prefix, hist["h.eta0"]))
        row.update({
            "avail_src_state": bool(src_record is not None and src_record.has_state),
            "avail_dst_state": bool(dst_record is not None and dst_record.has_state),
            "avail_dst_nll": bool(dst_record is not None and all(math.isfinite(row[f"dst.nll_{t}"]) for t in TEXT_SET_NAMES)),
            "avail_dst_acc": bool(dst_record is not None and dst_record.has_downstream),
            "tag_cpt_edge": action.get("kind") == "cpt",
            "tag_cpt_upstream": has_cpt(edge.prefix[:-1]),
        })
        return row

    # -- the whole build -------------------------------------------------------------

    def build(self) -> BuildResult:
        t0 = time.time()
        self._collect_nodes()
        anchors, train_parents_by_program = self._program_sets()

        unit_rows = []
        trans_rows = []
        for parent in self.parents:
            tree = self.trees[parent]
            self.checks.node_parent_violations.extend(check_node_parent_paths(tree, self.loader))
            for unit in self.registry.units_by_parent.get(parent, []):
                unit_rows.append(self.unit_row(unit, anchors, train_parents_by_program))
            for node_id in tree.nodes:
                trans_rows.append(self.transition_row(tree, node_id))

        unit_df = apply_schema(unit_rows, UNIT_SCHEMA)
        unit_df = unit_df.sort_values("unit_id", kind="mergesort").reset_index(drop=True)
        trans_df = apply_schema(trans_rows, TRANSITION_SCHEMA)
        trans_df = trans_df.sort_values("edge_id", kind="mergesort").reset_index(drop=True)

        report = build_report(self, unit_df, trans_df, anchors)
        report["meta"]["build_seconds"] = round(time.time() - t0, 3)
        return BuildResult(unit_df, trans_df, report, model_cards(self.loader, self.parents))


# ---------------------------------------------------------------------------
# Build report: the counts of Appendix A
# ---------------------------------------------------------------------------

def _size_hist(sizes: list[int]) -> dict[str, int]:
    hist: dict[str, int] = {str(i): 0 for i in range(1, 9)}
    hist["9+"] = 0
    for s in sizes:
        hist[str(s) if s < 9 else "9+"] += 1
    return hist


def _candidate_set_counts(df: pd.DataFrame) -> dict[str, Any]:
    sizes = df.groupby(["parent", "target_key"]).size().tolist()
    sizes_arr = np.array(sizes) if sizes else np.array([0])
    return {
        "sets": int(len(sizes)),
        "size_hist": _size_hist(sizes),
        "median": float(np.median(sizes_arr)) if sizes else 0.0,
        "sets_ge3": int(sum(1 for s in sizes if s >= 3)),
        "units_in_sets_ge3": int(sum(s for s in sizes if s >= 3)),
    }


def swapped_pairs(lab: pd.DataFrame) -> pd.DataFrame:
    """Pairs of labelled units on one parent with the same action multiset in a
    different order (spec section 8.6). One row per pair."""
    rows = []
    for parent, group in lab.groupby("parent"):
        by_multiset: dict[tuple, list] = defaultdict(list)
        for unit_id, pj in zip(group["unit_id"], group["program_json"]):
            program = json.loads(pj)
            key = tuple(sorted(action_json(a) for a in program))
            by_multiset[key].append((pj, unit_id, program))
        for key, members in by_multiset.items():
            distinct = sorted({m[0]: m for m in members}.values(), key=lambda m: m[0])
            for i in range(len(distinct)):
                for j in range(i + 1, len(distinct)):
                    a, b = distinct[i], distinct[j]
                    ops = sorted(x["op"] for x in a[2])
                    kind = "other"
                    if len(a[2]) == 3:
                        kind = "three_action"
                    elif len(a[2]) == 2 and ops == ["prune", "train"]:
                        train_kind = next(x.get("kind") for x in a[2] if x["op"] == "train")
                        kind = f"prune_{train_kind}"
                    rows.append({
                        "parent": parent, "unit_a": a[1], "unit_b": b[1],
                        "program_a": a[0], "program_b": b[0], "kind": kind, "n_actions": len(a[2]),
                    })
    return pd.DataFrame(rows, columns=["parent", "unit_a", "unit_b", "program_a", "program_b", "kind", "n_actions"])


def sibling_triples(lab: pd.DataFrame) -> pd.DataFrame:
    """Triples (A, B, A then B) of labelled units on one parent (spec section 8.6)."""
    rows = []
    for parent, group in lab.groupby("parent"):
        by_program = dict(zip(group["program_json"], group["unit_id"]))
        for pj, unit_id in by_program.items():
            program = json.loads(pj)
            if len(program) != 2:
                continue
            a, b = program
            ua = by_program.get(program_json([a]))
            ub = by_program.get(program_json([b]))
            if ua is None or ub is None:
                continue
            rows.append({
                "parent": parent, "unit_ab": unit_id, "unit_a": ua, "unit_b": ub,
                "first_op": a["op"], "second_op": b["op"],
                "first_method": action_method(a), "second_method": action_method(b),
                "with_cpt": has_cpt(program),
            })
    return pd.DataFrame(rows, columns=["parent", "unit_ab", "unit_a", "unit_b", "first_op", "second_op",
                                       "first_method", "second_method", "with_cpt"])


def dev_split_main_unit_counts(lab: pd.DataFrame) -> dict[str, int]:
    """Main units on the score side of each development split (spec section 4.3),
    by direct filter. The split module reproduces these in step 0b. Like the
    split module, the filter leaves out sealed units and the magnitude units
    (v3 labels them; section 4, first paragraph)."""
    main = lab[~lab["tag_cpt"] & ~lab["is_sealed"] & ~lab["tag_magnitude"]]
    pythia = main["family"] == "pythia"
    seed = main["seed"]
    return {
        "heldout_seed": int((pythia & (seed == 6)).sum()),
        "new_programs": int((pythia & seed.between(1, 5) & (main["split"] == "val")).sum()),
        "new_programs_other": int((~pythia & (main["split"] == "val")).sum()),
        "heldout_stage": int((pythia & seed.between(1, 6) & (main["stage"] == "step143000")).sum()),
        "heldout_size": int((pythia & seed.between(1, 6) & (main["size_label"] == "410m")).sum()),
        "new_family": int((~pythia).sum()),
    }


def build_report(builder: TableBuilder, unit_df: pd.DataFrame, trans_df: pd.DataFrame, anchors: set[str]) -> dict[str, Any]:
    reg = builder.registry
    loader = builder.loader
    parents = builder.parents
    counts: dict[str, Any] = {}

    # A.1 registry
    counts["parents_in_parents_json"] = len(reg.parents)
    by_split = Counter(u.split for u in reg.units)
    counts["units_by_split"] = {**{k: int(by_split.get(k, 0)) for k in sorted(by_split)}, "total": len(reg.units)}
    counts["nodes_total"] = len(reg.nodes)
    counts["nodes_visible"] = int(sum(1 for n in reg.nodes.values() if n["visible"]))
    counts["parents_with_folder"] = len(parents)
    units_v2 = [u for p in parents for u in reg.units_by_parent.get(p, [])]
    by_split_v2 = Counter(u.split for u in units_v2)
    counts["units_on_folder_parents_by_split"] = {**{k: int(by_split_v2[k]) for k in sorted(by_split_v2)}, "total": len(units_v2)}
    parent_set = set(parents)
    reg_nodes_v2 = [n for n in reg.nodes.values() if n["parent"] in parent_set]
    counts["registered_nodes_on_folder_parents"] = len(reg_nodes_v2)
    counts["registered_nodes_on_folder_parents_visible"] = int(sum(1 for n in reg_nodes_v2 if n["visible"]))
    counts["registered_nodes_on_folder_parents_visible_with_folder"] = int(
        sum(1 for n in reg_nodes_v2 if n["visible"] and loader.has_folder(n["parent"], n["node"]))
    )

    # Folder inventory (structural scan, no label values)
    inventory = [item for p in parents for item in loader.parent_inventory(p)]
    kinds = Counter(item["kind"] for item in inventory)
    counts["folders_total"] = len(inventory)
    counts["folders_root"] = int(kinds["root"])
    counts["folders_node"] = int(kinds["node"])
    counts["folders_replicate"] = int(kinds["replicate"])
    with_state = [i for i in inventory if i["has_state"]]
    counts["folders_with_state"] = len(with_state)
    counts["folders_with_state_root"] = int(sum(1 for i in with_state if i["kind"] == "root"))
    counts["folders_with_state_node_or_replicate"] = int(sum(1 for i in with_state if i["kind"] != "root"))
    counts["quantized_folders_without_state"] = int(sum(1 for i in inventory if i["has_labels"] and not i["has_state"] and i["kind"] != "root"))
    endpoint_ids = set(reg.unit_by_id)
    with_down = [i for i in inventory if i["has_downstream"]]
    counts["folders_with_downstream"] = len(with_down)
    counts["folders_with_downstream_root"] = int(sum(1 for i in with_down if i["kind"] == "root"))
    counts["folders_with_downstream_endpoint"] = int(sum(1 for i in with_down if i["kind"] == "node" and i["name"] in endpoint_ids))
    counts["folders_with_downstream_replicate"] = int(sum(1 for i in with_down if i["kind"] == "replicate"))
    counts["internal_node_folders_not_endpoint"] = int(sum(1 for i in inventory if i["kind"] == "node" and i["name"] not in endpoint_ids))

    dev_units = [u for u in units_v2 if u.split in DEV_SPLITS]
    counts["parents_with_train_or_val_units"] = len({u.parent for u in dev_units})
    lab = unit_df[unit_df["labelled"]]
    counts["labelled_train_val"] = int(len(lab))
    counts["labelled_train"] = int((lab["split"] == "train").sum())
    counts["labelled_val"] = int((lab["split"] == "val").sum())
    unl = unit_df[unit_df["split"].isin(DEV_SPLITS) & ~unit_df["labelled"]]
    counts["unlabelled_train_val"] = int(len(unl))
    counts["unlabelled_train_val_with_magnitude"] = int(unl["tag_magnitude"].sum())

    sealed_with_folder = [n for n in reg_nodes_v2 if not n["visible"] and loader.has_folder(n["parent"], n["node"])]
    counts["sealed_nodes_with_folder"] = len(sealed_with_folder)
    counts["sealed_nodes_with_folder_test_A_endpoints"] = int(
        sum(1 for n in sealed_with_folder if reg.unit_by_id.get(n["node"]) is not None and reg.unit_by_id[n["node"]].split == "test_A")
    )
    counts["sealed_replicate_twins"] = int(sum(1 for n in sealed_with_folder if loader.has_folder(n["parent"], n["node"] + "r")))
    through = lab[lab["n_sealed_on_path"] > 0]
    counts["labelled_units_through_sealed"] = int(len(through))
    counts["labelled_units_through_sealed_train"] = int((through["split"] == "train").sum())
    counts["labelled_units_through_sealed_val"] = int((through["split"] == "val").sum())
    rep_parents = sorted(lab.loc[lab["has_replicate"], "parent"].unique())
    counts["replicate_parents"] = len(rep_parents)
    # Replicate pairs: every replicate folder whose twin is not sealed (spec 5.1).
    usable = 0
    for item in inventory:
        if item["kind"] != "replicate" or not item["has_labels"]:
            continue
        twin = item["name"][:-1]
        if twin in reg.nodes and reg.nodes[twin]["visible"] and loader.folder_has_labels(item["parent"], twin):
            usable += 1
    counts["replicate_pairs_usable"] = usable

    # A.2 labelled train and val units by group
    counts["labelled_by_length"] = {str(k): int(v) for k, v in sorted(Counter(lab["n_actions"].astype(int)).items())}
    counts["labelled_by_last_op"] = {k: int(v) for k, v in sorted(Counter(lab["last_op"]).items())}
    counts["labelled_by_last_method"] = {k: int(v) for k, v in sorted(Counter(lab["last_method"]).items())}
    by_seed: dict[str, dict[str, int]] = {}
    pythia = lab[lab["family"] == "pythia"]
    for s in sorted(pythia["seed"].dropna().unique()):
        sub = pythia[pythia["seed"] == s]
        by_seed[str(int(s))] = {"train": int((sub["split"] == "train").sum()), "val": int((sub["split"] == "val").sum())}
    non = lab[lab["family"] != "pythia"]
    by_seed["non_pythia"] = {"train": int((non["split"] == "train").sum()), "val": int((non["split"] == "val").sum())}
    counts["labelled_by_seed"] = by_seed
    counts["labelled_by_stage_pythia"] = {k: int(v) for k, v in sorted(Counter(pythia["stage"]).items(), key=lambda kv: (H.stage_step(kv[0]) or 0, kv[0]))}
    counts["labelled_by_size_pythia"] = {k: int(v) for k, v in sorted(Counter(pythia["size_label"]).items())}
    counts["labelled_non_pythia_by_parent"] = {k: int(v) for k, v in sorted(Counter(non["parent"]).items())}
    cpt = lab[lab["tag_cpt"]]
    counts["labelled_with_cpt"] = int(len(cpt))
    counts["labelled_cpt_endpoint"] = int((cpt["last_method"] == "cpt").sum())
    counts["labelled_cpt_continue"] = int((cpt["last_method"] != "cpt").sum())

    pairs = swapped_pairs(lab)
    counts["swapped_pairs"] = int(len(pairs))
    counts["swapped_pairs_parents"] = int(pairs["parent"].nunique()) if len(pairs) else 0
    counts["swapped_pairs_by_kind"] = {k: int(v) for k, v in sorted(Counter(pairs["kind"]).items())}
    triples = sibling_triples(lab)
    no_cpt = triples[~triples["with_cpt"]]
    trip_counts = {f"{a}_{b}": int(v) for (a, b), v in sorted(Counter(zip(no_cpt["first_op"], no_cpt["second_op"])).items())}
    trip_counts["with_cpt"] = int(triples["with_cpt"].sum())
    with_cpt = triples[triples["with_cpt"]]
    for (a, b), v in sorted(Counter(zip(with_cpt["first_op"], with_cpt["second_op"])).items()):
        trip_counts[f"with_cpt_{a}_{b}"] = int(v)
    counts["sibling_triples"] = trip_counts

    counts["candidate_sets_with_cpt"] = _candidate_set_counts(lab)
    counts["candidate_sets_main"] = _candidate_set_counts(lab[~lab["tag_cpt"]])
    counts["distinct_targets"] = int(lab["target_key"].nunique())
    anchor_units = unit_df[unit_df["is_anchor"] & unit_df["split"].isin(DEV_SPLITS)]
    counts["anchor_units"] = int(len(anchor_units))
    counts["anchor_units_train"] = int((anchor_units["split"] == "train").sum())
    counts["anchor_units_val"] = int((anchor_units["split"] == "val").sum())
    counts["anchor_programs"] = len(anchors)
    counts["main_units_per_split"] = dev_split_main_unit_counts(lab)

    # A.3 and A.5 reference numbers
    reference: dict[str, Any] = {}
    d = lab["d_c4"].to_numpy(dtype=float)
    d = d[np.isfinite(d)]
    if d.size:
        absd = np.abs(d)
        # The 90th percentile with method "higher" is the smallest value of the
        # top 10 percent, so the stratum |d| >= thr holds ceil(0.1 n) units.
        thr = float(np.percentile(absd, 90, method="higher"))
        reference["d_c4"] = {
            "median": float(np.median(d)), "mean": float(d.mean()),
            "p10": float(np.percentile(d, 10)), "p90": float(np.percentile(d, 90)),
            "min": float(d.min()), "max": float(d.max()),
            "share_above_zero": float((d > 0).mean()),
            "top10_threshold": thr,
            "top10_units": int((absd >= thr).sum()),
            "top10_share_of_total": float(absd[absd >= thr].sum() / absd.sum()),
        }
        se = lab["d_c4_se"].to_numpy(dtype=float)
        se = se[np.isfinite(se)]
        reference["d_c4_se"] = {
            "median": float(np.median(se)), "mean": float(se.mean()),
            "p10": float(np.percentile(se, 10)), "p90": float(np.percentile(se, 90)),
        }
        reference["d_c4_by_last_op"] = {
            op: {"median": float(np.median(g)), "mean": float(np.mean(g))}
            for op, g in lab.groupby("last_op")["d_c4"]
        }
    gpu: dict[str, dict[str, float]] = {}
    tr = trans_df[trans_df["dst_labelled"]]
    for size, g in tr.groupby("size_label"):
        row: dict[str, float] = {}
        for method in ("wanda", "sparsegpt", "gptq", "rtn"):
            vals = g.loc[g["method"] == method, "gpu_seconds_action"].dropna()
            if len(vals):
                row[method] = float(vals.median())
        for kind in ("ft", "lora", "cpt"):
            vals = g.loc[(g["kind"] == kind) & (g["budget"] == 1.0), "gpu_seconds_action"].dropna()
            if len(vals):
                row[kind] = float(vals.median())
        gpu[size] = row
    reference["gpu_seconds_median_by_size"] = gpu

    anchors_sorted = sorted(anchors)
    report = {
        "meta": {
            "written_utc": utc_now(),
            "label_version": builder.config["labels"]["version"],
            "data_root": builder.config["data"]["root"],
            "registry_sha256": reg.registry_sha256,
            "registry_hash_ok": reg.hash_ok,
            "config_hash": config_hash(builder.config),
            "git_commit": git_commit(builder.config.get("repo_root")),
            "package_versions": package_versions(),
            "unit_rows": int(len(unit_df)),
            "transition_rows": int(len(trans_df)),
            "unit_columns": int(unit_df.shape[1]),
            "transition_columns": int(trans_df.shape[1]),
        },
        "counts": counts,
        "reference": reference,
        "checks": builder.checks.as_dict(),
        "anchor_programs": anchors_sorted,
        "anchor_programs_match_appendix_a4": anchors_sorted == sorted(ANCHOR_PROGRAMS_A4),
    }
    return report


# ---------------------------------------------------------------------------
# Comparison with the expected counts and the public entry points
# ---------------------------------------------------------------------------

def _flat(d: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def rec(node: Any, path: list[str]) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                rec(v, path + [str(k)])
        else:
            out[".".join(path)] = node

    rec(d, [])
    return out


def compare_counts(observed: dict, expected: dict) -> list[dict[str, Any]]:
    """Every expected key must be present and equal. Returns the differences."""
    obs = _flat(observed)
    exp = _flat(expected)
    diffs = []
    for key, value in exp.items():
        got = obs.get(key, "missing")
        same = got == value or (
            isinstance(got, (int, float)) and isinstance(value, (int, float)) and math.isclose(got, value, rel_tol=0, abs_tol=1e-9)
        )
        if not same:
            diffs.append({"key": key, "expected": value, "observed": got})
    return diffs


def load_expected_counts(config: dict) -> dict | None:
    path = config["registry"].get("expected_counts")
    if not path:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    import yaml

    with open(path) as f:
        return yaml.safe_load(f) or {}


class CountDriftError(RuntimeError):
    pass


def build_tables(config: dict, registry: Registry | None = None, loader: Loader | None = None) -> BuildResult:
    registry = registry or load_registry(config)
    loader = loader or Loader(config, registry)
    result = TableBuilder(config, registry, loader).build()
    expected = load_expected_counts(config)
    if expected is not None:
        diffs = compare_counts(result.report["counts"], expected.get("counts", {}))
        result.report["expected_counts_file"] = str(config["registry"]["expected_counts"])
        result.report["count_differences"] = diffs
        if diffs and not config["registry"].get("allow_count_drift"):
            lines = "\n".join(f"  {d['key']}: expected {d['expected']}, observed {d['observed']}" for d in diffs)
            raise CountDriftError(f"{len(diffs)} count(s) differ from Appendix A:\n{lines}")
    return result


def write_build_outputs(config: dict, result: BuildResult) -> dict[str, str]:
    """Write the two tables (parquet and CSV) and the build report. Returns paths."""
    out_dir = results_root(config) / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    unit_csv_hash = write_csv(result.unit_table, out_dir / "unit_table.csv", UNIT_SCHEMA)
    trans_csv_hash = write_csv(result.transition_table, out_dir / "transition_table.csv", TRANSITION_SCHEMA)
    write_parquet(result.unit_table, out_dir / "unit_table.parquet")
    write_parquet(result.transition_table, out_dir / "transition_table.parquet")
    if result.model_cards is not None:
        write_csv(result.model_cards, out_dir / "model_cards.csv", MODEL_CARD_SCHEMA)
        write_parquet(result.model_cards, out_dir / "model_cards.parquet")
    result.report["meta"]["unit_table_hash"] = unit_csv_hash
    result.report["meta"]["transition_table_hash"] = trans_csv_hash
    with open(out_dir / "build_report.json", "w") as f:
        json.dump(result.report, f, indent=1, sort_keys=True)
    return {
        "unit_table": str(out_dir / "unit_table.parquet"),
        "transition_table": str(out_dir / "transition_table.parquet"),
        "build_report": str(out_dir / "build_report.json"),
        "unit_table_hash": unit_csv_hash,
    }


def run_build(config: dict) -> dict[str, str]:
    """The `build-tables` command: build, write, log environment and timing."""
    t0 = time.time()
    result = build_tables(config)
    paths = write_build_outputs(config, result)
    logs = results_root(config) / "logs"
    write_environment(logs / "environment.txt")
    append_timing(logs / "timing.csv", "build_tables", time.time() - t0, f"rows={len(result.unit_table)}")
    return paths
