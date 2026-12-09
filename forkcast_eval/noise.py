"""Noise floor from replicate pairs (spec section 5).

A replicate pair is a folder `<node_id>r` and its twin `<node_id>` under the
same parent, both with labels, with the twin not sealed. This module is the
only one that reads replicate folders (rule 5). It writes, under
results/noise/:

    replicate_pairs.csv   one row per usable pair with the signed differences
    noise_floor.csv       the statistics of section 5.2 per text set and stratum
    noise_floor.json      the same plus the Appendix A.3 reference rows
    field_noise.csv       sigma_f of section 5.4 per field
    seed_spread.csv       the seed spread of section 5.5
    tau_tie.csv           the tie threshold table of section 5.6
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import results_root
from .loader import GLOBAL_STATE_FIELDS, STATE_FIELDS, TASKS, TEXT_SET_NAMES, FolderRecord, Loader
from .registry import Registry, load_registry
from .tableio import Schema, apply_schema, read_parquet, write_csv
from .util import append_timing, utc_now

log = logging.getLogger(__name__)

NOISE_DEFAULTS: dict[str, Any] = {
    "min_pairs_stratum": 10,
    "bootstrap_resamples": 2000,
    "triple_draws": 20000,
    "field_min_pairs": 20,
    "seed_spread_min_seeds": 3,
    "seed_spread_family": "pythia",
    "tau_tie_proxy": {},
}

FIELD_GROUPS: dict[str, str] = {}
for _f in STATE_FIELDS:
    if _f in GLOBAL_STATE_FIELDS:
        FIELD_GROUPS[f"state.{_f}"] = "quality"
    elif ".w_" in _f:
        FIELD_GROUPS[f"state.{_f}"] = "weights"
    elif ".act_" in _f:
        FIELD_GROUPS[f"state.{_f}"] = "activations"
    elif ".grad_ratio." in _f:
        FIELD_GROUPS[f"state.{_f}"] = "gradients"
    elif ".sparsity." in _f:
        FIELD_GROUPS[f"state.{_f}"] = "sparsity"
for _t in TEXT_SET_NAMES:
    FIELD_GROUPS[f"nll.{_t}"] = "nll"
for _task in TASKS:
    FIELD_GROUPS[f"acc.{_task}"] = "downstream"


def noise_config(config: dict) -> dict[str, Any]:
    out = dict(NOISE_DEFAULTS)
    out.update(config.get("noise", {}) or {})
    return out


# ---------------------------------------------------------------------------
# Replicate reads
# ---------------------------------------------------------------------------

def replicate_record(loader: Loader, parent: str, node_id: str) -> FolderRecord | None:
    """The replicate twin of a visible node, or None. The one entry point for
    replicate folders; the unit table build calls it for `d_{s}_rep`."""
    return loader.replicate(parent, node_id)


PAIR_SCHEMA: Schema = (
    [("parent", "str"), ("node_id", "str"), ("family", "str"), ("size_label", "str"), ("stage", "str"),
     ("seed", "Int64"), ("k", "Int64"), ("op", "str"), ("method", "str"), ("prefix_json", "str"),
     ("is_endpoint", "bool"), ("tag_cpt", "bool"), ("has_state_both", "bool"), ("has_acc_both", "bool")]
    + [(f"d_{t}", "float") for t in TEXT_SET_NAMES]
    + [(f"delta_{t}", "float") for t in TEXT_SET_NAMES]
    + [(f"delta_state.{f}", "float") for f in STATE_FIELDS]
    + [(f"delta_acc.{task}", "float") for task in TASKS]
)


def replicate_pairs(loader: Loader, registry: Registry, transitions: pd.DataFrame) -> pd.DataFrame:
    """One row per usable replicate pair with signed differences `rep - node`."""
    rows = []
    endpoints = set(registry.unit_by_id)
    trans = transitions.set_index("dst_node")
    for parent in loader.parents_with_folder:
        names = loader.folder_names(parent)
        for name in sorted(names):
            if name == "root" or not name.endswith("r"):
                continue
            node_id = name[:-1]
            if node_id not in registry.nodes or registry.nodes[node_id]["parent"] != parent:
                continue
            if registry.is_sealed_node(node_id):
                continue  # twin of a sealed node: never used (section 5.1)
            if not loader.folder_has_labels(parent, node_id) or not loader.folder_has_labels(parent, name):
                continue
            node = loader.node(parent, node_id)
            rep = replicate_record(loader, parent, node_id)
            if node is None or rep is None:
                continue
            edge = trans.loc[node_id]
            row: dict[str, Any] = {
                "parent": parent,
                "node_id": node_id,
                "family": edge["family"],
                "size_label": edge["size_label"],
                "stage": edge["stage"],
                "seed": edge["seed"],
                "k": int(edge["k"]),
                "op": edge["op"],
                "method": edge["method"],
                "prefix_json": edge["prefix_json"],
                "is_endpoint": node_id in endpoints,
                "tag_cpt": bool(edge["tag_cpt_edge"] or edge["tag_cpt_upstream"]),
                "has_state_both": bool(node.has_state and rep.has_state),
                "has_acc_both": bool(node.has_downstream and rep.has_downstream),
            }
            for t in TEXT_SET_NAMES:
                row[f"d_{t}"] = edge[f"d_cum_{t}"]
                row[f"delta_{t}"] = rep.nll_mean(t) - node.nll_mean(t)
            for f in STATE_FIELDS:
                row[f"delta_state.{f}"] = (rep.state(f) - node.state(f)) if row["has_state_both"] else float("nan")
            for task in TASKS:
                row[f"delta_acc.{task}"] = (rep.acc(task) - node.acc(task)) if row["has_acc_both"] else float("nan")
            rows.append(row)
    df = apply_schema(rows, PAIR_SCHEMA)
    return df.sort_values(["parent", "node_id"], kind="mergesort").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Section 5.2 statistics
# ---------------------------------------------------------------------------

def nf_stats(delta: pd.Series, parent: pd.Series) -> dict[str, Any]:
    """The four statistics of section 5.2 over a set of pairs."""
    a = delta.abs()
    if len(a) == 0:
        return {"n_pairs": 0, "n_parents": 0, "nf_mae": float("nan"), "nf_mae_pooled": float("nan"),
                "nf_median": float("nan"), "nf_sd": float("nan")}
    per_parent = a.groupby(parent.values).mean()
    return {
        "n_pairs": int(len(a)),
        "n_parents": int(per_parent.size),
        "nf_mae": float(per_parent.mean()),
        "nf_mae_pooled": float(a.mean()),
        "nf_median": float(a.median()),
        "nf_sd": float(math.sqrt(float((a ** 2).mean()) / 2.0)),
    }


def _strata(pairs: pd.DataFrame, text_set: str) -> list[tuple[str, str, pd.Series]]:
    """(stratum type, stratum label, mask) for the strata of section 5.2."""
    out: list[tuple[str, str, pd.Series]] = [("all", "all", pd.Series(True, index=pairs.index))]
    for col, kind in (("size_label", "size"), ("stage", "stage"), ("op", "last_op"), ("method", "last_method"), ("k", "n_actions")):
        for value in sorted(pairs[col].dropna().unique(), key=lambda v: (isinstance(v, str), v)):
            out.append((kind, str(value), pairs[col] == value))
    for (size, stage), _ in pairs.groupby(["size_label", "stage"], sort=True):
        out.append(("size_stage", f"{size}/{stage}", (pairs["size_label"] == size) & (pairs["stage"] == stage)))
    magnitude = pairs[f"d_{text_set}"].abs()
    if magnitude.notna().sum() >= 10:
        deciles = pd.qcut(magnitude.rank(method="first"), 10, labels=False)
        for q in range(10):
            out.append(("effect_decile", str(q + 1), deciles == q))
    return out


def noise_floor_table(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for t in TEXT_SET_NAMES:
        for kind, label, mask in _strata(pairs, t):
            sub = pairs[mask]
            stats = nf_stats(sub[f"delta_{t}"], sub["parent"])
            rows.append({"text_set": t, "stratum_type": kind, "stratum": label, **stats})
    schema: Schema = [("text_set", "str"), ("stratum_type", "str"), ("stratum", "str"), ("n_pairs", "Int64"),
                      ("n_parents", "Int64"), ("nf_mae", "float"), ("nf_mae_pooled", "float"),
                      ("nf_median", "float"), ("nf_sd", "float")]
    return apply_schema(rows, schema)


NOISE_FLOOR_SCHEMA: Schema = [("text_set", "str"), ("stratum_type", "str"), ("stratum", "str"), ("n_pairs", "Int64"),
                              ("n_parents", "Int64"), ("nf_mae", "float"), ("nf_mae_pooled", "float"),
                              ("nf_median", "float"), ("nf_sd", "float")]


# ---------------------------------------------------------------------------
# Section 5.4 field noise
# ---------------------------------------------------------------------------

FIELD_NOISE_SCHEMA: Schema = [("field", "str"), ("group", "str"), ("n_pairs", "Int64"), ("sigma", "float"), ("available", "bool")]


def field_noise(pairs: pd.DataFrame, min_pairs: int) -> pd.DataFrame:
    rows = []
    for field, group in FIELD_GROUPS.items():
        if field.startswith("state."):
            col = pairs.loc[pairs["has_state_both"], f"delta_{field}"]
        elif field.startswith("nll."):
            col = pairs[f"delta_{field.split('.', 1)[1]}"]
        else:
            col = pairs.loc[pairs["has_acc_both"], f"delta_{field}"]
        col = col.dropna()
        n = int(len(col))
        sigma = float(math.sqrt(float((col ** 2).mean()) / 2.0)) if n else float("nan")
        rows.append({"field": field, "group": group, "n_pairs": n, "sigma": sigma if n >= min_pairs else float("nan"),
                     "available": n >= min_pairs})
    return apply_schema(rows, FIELD_NOISE_SCHEMA)


# ---------------------------------------------------------------------------
# Section 5.5 seed spread
# ---------------------------------------------------------------------------

SEED_SPREAD_SCHEMA: Schema = [("program_json", "str"), ("size_label", "str"), ("stage", "str"), ("n_seeds", "Int64"),
                              ("sd_d_c4", "float")]


def seed_spread(units: pd.DataFrame, family: str, min_seeds: int) -> pd.DataFrame:
    """Standard deviation of d_c4 across seeds per (program, size, stage)."""
    lab = units[units["labelled"] & (units["family"] == family) & units["seed"].notna() & units["d_c4"].notna()]
    rows = []
    for (pj, size, stage), g in lab.groupby(["program_json", "size_label", "stage"], sort=True):
        by_seed = g.groupby("seed")["d_c4"].mean()
        if len(by_seed) >= min_seeds:
            rows.append({"program_json": pj, "size_label": size, "stage": stage, "n_seeds": int(len(by_seed)),
                         "sd_d_c4": float(by_seed.std(ddof=1))})
    return apply_schema(rows, SEED_SPREAD_SCHEMA)


def seed_spread_summary(spread: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"all": float(spread["sd_d_c4"].mean()) if len(spread) else float("nan"), "n_groups": int(len(spread)),
                           "by_stage": {}, "by_size": {}}
    for stage, g in spread.groupby("stage"):
        out["by_stage"][stage] = float(g["sd_d_c4"].mean())
    for size, g in spread.groupby("size_label"):
        out["by_size"][size] = float(g["sd_d_c4"].mean())
    return out


# ---------------------------------------------------------------------------
# Section 5.6 tie threshold
# ---------------------------------------------------------------------------

TAU_TIE_SCHEMA: Schema = [("parent", "str"), ("text_set", "str"), ("tau_tie", "float"), ("n_pairs", "Int64"),
                          ("stratum_used", "str"), ("tau_tie_low", "float"), ("tau_tie_high", "float"),
                          ("nf_sd", "float"), ("tau_90", "float"), ("tau_90_triple", "float")]


def _stratum_values(delta: np.ndarray, parent: np.ndarray, resamples: int, triple_draws: int) -> dict[str, float]:
    """tau_tie and its companions over one set of pairs."""
    a = np.abs(delta)
    per_parent = pd.Series(a).groupby(parent).mean()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, a.size, size=(resamples, a.size))
    means = a[idx].mean(axis=1)
    rng_t = np.random.default_rng(0)
    tri = rng_t.integers(0, delta.size, size=(triple_draws, 3))
    triple = np.abs(delta[tri].sum(axis=1)) / math.sqrt(2.0)
    return {
        "tau_tie": float(per_parent.mean()),
        "tau_tie_low": float(np.percentile(means, 2.5, method="linear")),
        "tau_tie_high": float(np.percentile(means, 97.5, method="linear")),
        "nf_sd": float(math.sqrt(float((a ** 2).mean()) / 2.0)),
        "tau_90": float(np.percentile(a, 90, method="linear")),
        "tau_90_triple": float(np.percentile(triple, 90, method="linear")),
    }


def tau_tie_table(pairs: pd.DataFrame, units: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """One row per parent with a folder and text set (section 5.6)."""
    parents = units.drop_duplicates("parent")[["parent", "size_label", "stage"]].sort_values("parent")
    proxy: dict[str, str] = dict(cfg.get("tau_tie_proxy") or {})
    min_pairs = int(cfg["min_pairs_stratum"])
    resamples = int(cfg["bootstrap_resamples"])
    draws = int(cfg["triple_draws"])
    stratum_of = {row.parent: (row.size_label, row.stage) for row in parents.itertuples()}
    cache: dict[tuple[str, str], tuple[dict[str, float], int, str]] = {}

    def values_for(parent: str, t: str) -> tuple[dict[str, float], int, str]:
        source = proxy.get(parent, parent)
        size, stage = stratum_of[source]
        sub = pairs[(pairs["size_label"] == size) & (pairs["stage"] == stage)]
        label = f"size_stage:{size}/{stage}"
        if len(sub) < min_pairs:
            sub = pairs
            label = "global"
        if source != parent:
            label = f"proxy:{source};{label}"
        key = (label, t)
        if key not in cache:
            if len(sub) == 0:
                cache[key] = ({k: float("nan") for k in ("tau_tie", "tau_tie_low", "tau_tie_high", "nf_sd", "tau_90", "tau_90_triple")}, 0, label)
            else:
                cache[key] = (_stratum_values(sub[f"delta_{t}"].to_numpy(dtype=float), sub["parent"].to_numpy(), resamples, draws), int(len(sub)), label)
        return cache[key]

    rows = []
    for parent in parents["parent"]:
        for t in TEXT_SET_NAMES:
            vals, n, label = values_for(parent, t)
            rows.append({"parent": parent, "text_set": t, "n_pairs": n, "stratum_used": label, **vals})
    return apply_schema(rows, TAU_TIE_SCHEMA)


def split_noise_floor(tau: pd.DataFrame, parents: list[str], text_set: str = "c4") -> dict[str, float]:
    """Noise floor of a split: the unweighted mean of tau_tie over its score parents,
    with the means of the bootstrap bounds (section 5.6)."""
    sub = tau[(tau["text_set"] == text_set) & tau["parent"].isin(parents)]
    if len(sub) == 0:
        return {"value": float("nan"), "low": float("nan"), "high": float("nan"), "n_parents": 0}
    return {"value": float(sub["tau_tie"].mean()), "low": float(sub["tau_tie_low"].mean()),
            "high": float(sub["tau_tie_high"].mean()), "n_parents": int(len(sub))}


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def appendix_a3(floor: pd.DataFrame) -> dict[str, Any]:
    """The replicate rows of Appendix A.3, read from the noise floor table."""
    def get(t: str, kind: str, label: str, col: str) -> float:
        row = floor[(floor["text_set"] == t) & (floor["stratum_type"] == kind) & (floor["stratum"] == label)]
        return float(row[col].iloc[0]) if len(row) else float("nan")

    out: dict[str, Any] = {
        "pairs": int(get("c4", "all", "all", "n_pairs")),
        "pooled_mean": get("c4", "all", "all", "nf_mae_pooled"),
        "pooled_median": get("c4", "all", "all", "nf_median"),
        "nf_sd": get("c4", "all", "all", "nf_sd"),
        "per_parent_mean": get("c4", "all", "all", "nf_mae"),
        "by_stage_pooled": {s: get("c4", "stage", s, "nf_mae_pooled") for s in sorted(floor.loc[floor["stratum_type"] == "stage", "stratum"].unique())},
        "by_last_op_pooled": {s: get("c4", "last_op", s, "nf_mae_pooled") for s in sorted(floor.loc[floor["stratum_type"] == "last_op", "stratum"].unique())},
        "other_sets_pooled": {t: get(t, "all", "all", "nf_mae_pooled") for t in TEXT_SET_NAMES if t != "c4"},
    }
    return out


def run_noise(config: dict, registry: Registry | None = None, loader: Loader | None = None) -> dict[str, Any]:
    """Compute and write everything of section 5 except the ranking-metric row."""
    t0 = time.time()
    cfg = noise_config(config)
    registry = registry or load_registry(config)
    loader = loader or Loader(config, registry)
    data_dir = results_root(config) / "data"
    units = read_parquet(data_dir / "unit_table.parquet")
    transitions = read_parquet(data_dir / "transition_table.parquet")

    pairs = replicate_pairs(loader, registry, transitions)
    floor = noise_floor_table(pairs)
    fields = field_noise(pairs, int(cfg["field_min_pairs"]))
    spread = seed_spread(units, str(cfg["seed_spread_family"]), int(cfg["seed_spread_min_seeds"]))
    tau = tau_tie_table(pairs, units, cfg)

    out_dir = results_root(config) / "noise"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(pairs, out_dir / "replicate_pairs.csv", PAIR_SCHEMA)
    write_csv(floor, out_dir / "noise_floor.csv", NOISE_FLOOR_SCHEMA)
    write_csv(fields, out_dir / "field_noise.csv", FIELD_NOISE_SCHEMA)
    write_csv(spread, out_dir / "seed_spread.csv", SEED_SPREAD_SCHEMA)
    write_csv(tau, out_dir / "tau_tie.csv", TAU_TIE_SCHEMA)
    summary = {
        "written_utc": utc_now(),
        "n_pairs": int(len(pairs)),
        "n_replicate_parents": int(pairs["parent"].nunique()),
        "pairs_by_parent": {p: int(n) for p, n in pairs.groupby("parent").size().items()},
        "appendix_a3": appendix_a3(floor),
        "seed_spread": seed_spread_summary(spread),
        "fields_unavailable": [f for f, a in zip(fields["field"], fields["available"]) if not a],
        "tau_tie_c4": {p: float(v) for p, v in zip(tau.loc[tau["text_set"] == "c4", "parent"], tau.loc[tau["text_set"] == "c4", "tau_tie"])},
        "tau_tie_strata": {p: s for p, s in zip(tau.loc[tau["text_set"] == "c4", "parent"], tau.loc[tau["text_set"] == "c4", "stratum_used"])},
        "config": cfg,
    }
    with open(out_dir / "noise_floor.json", "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    append_timing(results_root(config) / "logs" / "timing.csv", "noise", time.time() - t0, f"pairs={len(pairs)}")
    return summary


def read_tau_tie(config: dict) -> pd.DataFrame:
    from .tableio import read_csv

    return read_csv(results_root(config) / "noise" / "tau_tie.csv", TAU_TIE_SCHEMA)


def read_noise_floor(config: dict) -> pd.DataFrame:
    from .tableio import read_csv

    return read_csv(results_root(config) / "noise" / "noise_floor.csv", NOISE_FLOOR_SCHEMA)


def read_field_noise(config: dict) -> pd.DataFrame:
    from .tableio import read_csv

    return read_csv(results_root(config) / "noise" / "field_noise.csv", FIELD_NOISE_SCHEMA)
