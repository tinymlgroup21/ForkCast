"""T1 dataset summary and T1b noise floor (spec section 9.1)."""

from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any

import pandas as pd

from .. import noise as N
from ..config import results_root
from ..loader import RUNTIME_FIELDS, STATE_FIELDS, TEXT_SET_NAMES
from ..splits import read_manifest
from ..tableio import read_parquet
from ..tables_build import sibling_triples, swapped_pairs
from .render import Cell, Table, write_table

T1_COLUMNS = [
    "Training units", "Score units", "Main units", "cpt units excluded", "Units without labels",
    "Candidate sets of size 3 or more", "Units in those sets", "Swapped-order pairs", "Sibling triples",
    "Units with last step unavailable", "Replicate pairs on the score parents", "Noise floor of the split",
]

STAGE_ORDER = ["step4000", "step16000", "step64000", "step100000", "step120000", "step143000", "final"]
SIZE_ORDER = ["70m", "160m", "410m", "135m", "360m", "600m", "10m", "20m"]


def _order(values: list[str], preferred: list[str]) -> list[str]:
    rank = {v: i for i, v in enumerate(preferred)}
    return sorted(values, key=lambda v: (rank.get(v, len(preferred)), v))


def _header(config: dict, units: pd.DataFrame, report: dict) -> list[str]:
    meta = report["meta"]
    counts = report["counts"]
    lab = units[units["labelled"]]
    lines = [
        f"Registry SHA256: units.jsonl `{meta['registry_sha256'].get('units.jsonl', '')}`, nodes.jsonl `{meta['registry_sha256'].get('nodes.jsonl', '')}`.",
        f"Label version {meta['label_version']}. Parents with a folder: {counts['parents_with_folder']}. Parents with train or val units: {counts['parents_with_train_or_val_units']}.",
        f"Labelled units by split: train {counts['labelled_train']:,}, val {counts['labelled_val']:,}. Unlabelled train and val units: {counts['unlabelled_train_val']:,}, all with a magnitude pruning step (no v2 labels).",
        "Program length histogram (labelled): " + ", ".join(f"{k}: {v:,}" for k, v in counts["labelled_by_length"].items()) + ".",
        "Last action histogram (labelled): " + ", ".join(f"{k} {v:,}" for k, v in counts["labelled_by_last_method"].items()) + ".",
        f"State fields: {len(STATE_FIELDS)} (8 global, 72 block). Runtime fields: {len(RUNTIME_FIELDS)}, absent from the dataset. The fixed-width 429-column vector of the proposal does not exist; the feature vector of spec section 3.3 replaces it.",
    ]
    unavailable = []
    unavailable.append(f"`rt0.*`, `rtn.*` ({len(RUNTIME_FIELDS)} fields each): unavailable on all {len(units):,} units")
    quant = lab[lab["last_op"] == "quant"]
    unavailable.append(f"`sn.*` (80 fields): unavailable on {len(quant):,} of {len(lab):,} labelled units (quantized endpoints)")
    no_tokens = lab[lab["h.tokens_seen_source"] == "unavailable"]
    unavailable.append(f"`h.tokens_seen`, `h.current_lr`: unavailable on {len(no_tokens):,} labelled units ({no_tokens['parent'].nunique()} parents without a known schedule)")
    unavailable.append(f"`last_step_measured` mode: unavailable on {int((~lab['avail_last_step_measured']).sum()):,} labelled units (path through a sealed node)")
    no_gpu = lab[~lab["avail_gpu_seconds_path"]]
    unavailable.append(f"`gpu_seconds_path`: unavailable on {len(no_gpu):,} labelled units")
    lines.append("Unavailable fields: " + "; ".join(unavailable) + ".")
    return lines


def build_t1(config: dict) -> Table:
    data_dir = results_root(config) / "data"
    units = read_parquet(data_dir / "unit_table.parquet")
    with open(data_dir / "build_report.json") as f:
        report = json.load(f)
    manifest, _ = read_manifest(config)
    tau = N.read_tau_tie(config)
    pairs_path = results_root(config) / "noise" / "replicate_pairs.csv"
    pairs = pd.read_csv(pairs_path, usecols=["parent"]) if pairs_path.is_file() else pd.DataFrame({"parent": []})
    pairs_by_parent = Counter(pairs["parent"])

    table = Table(name="T1_dataset_summary", title="T1. Dataset summary", header=_header(config, units, report))
    table.block_titles["splits"] = "Splits and folds"
    by_id = units.set_index("unit_id")
    for split, by_fold in manifest.items():
        for fold, entry in by_fold.items():
            row = f"{split}/{fold}" if fold != "all" else split
            counts = entry["counts"]
            score_parents = sorted(by_id.loc[entry["score_units"], "parent"].unique())
            dev_on_score_parents = units[units["parent"].isin(score_parents) & units["split"].isin(["train", "val"])]
            main = by_id.loc[entry["main_units"]].reset_index()
            n_pairs = int(len(swapped_pairs(main))) if len(main) else 0
            n_triples = int(len(sibling_triples(main))) if len(main) else 0
            rep_pairs = int(sum(pairs_by_parent.get(p, 0) for p in score_parents))
            floor = N.split_noise_floor(tau, score_parents, "c4")
            values: dict[str, Any] = {
                "Training units": counts["train_units"],
                "Score units": counts["score_units"],
                "Main units": counts["main_units"],
                "cpt units excluded": counts["cpt_units"],
                "Units without labels": int((~dev_on_score_parents["labelled"]).sum()),
                "Candidate sets of size 3 or more": counts["sets_ge3"],
                "Units in those sets": counts["units_in_sets_ge3"],
                "Swapped-order pairs": n_pairs,
                "Sibling triples": n_triples,
                "Units with last step unavailable": counts["last_step_unavailable"],
                "Replicate pairs on the score parents": rep_pairs,
            }
            for col, v in values.items():
                table.add(Cell("splits", row, col, value=float(v), n_units=counts["score_units"], n_parents=counts["score_parents"], kind="count"))
            table.add(Cell("splits", row, "Noise floor of the split", value=floor["value"], ci_low=floor["low"], ci_high=floor["high"],
                           n_parents=floor["n_parents"], status="ok" if not math.isnan(floor["value"]) else "no_data"))
    table.notes.append("Noise floor of the split: unweighted mean of `tau_tie` on `d_c4` over the score parents (spec section 5.6), with the means of the pair-bootstrap bounds. The bounds come from a pair bootstrap inside the replicate parent of each stratum, not from a parent bootstrap, and do not cover the seed-transfer assumption.")
    table.notes.append("Swapped-order pairs and sibling triples are counted among the main units of the split (spec section 8.6).")
    table.notes.append("Units without labels: registered train and val units on the score parents without v2 labels (magnitude pruning).")
    return table


def build_t1b(config: dict) -> Table:
    floor = N.read_noise_floor(config)
    with open(results_root(config) / "noise" / "noise_floor.json") as f:
        summary = json.load(f)
    spread = summary.get("seed_spread", {})
    table = Table(name="T1b_noise_floor", title="T1b. Noise floor from replicate pairs")
    cols = {"n_pairs": "Pairs", "nf_mae": "Mean absolute difference, per parent", "nf_mae_pooled": "Mean absolute difference, pooled",
            "nf_median": "Median absolute difference", "nf_sd": "Measurement standard deviation"}
    type_order = ["all", "size", "stage", "last_op", "last_method", "n_actions", "effect_decile", "size_stage"]
    type_label = {"all": "All", "size": "By size", "stage": "By stage", "last_op": "By last op", "last_method": "By last method",
                  "n_actions": "By length", "effect_decile": "By effect decile", "size_stage": "By size and stage"}
    for t in TEXT_SET_NAMES:
        block = f"d_{t}"
        table.block_titles[block] = f"Text set `{t}` (target `d_{t}`)"
        sub = floor[floor["text_set"] == t]
        for kind in type_order:
            part = sub[sub["stratum_type"] == kind]
            labels = list(part["stratum"])
            if kind == "stage":
                labels = _order(labels, STAGE_ORDER)
            elif kind == "size":
                labels = _order(labels, SIZE_ORDER)
            elif kind in ("n_actions", "effect_decile"):
                labels = sorted(labels, key=lambda v: int(v))
            for label in labels:
                r = part[part["stratum"] == label].iloc[0]
                row = f"{type_label[kind]}: {label}" if kind != "all" else "All"
                for col, name in cols.items():
                    v = r[col]
                    table.add(Cell(block, row, name, value=float(v) if not pd.isna(v) else float("nan"),
                                   n_units=int(r["n_pairs"]), n_parents=int(r["n_parents"]), kind="count" if col == "n_pairs" else "float",
                                   status="ok" if int(r["n_pairs"]) > 0 else "no_data"))
                seed_value = float("nan")
                if t == "c4":
                    if kind == "all":
                        seed_value = spread.get("all", float("nan"))
                    elif kind == "stage":
                        seed_value = spread.get("by_stage", {}).get(label, float("nan"))
                    elif kind == "size":
                        seed_value = spread.get("by_size", {}).get(label, float("nan"))
                table.add(Cell(block, row, "Seed spread (reference)", value=seed_value if seed_value is not None else float("nan"),
                               status="ok" if seed_value is not None and not math.isnan(seed_value) else "no_data"))
    table.notes.append("Statistics of spec section 5.2 over the usable replicate pairs: `nf_mae` per parent then averaged, `nf_mae_pooled`, `nf_median`, `nf_sd` = sqrt(mean(delta^2) / 2).")
    table.notes.append(f"Seed spread (spec section 5.5): mean over (program, size, stage) groups with labelled units on at least {summary['config']['seed_spread_min_seeds']} seeds of the standard deviation of `d_c4` across seeds, {spread.get('n_groups', 0)} groups. Reference only, never a threshold.")
    table.notes.append("Effect deciles are deciles of the absolute original effect on the same text set over the pairs.")
    return table


def write_t1(config: dict) -> dict[str, str]:
    return write_table(config, build_t1(config))


def write_t1b(config: dict) -> dict[str, str]:
    return write_table(config, build_t1b(config))
