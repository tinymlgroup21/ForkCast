"""Splits, folds, the training-target rule and the split manifest (spec section 4).

A split assigns each labelled, non-sealed, non-magnitude unit to a training
side, a score side, or neither. The definitions are data in
configs/splits.yaml. This module turns them into unit id lists, applies the
training-target rule of section 4.1, builds the inner folds of section 4.6 and
writes results/data/splits.json with its hash (section 4.7).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from .config import results_root
from .util import append_timing, compact_json, sha256_text, utc_now

log = logging.getLogger(__name__)

N_INNER_FOLDS = 5
INNER_SEED = 0


class SplitError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def base_mask(units: pd.DataFrame, include_magnitude: bool = False) -> pd.Series:
    """Labelled, non-sealed, non-magnitude units (section 4, first paragraph).

    `include_magnitude` keeps the magnitude-pruning units. It is off for the
    spec's splits and on only for split files that score a unit list another
    evaluation defined (`splits.include_magnitude` in the config).
    """
    mask = units["labelled"] & ~units["is_sealed"]
    if not include_magnitude:
        mask &= ~units["tag_magnitude"]
    return mask


def _match_column(series: pd.Series, value: Any) -> pd.Series:
    if isinstance(value, dict):
        if "in" in value:
            return series.isin(list(value["in"]))
        if "not_in" in value:
            return ~series.isin(list(value["not_in"])) & series.notna()
        raise SplitError(f"unknown filter operator in {value}")
    if isinstance(value, list):
        return series.isin(value)
    return series == value


def apply_filter(units: pd.DataFrame, spec: Any) -> pd.Series:
    """Boolean mask of `spec` over the unit table. See configs/splits.yaml."""
    if isinstance(spec, list):
        mask = pd.Series(False, index=units.index)
        for item in spec:
            mask |= apply_filter(units, item)
        return mask
    if not isinstance(spec, dict):
        raise SplitError(f"a filter must be a mapping or a list, got {spec!r}")
    mask = pd.Series(True, index=units.index)
    for column, value in spec.items():
        if column not in units.columns:
            raise SplitError(f"filter names an unknown column {column}")
        mask &= _match_column(units[column], value).fillna(False).astype(bool)
    return mask


# ---------------------------------------------------------------------------
# Folds
# ---------------------------------------------------------------------------

@dataclass
class InnerFold:
    index: int
    train_units: list[str]
    score_units: list[str]
    strata: dict[str, str] = field(default_factory=dict)


@dataclass
class Fold:
    split: str
    fold: str
    train_units: list[str]
    score_units: list[str]
    main_units: list[str]
    train_targets: list[str]
    inner_rule: str
    inner_folds: list[InnerFold]
    strata: dict[str, str]
    counts: dict[str, Any]

    @property
    def key(self) -> str:
        return f"{self.split}/{self.fold}"

    def manifest_entry(self) -> dict[str, Any]:
        return {
            "train_units": self.train_units,
            "score_units": self.score_units,
            "main_units": self.main_units,
            "train_targets": self.train_targets,
            "inner_rule": self.inner_rule,
            "inner_folds": [
                {"train_units": f.train_units, "score_units": f.score_units, "strata": f.strata}
                for f in self.inner_folds
            ],
            "strata": self.strata,
            "counts": self.counts,
        }


def training_targets(units: pd.DataFrame, train_ids: list[str], score_ids: list[str]) -> list[str]:
    """Nodes passed through by a training-side unit that are not the endpoint
    of a score-side unit (section 4.1, Q2)."""
    paths = units.set_index("unit_id")["path_json"]
    nodes: set[str] = set()
    for uid in train_ids:
        nodes.update(json.loads(paths[uid]))
    nodes.difference_update(score_ids)
    return sorted(nodes)


def training_transitions(transitions: pd.DataFrame, fold: Fold) -> pd.DataFrame:
    """Training transitions of a fold (section 3.2, last paragraph)."""
    targets = set(fold.train_targets)
    mask = (
        transitions["dst_labelled"]
        & ~transitions["dst_sealed"]
        & ~transitions["src_sealed"]
        & transitions["dst_node"].isin(targets)
    )
    return transitions[mask]


def _seen_in(train: pd.DataFrame, score: pd.DataFrame) -> pd.Series:
    """True for score units whose program is a training unit on another parent."""
    by_program: dict[str, set[str]] = {}
    for pj, parent in zip(train["program_json"], train["parent"]):
        by_program.setdefault(pj, set()).add(parent)
    return pd.Series(
        [any(p != parent for p in by_program.get(pj, ())) for pj, parent in zip(score["program_json"], score["parent"])],
        index=score.index,
        dtype=bool,
    )


def _strata(units: pd.DataFrame, ids: list[str], strata_spec: dict | None) -> dict[str, str]:
    if not strata_spec:
        return {}
    sub = units[units["unit_id"].isin(ids)]
    out: dict[str, str] = {}
    for name, spec in strata_spec.items():
        for uid in sub.loc[apply_filter(sub, spec), "unit_id"]:
            if uid in out:
                raise SplitError(f"unit {uid} falls in two strata")
            out[uid] = name
    return out


def inner_folds_by_parent(units: pd.DataFrame, train_ids: list[str]) -> list[InnerFold]:
    train = units[units["unit_id"].isin(train_ids)]
    parents = sorted(train["parent"].unique())
    perm = np.random.default_rng(INNER_SEED).permutation(len(parents))
    fold_of = {parents[int(i)]: int(pos % N_INNER_FOLDS) for pos, i in enumerate(perm)}
    folds = []
    for k in range(N_INNER_FOLDS):
        held = train[train["parent"].map(fold_of) == k]
        if len(held) == 0:
            continue
        kept = train[~train["unit_id"].isin(held["unit_id"])]
        folds.append(InnerFold(k, sorted(kept["unit_id"]), sorted(held["unit_id"])))
    return folds


def inner_folds_by_unit(units: pd.DataFrame, train_ids: list[str], strata_spec: dict | None) -> list[InnerFold]:
    """Section 4.6, new_programs: 5 folds over the training units themselves.

    Only `train` registry units enter the training side of these splits, so no
    inner fold holds a val unit. The seen and new strata of an inner score set
    are computed against the inner training set.
    """
    train = units[units["unit_id"].isin(train_ids)]
    if (train["split"] != "train").any():
        raise SplitError("unit-level inner folds need a training side of train units only")
    ids = sorted(train["unit_id"])
    perm = np.random.default_rng(INNER_SEED).permutation(len(ids))
    fold_of = {ids[int(i)]: int(pos % N_INNER_FOLDS) for pos, i in enumerate(perm)}
    folds = []
    for k in range(N_INNER_FOLDS):
        held_ids = [u for u in ids if fold_of[u] == k]
        if not held_ids:
            continue
        held = train[train["unit_id"].isin(held_ids)]
        kept = train[~train["unit_id"].isin(held_ids)]
        strata: dict[str, str] = {}
        if strata_spec:
            seen = _seen_in(kept, held)
            strata = {uid: ("seen" if s else "new") for uid, s in zip(held["unit_id"], seen)}
        folds.append(InnerFold(k, sorted(kept["unit_id"]), sorted(held_ids), strata))
    return folds


def inner_folds_by_seed(units: pd.DataFrame, train_ids: list[str]) -> list[InnerFold]:
    """Section 4.6, loso: one inner fold per training seed. Units without a seed
    (the non-Pythia parents) are in every inner training set."""
    train = units[units["unit_id"].isin(train_ids)]
    seeds = sorted(int(s) for s in train["seed"].dropna().unique())
    folds = []
    for k, seed in enumerate(seeds):
        # `seed` is a nullable integer column. A comparison with a missing value
        # is missing, so the mask is filled explicitly to keep seedless parents
        # in every inner training set.
        is_held = (train["seed"] == seed).fillna(False).astype(bool)
        held = train[is_held]
        kept = train[~is_held]
        folds.append(InnerFold(k, sorted(kept["unit_id"]), sorted(held["unit_id"])))
    return folds


def build_fold(units: pd.DataFrame, split: str, fold: str, spec: dict, inner_rule: str,
               strata_spec: dict | None = None, include_magnitude: bool = False) -> Fold:
    base = base_mask(units, include_magnitude)
    train_mask = base & apply_filter(units, spec["train"])
    score_mask = base & apply_filter(units, spec["score"])
    if (train_mask & score_mask).any():
        both = sorted(units.loc[train_mask & score_mask, "unit_id"])[:5]
        raise SplitError(f"{split}/{fold}: units on both sides, for example {both}")
    train_ids = sorted(units.loc[train_mask, "unit_id"])
    score_ids = sorted(units.loc[score_mask, "unit_id"])
    score = units[score_mask]
    main_ids = sorted(score.loc[~score["tag_cpt"], "unit_id"])
    targets = training_targets(units, train_ids, score_ids)
    strata = _strata(units, main_ids, strata_spec)

    if inner_rule == "parents":
        inner = inner_folds_by_parent(units, train_ids)
    elif inner_rule == "units":
        inner = inner_folds_by_unit(units, train_ids, strata_spec)
    elif inner_rule == "seeds":
        inner = inner_folds_by_seed(units, train_ids)
    else:
        raise SplitError(f"unknown inner fold rule {inner_rule}")

    main = score[~score["tag_cpt"]]
    set_sizes = main.groupby(["parent", "target_key"]).size()
    counts: dict[str, Any] = {
        "train_units": len(train_ids),
        "train_parents": int(units.loc[train_mask, "parent"].nunique()),
        "score_units": len(score_ids),
        "score_parents": int(score["parent"].nunique()),
        "cpt_units": int(score["tag_cpt"].sum()),
        "main_units": len(main_ids),
        "main_parents": int(main["parent"].nunique()),
        "main_parents_single_unit": int((main.groupby("parent").size() == 1).sum()),
        "train_targets": len(targets),
        "sets_ge3": int((set_sizes >= 3).sum()),
        "units_in_sets_ge3": int(set_sizes[set_sizes >= 3].sum()),
        "sets_size2": int((set_sizes == 2).sum()),
        "last_step_unavailable": int((~score["avail_last_step_measured"]).sum()),
        "inner_folds": len(inner),
    }
    if strata:
        by = pd.Series(strata)
        counts["strata"] = {name: int((by == name).sum()) for name in sorted(set(strata.values()))}
        counts["strata_parents"] = {
            name: int(main.loc[main["unit_id"].isin(by[by == name].index), "parent"].nunique())
            for name in sorted(set(strata.values()))
        }
    return Fold(split, fold, train_ids, score_ids, main_ids, targets, inner_rule, inner, strata, counts)


# ---------------------------------------------------------------------------
# All splits, manifest, report
# ---------------------------------------------------------------------------

def load_split_definitions(config: dict) -> dict:
    path = Path(config["splits"]["config"])
    with open(path) as f:
        defs = yaml.safe_load(f) or {}
    for key in ("splits", "folds"):
        defs.setdefault(key, {})
    defs.setdefault("sealed", {})
    return defs


def build_splits(config: dict, units: pd.DataFrame, include_sealed: bool = False) -> dict[str, dict[str, Fold]]:
    """Every development split and fold as Fold objects, keyed split then fold."""
    defs = load_split_definitions(config)
    mag = include_magnitude_units(config)
    out: dict[str, dict[str, Fold]] = {}
    for name, spec in defs["splits"].items():
        out[name] = {"all": build_fold(units, name, "all", spec, spec.get("inner", "parents"), spec.get("strata"), mag)}
    for name, block in defs["folds"].items():
        out[name] = {}
        for fold_name, spec in block["folds"].items():
            out[name][fold_name] = build_fold(units, name, fold_name, spec, block.get("inner", "parents"), block.get("strata"), mag)
    if include_sealed:
        for name, spec in defs["sealed"].items():
            out[name] = {"all": build_fold(units, name, "all", spec, spec.get("inner", "parents"), None, mag)}
    return out


def include_magnitude_units(config: dict) -> bool:
    return bool((config.get("splits") or {}).get("include_magnitude", False))


def manifest_from_folds(folds: dict[str, dict[str, Fold]]) -> dict[str, Any]:
    return {split: {fold: f.manifest_entry() for fold, f in sorted(by_fold.items())} for split, by_fold in sorted(folds.items())}


def manifest_hash(manifest: dict[str, Any]) -> str:
    """Section 4.7: SHA256 of the compact sorted JSON of the manifest."""
    return sha256_text(compact_json(manifest))


def check_folds(units: pd.DataFrame, folds: dict[str, dict[str, Fold]], include_magnitude: bool = False) -> list[str]:
    """Invariants of section 4 and the step 0b acceptance. Returns violations."""
    problems = []
    by_id = units.set_index("unit_id")
    for split, by_fold in folds.items():
        for fold_name, f in by_fold.items():
            key = f"{split}/{fold_name}"
            train, score = set(f.train_units), set(f.score_units)
            if train & score:
                problems.append(f"{key}: training and score sets overlap")
            if score & set(f.train_targets):
                problems.append(f"{key}: a score endpoint is a training target")
            for ids, side in ((train, "train"), (score, "score")):
                sub = by_id.loc[sorted(ids)]
                if sub["is_sealed"].any():
                    problems.append(f"{key}: sealed unit on the {side} side")
                if not sub["labelled"].all():
                    problems.append(f"{key}: unlabelled unit on the {side} side")
                if sub["tag_magnitude"].any() and not include_magnitude:
                    problems.append(f"{key}: magnitude unit on the {side} side")
            inner_score: set[str] = set()
            for inner in f.inner_folds:
                it, isc = set(inner.train_units), set(inner.score_units)
                if it & isc:
                    problems.append(f"{key}: inner fold {inner.index} overlaps itself")
                if not (it | isc) <= train:
                    problems.append(f"{key}: inner fold {inner.index} leaves the training side")
                if inner_score & isc:
                    problems.append(f"{key}: inner score sets overlap")
                inner_score |= isc
            if inner_score & score:
                problems.append(f"{key}: inner score units meet the outer score units")
            if f.inner_rule == "units":
                for inner in f.inner_folds:
                    if (by_id.loc[inner.train_units + inner.score_units, "split"] != "train").any():
                        problems.append(f"{key}: a val unit inside a unit-level inner fold")
            if f.inner_rule == "seeds":
                for inner in f.inner_folds:
                    if by_id.loc[inner.score_units, "seed"].isna().any():
                        problems.append(f"{key}: a parent without a seed in an inner score set")
    return problems


def compare_split_counts(folds: dict[str, dict[str, Fold]], expected: dict) -> list[dict[str, Any]]:
    """Expected keys: expected[split][fold][count name] -> value."""
    diffs = []
    for split, by_fold in expected.items():
        for fold_name, counts in by_fold.items():
            f = folds.get(split, {}).get(fold_name)
            for name, value in counts.items():
                got = None if f is None else f.counts.get(name)
                if isinstance(value, dict):
                    for sub, sub_value in value.items():
                        sub_got = None if got is None else got.get(sub)
                        if sub_got != sub_value:
                            diffs.append({"key": f"{split}/{fold_name}/{name}/{sub}", "expected": sub_value, "observed": sub_got})
                elif got != value:
                    diffs.append({"key": f"{split}/{fold_name}/{name}", "expected": value, "observed": got})
    return diffs


class SplitCountDriftError(RuntimeError):
    pass


def write_splits(config: dict, folds: dict[str, dict[str, Fold]], units: pd.DataFrame) -> dict[str, Any]:
    """Write results/data/splits.json (the manifest) and splits_report.json."""
    out_dir = results_root(config) / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = manifest_from_folds(folds)
    digest = manifest_hash(manifest)
    with open(out_dir / "splits.json", "w") as f:
        json.dump(manifest, f, sort_keys=True, separators=(",", ":"))
        f.write("\n")
    problems = check_folds(units, folds, include_magnitude_units(config))
    report: dict[str, Any] = {
        "written_utc": utc_now(),
        "splits_manifest_hash": digest,
        "splits_config": config["splits"]["config"],
        "counts": {split: {fold: f.counts for fold, f in by_fold.items()} for split, by_fold in folds.items()},
        "problems": problems,
    }
    expected = _load_expected_splits(config)
    if expected is not None:
        diffs = compare_split_counts(folds, expected)
        report["count_differences"] = diffs
    with open(out_dir / "splits_report.json", "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    return report


def _load_expected_splits(config: dict) -> dict | None:
    path = config["registry"].get("expected_counts")
    if not path or not Path(path).is_file():
        return None
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    return data.get("splits")


def read_manifest(config: dict) -> tuple[dict[str, Any], str]:
    path = results_root(config) / "data" / "splits.json"
    with open(path) as f:
        manifest = json.load(f)
    return manifest, manifest_hash(manifest)


def run_build_splits(config: dict) -> dict[str, Any]:
    """The `build-splits` command."""
    from .tableio import read_parquet

    t0 = time.time()
    units = read_parquet(results_root(config) / "data" / "unit_table.parquet")
    folds = build_splits(config, units)
    report = write_splits(config, folds, units)
    if report["problems"]:
        raise SplitError("split invariants violated:\n  " + "\n  ".join(report["problems"]))
    diffs = report.get("count_differences", [])
    if diffs and not config["registry"].get("allow_count_drift"):
        lines = "\n".join(f"  {d['key']}: expected {d['expected']}, observed {d['observed']}" for d in diffs)
        raise SplitCountDriftError(f"{len(diffs)} split count(s) differ from the spec:\n{lines}")
    append_timing(results_root(config) / "logs" / "timing.csv", "build_splits", time.time() - t0,
                  f"splits={len(folds)}")
    return report
