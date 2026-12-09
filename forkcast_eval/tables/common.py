"""Shared loading for the tables: prediction files of a split, truth, main
units, strata and the split noise floor. The table code never imports a method."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import noise as N
from ..config import results_root
from ..predictions import (
    PredictionError, attach_truth, method_from_dirname, read_predictions, read_sidecar, validate_frame,
)
from ..splits import read_manifest
from ..tableio import read_parquet

log = logging.getLogger(__name__)

FULL_COVERAGE_METHODS = ("parent_copy", "action_mean", "gbdt", "tabpfn", "latent_wm", "forkcast")
PARTIAL_COVERAGE_METHODS = ("program_mean", "lookup", "scaling_law", "fewshot_llm")

SPLIT_LABELS = {
    "heldout_seed": "Held-out seed",
    "loso": "Leave one seed out",
    "new_programs": "New programs",
    "new_programs_other": "New programs, other families",
    "heldout_stage": "Held-out stage",
    "heldout_stage_b": "Held-out stage, variant b",
    "heldout_size": "Held-out size",
    "new_family": "New family",
}


def is_full_coverage(method: str) -> bool:
    return method.split(":")[0] in FULL_COVERAGE_METHODS


@dataclass
class SplitData:
    split: str
    folds: dict[str, dict[str, Any]]
    units: pd.DataFrame
    transitions: pd.DataFrame | None
    tau: pd.DataFrame
    predictions: dict[str, dict[str, pd.DataFrame]] = field(default_factory=dict)  # method -> fold -> frame with truth
    sidecars: dict[str, dict[str, dict]] = field(default_factory=dict)

    @property
    def methods(self) -> list[str]:
        return sorted(self.predictions)

    def score_units(self, fold: str | None = None) -> list[str]:
        if fold is not None:
            return list(self.folds[fold]["score_units"])
        return sorted({u for f in self.folds.values() for u in f["score_units"]})

    def main_units(self, fold: str | None = None) -> list[str]:
        if fold is not None:
            return list(self.folds[fold]["main_units"])
        return sorted({u for f in self.folds.values() for u in f["main_units"]})

    def cpt_units(self) -> list[str]:
        main = set(self.main_units())
        return sorted(u for u in self.score_units() if u not in main)

    def score_parents(self) -> list[str]:
        ids = set(self.score_units())
        return sorted(self.units.loc[self.units["unit_id"].isin(ids), "parent"].unique())

    def strata(self, fold: str = "all") -> dict[str, str]:
        return dict(self.folds[fold].get("strata", {})) if fold in self.folds else {}

    def frame(self, method: str, target: str, mode: str, unit_ids: list[str] | None = None) -> pd.DataFrame:
        """Rows of a method over all folds for one target and mode, with truth."""
        parts = []
        for fold, df in self.predictions[method].items():
            sub = df[(df["target"] == target) & (df["mode"] == mode)]
            parts.append(sub)
        out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if unit_ids is not None and len(out):
            out = out[out["unit_id"].isin(set(unit_ids))]
        return out.reset_index(drop=True)

    def has(self, method: str, target: str, mode: str) -> bool:
        if method not in self.predictions:
            return False
        for df in self.predictions[method].values():
            if ((df["target"] == target) & (df["mode"] == mode)).any():
                return True
        return False

    def tau_tie(self, text_set: str = "c4") -> dict[str, float]:
        sub = self.tau[self.tau["text_set"] == text_set]
        return dict(zip(sub["parent"], sub["tau_tie"]))

    def noise_floor(self, parents: list[str], text_set: str = "c4") -> dict[str, float]:
        return N.split_noise_floor(self.tau, parents, text_set)

    def config_hash(self, method: str) -> str:
        hashes = {m.get("config_hash", "") for m in self.sidecars.get(method, {}).values()}
        return sorted(hashes)[0] if len(hashes) == 1 else "|".join(sorted(hashes))


def load_split(config: dict, split: str, with_transitions: bool = False, methods: list[str] | None = None) -> SplitData:
    data_dir = results_root(config) / "data"
    units = read_parquet(data_dir / "unit_table.parquet")
    transitions = read_parquet(data_dir / "transition_table.parquet") if with_transitions else None
    manifest, _ = read_manifest(config)
    if split not in manifest:
        raise KeyError(f"split {split} is not in the manifest")
    tau = N.read_tau_tie(config)
    data = SplitData(split=split, folds=manifest[split], units=units, transitions=transitions, tau=tau)
    pred_dir = results_root(config) / "predictions" / split
    if not pred_dir.is_dir():
        return data
    for method_dir in sorted(p for p in pred_dir.iterdir() if p.is_dir()):
        method = method_from_dirname(method_dir.name)
        if methods is not None and method not in methods:
            continue
        for csv in sorted(method_dir.glob("*.csv")):
            fold = csv.stem
            if fold not in manifest[split]:
                log.warning("prediction file %s names an unknown fold, skipped", csv)
                continue
            frame = read_predictions(csv)
            try:
                validate_frame(frame, manifest[split][fold]["score_units"])
            except PredictionError as exc:
                raise PredictionError(f"{csv}: {exc}") from exc
            data.predictions.setdefault(method, {})[fold] = attach_truth(frame, units)
            meta_path = csv.with_suffix(".meta.json")
            data.sidecars.setdefault(method, {})[fold] = read_sidecar(meta_path) if meta_path.is_file() else {}
    return data


def coverage_text(n_available: int, n_total: int) -> str:
    return f"{n_available:,} of {n_total:,}"


def unit_attributes(units: pd.DataFrame, unit_ids: list[str]) -> pd.DataFrame:
    return units[units["unit_id"].isin(set(unit_ids))].set_index("unit_id")


def write_per_parent(config: dict, name: str, rows: list[dict[str, Any]]) -> Path:
    """The per-parent CSV that accompanies a table (sections 4.3 note and 8.1)."""
    out_dir = results_root(config) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.per_parent.csv"
    df = pd.DataFrame(rows)
    df = df.sort_values(list(df.columns[:4]), kind="mergesort") if len(df) else df
    df.to_csv(path, index=False, lineterminator="\n")
    return path
