"""The Method interface (spec section 6) and the runner that fits a method on
one split and fold, computes the inner-fold residuals, predicts every mode and
writes the prediction file with its sidecar (section 7.2)."""

from __future__ import annotations

import importlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from ..config import config_hash, results_root
from ..predictions import (
    EFFECT_TARGETS, PredictionError, coverage_by_target_mode, conformal_adjust, finalize_frame, fit_view,
    predict_view, prediction_path, sidecar_path, truth_column, validate_frame, write_predictions,
)
from ..splits import read_manifest, training_targets
from ..tableio import read_parquet
from ..util import git_commit, package_versions, utc_now

log = logging.getLogger(__name__)


class MethodError(RuntimeError):
    pass


class Method:
    """Base class. Subclasses set the class attributes and implement fit and predict.

    The runner sets `inner_folds` before `fit` and `residuals` before `predict`.
    A method that selects hyperparameters with the inner folds may set `oof`
    (out-of-fold predictions on the training side) during `fit`; the runner then
    skips its own inner loop.
    """

    name: str = ""
    targets: list[str] = list(EFFECT_TARGETS)
    modes: list[str] = ["one_shot"]
    compute: str = "cpu"
    provides_oof: bool = False
    # Number of inner folds the runner uses for the residual percentiles; None
    # means all of them. Expensive methods may set it from their config.
    max_inner_folds: int | None = None

    def __init__(self, method_config: dict[str, Any] | None = None, variant: str = ""):
        self.method_config: dict[str, Any] = dict(method_config or {})
        self.variant = variant
        self.model_cards: pd.DataFrame | None = None  # parent-level architecture fields, set by the runner
        self.inner_folds: list[dict[str, list[str]]] = []
        self.residuals: dict[str, tuple[float, float]] = {}
        self.oof: pd.DataFrame | None = None
        self.selected_hyperparameters: dict[str, Any] = {}
        self.notes: dict[str, Any] = {}

    @property
    def full_name(self) -> str:
        return f"{self.name}:{self.variant}" if self.variant else self.name

    # -- to implement -----------------------------------------------------------

    def fit(self, train_units: pd.DataFrame, train_transitions: pd.DataFrame, config: dict, rng: np.random.Generator) -> None:
        raise NotImplementedError

    def predict(self, score_units: pd.DataFrame, transitions: pd.DataFrame, mode: str) -> pd.DataFrame:
        raise NotImplementedError

    # -- helpers for subclasses ------------------------------------------------------

    def fallback_interval(self, target: str, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`pred` plus the global residual percentiles, NaN when unknown."""
        q10, q90 = self.residuals.get(target, (float("nan"), float("nan")))
        pred = np.asarray(pred, dtype=float)
        return pred + q10, pred + q90


# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------

METHOD_MODULES: dict[str, str] = {
    "parent_copy": "forkcast_eval.methods.trivial:ParentCopy",
    "program_mean": "forkcast_eval.methods.trivial:ProgramMean",
    "action_mean": "forkcast_eval.methods.trivial:ActionMean",
    "lookup": "forkcast_eval.methods.trivial:Lookup",
    "gbdt": "forkcast_eval.methods.gbdt:GBDT",
    "scaling_law": "forkcast_eval.methods.scaling_law:ScalingLaw",
    "tabpfn": "forkcast_eval.methods.tabpfn_method:TabPFNMethod",
    "fewshot_llm": "forkcast_eval.methods.fewshot_llm:FewShotLLM",
    "latent_wm": "forkcast_eval.methods.latent_wm:LatentWorldModel",
    "forkcast": "forkcast_eval.methods.forkcast:ForkCast",
}


def parse_method_name(full: str) -> tuple[str, str]:
    base, _, variant = full.partition(":")
    return base, variant


def load_method_config(config: dict, base_name: str) -> dict[str, Any]:
    path = Path(config["repo_root"]) / "configs" / "methods" / f"{base_name}.yaml"
    if not path.is_file():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def make_method(config: dict, full_name: str) -> Method:
    base, variant = parse_method_name(full_name)
    if base not in METHOD_MODULES:
        raise MethodError(f"unknown method {base}; known: {', '.join(METHOD_MODULES)}")
    module_name, class_name = METHOD_MODULES[base].split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    method_config = load_method_config(config, base)
    method_config.update(config.get("methods", {}).get(base, {}) or {})
    return cls(method_config, variant)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _training_transitions(transitions: pd.DataFrame, units: pd.DataFrame, train_ids: list[str], score_ids: list[str]) -> pd.DataFrame:
    targets = set(training_targets(units, train_ids, score_ids))
    mask = transitions["dst_labelled"] & ~transitions["dst_sealed"] & ~transitions["src_sealed"] & transitions["dst_node"].isin(targets)
    return transitions[mask].reset_index(drop=True)


def _residual_percentiles(oof: pd.DataFrame) -> dict[str, tuple[float, float]]:
    out: dict[str, tuple[float, float]] = {}
    for target, g in oof.groupby("target", sort=True):
        r = (g["truth"] - g["pred"]).to_numpy(dtype=float)
        r = r[np.isfinite(r)]
        if r.size:
            out[target] = (float(np.percentile(r, 10, method="linear")), float(np.percentile(r, 90, method="linear")))
    return out


def _attach_truth_for(oof: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    by_id = units.set_index("unit_id")
    truth = np.full(len(oof), np.nan)
    for target, idx in oof.groupby("target", sort=False).indices.items():
        col = truth_column(target)
        if col in by_id.columns:
            truth[idx] = by_id.loc[oof["unit_id"].to_numpy()[idx], col].to_numpy(dtype=float)
    oof = oof.copy()
    oof["truth"] = truth
    return oof


def load_model_cards(config: dict) -> pd.DataFrame | None:
    path = results_root(config) / "data" / "model_cards.parquet"
    return read_parquet(path) if path.is_file() else None


def inner_oof(method_factory, config: dict, units: pd.DataFrame, transitions: pd.DataFrame,
              inner_folds: list[dict[str, list[str]]], targets: list[str], seed: int,
              model_cards: pd.DataFrame | None = None) -> pd.DataFrame:
    """Out-of-fold one-shot predictions on the training side (section 6, residual percentiles)."""
    frames = []
    for i, inner in enumerate(inner_folds):
        m = method_factory()
        m.model_cards = model_cards
        m.inner_folds = []
        train = fit_view(units, inner["train_units"])
        trans = _training_transitions(transitions, units, inner["train_units"], inner["score_units"])
        m.fit(train, trans, config, np.random.default_rng(seed + 1 + i))
        score, tview = predict_view(units, transitions, inner["score_units"], "one_shot")
        pred = m.predict(score, tview, "one_shot")
        pred = pred[pred["target"].isin(targets) & (pred["mode"] == "one_shot")]
        frames.append(pred[["unit_id", "target", "mode", "pred", "q10", "q90"]])
    if not frames:
        return pd.DataFrame(columns=["unit_id", "target", "mode", "pred", "q10", "q90", "truth"])
    oof = pd.concat(frames, ignore_index=True)
    return _attach_truth_for(oof, units)


def run_method(config: dict, full_name: str, split: str, fold: str, units: pd.DataFrame | None = None,
               transitions: pd.DataFrame | None = None, manifest: dict | None = None) -> dict[str, str]:
    """Fit, predict and write one prediction file. Returns the written paths."""
    started = utc_now()
    t0 = time.time()
    data_dir = results_root(config) / "data"
    units = read_parquet(data_dir / "unit_table.parquet") if units is None else units
    transitions = read_parquet(data_dir / "transition_table.parquet") if transitions is None else transitions
    if manifest is None:
        manifest, manifest_hash = read_manifest(config)
    else:
        from ..splits import manifest_hash as _mh

        manifest_hash = _mh(manifest)
    try:
        entry = manifest[split][fold]
    except KeyError as exc:
        raise MethodError(f"split {split} fold {fold} is not in the manifest") from exc

    seed = int(config["seed"])
    cards = load_model_cards(config)
    factory = lambda: make_method(config, full_name)  # noqa: E731
    method = factory()
    method.model_cards = cards
    # A method that stores artefacts (fine-tuned adapters) names them after the split and fold.
    method.split, method.fold = split, fold
    effect_targets = [t for t in method.targets if t in EFFECT_TARGETS]

    train_units = fit_view(units, entry["train_units"])
    train_transitions = _training_transitions(transitions, units, entry["train_units"], entry["score_units"])
    inner_folds = [{"train_units": f["train_units"], "score_units": f["score_units"]} for f in entry["inner_folds"]]

    oof = None
    if not method.provides_oof:
        folds_for_oof = inner_folds if method.max_inner_folds is None else inner_folds[: method.max_inner_folds]
        if len(folds_for_oof) < len(inner_folds):
            method.notes["residual_inner_folds_used"] = len(folds_for_oof)
        oof = inner_oof(factory, config, units, transitions, folds_for_oof, effect_targets, seed, cards)

    method.inner_folds = inner_folds
    method.fit(train_units, train_transitions, config, np.random.default_rng(seed))
    if method.provides_oof and method.oof is not None:
        oof = _attach_truth_for(method.oof, units)
    if oof is None:
        oof = pd.DataFrame(columns=["unit_id", "target", "mode", "pred", "q10", "q90", "truth"])
    method.residuals = _residual_percentiles(oof)
    missing = [t for t in effect_targets if t not in method.residuals]
    if missing:
        # No out-of-fold prediction was available for these targets, so rows that
        # need the global residual percentiles for their interval stay unavailable.
        method.notes["missing_residual_percentiles"] = missing

    frames = []
    for mode in method.modes:
        score, tview = predict_view(units, transitions, entry["score_units"], mode)
        frames.append(method.predict(score, tview, mode))
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    score_all, _ = predict_view(units, transitions, entry["score_units"], "one_shot")
    frame, widened = finalize_frame(raw, split, fold, method.full_name, score_all, list(method.targets), list(method.modes))
    validate_frame(frame, entry["score_units"])

    method_config = {"method": method.method_config, "variant": method.variant, "seed": seed,
                     "include_cpt": config.get("include_cpt", False)}
    build_report = {}
    report_path = data_dir / "build_report.json"
    if report_path.is_file():
        with open(report_path) as f:
            build_report = json.load(f)
    meta: dict[str, Any] = {
        "method": method.full_name,
        "split": split,
        "fold": fold,
        "config": method_config,
        "config_hash": config_hash({**{k: v for k, v in config.items() if k not in ("config_path", "repo_root", "results_root")}, "method_config": method_config}),
        "label_version": config["labels"]["version"],
        "registry_sha256": build_report.get("meta", {}).get("registry_sha256", {}),
        "splits_manifest_hash": manifest_hash,
        "unit_table_hash": build_report.get("meta", {}).get("unit_table_hash", ""),
        "git_commit": git_commit(config.get("repo_root")),
        "package_versions": package_versions(),
        "seed": seed,
        "started_utc": started,
        "finished_utc": utc_now(),
        "wall_seconds": round(time.time() - t0, 3),
        "compute": method.compute,
        "selected_hyperparameters": method.selected_hyperparameters,
        "residual_q10": {t: v[0] for t, v in method.residuals.items()},
        "residual_q90": {t: v[1] for t, v in method.residuals.items()},
        "widened": widened,
        "coverage": coverage_by_target_mode(frame),
        "n_train_units": int(len(train_units)),
        "n_train_transitions": int(len(train_transitions)),
        "n_score_units": int(len(entry["score_units"])),
        "notes": method.notes,
    }
    paths = write_predictions(config, frame, meta)
    trace = getattr(method, "rollout_trace", None)
    if trace:
        # Intermediate rollout states for the cumulative state error of T6. Not a
        # prediction file: step effects are never written to one (section 6).
        trace_path = Path(paths["csv"]).with_suffix(".rollout_trace.parquet")
        pd.DataFrame(trace).to_parquet(trace_path, index=False, engine="pyarrow")
        paths["rollout_trace"] = str(trace_path)

    if config.get("intervals", {}).get("conformal") and len(oof):
        adjusted, info = conformal_adjust(frame, oof)
        adjusted["method"] = method.full_name + ":conformal"
        validate_frame(adjusted, entry["score_units"])
        cmeta = dict(meta, method=method.full_name + ":conformal", **info)
        write_predictions(config, adjusted, cmeta)
    return paths


def run_method_all_folds(config: dict, full_name: str, split: str, folds: list[str] | None = None,
                         skip_existing: bool = False) -> list[dict[str, str]]:
    """Run every fold of a split. With `skip_existing`, a fold whose prediction
    file and sidecar already exist is left alone, which makes a long job restartable."""
    data_dir = results_root(config) / "data"
    units = read_parquet(data_dir / "unit_table.parquet")
    transitions = read_parquet(data_dir / "transition_table.parquet")
    manifest, _ = read_manifest(config)
    if split not in manifest:
        raise MethodError(f"split {split} is not in the manifest")
    out = []
    for fold in (folds or sorted(manifest[split])):
        csv = prediction_path(config, split, full_name, fold)
        if skip_existing and csv.is_file() and sidecar_path(config, split, full_name, fold).is_file():
            log.info("skip %s %s/%s (exists)", full_name, split, fold)
            out.append({"csv": str(csv), "skipped": "true"})
            continue
        log.info("fit-predict %s %s/%s", full_name, split, fold)
        out.append(run_method(config, full_name, split, fold, units, transitions, manifest))
    return out
