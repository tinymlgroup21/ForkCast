"""The tabular feature vector (spec section 3.3).

`unit_features` builds one-shot features from the root of each unit and all
program slots. `transition_features` builds one-step features from the source
of each edge and slot 1 only. Both return a float matrix and the column names.
NaN appears only in the measured groups: source quality, source state, history.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from . import history as H
from .loader import STATE_FIELDS, TASKS, TEXT_SET_NAMES

MODEL_FAMILIES: tuple[str, ...] = ("gpt_neox", "llama", "qwen3")
MLP_TYPES: tuple[str, ...] = ("gelu-plain", "silu-gated")
OPS: tuple[str, ...] = ("prune", "quant", "train")
METHOD_NAMES: tuple[str, ...] = ("wanda", "sparsegpt", "magnitude", "rtn", "gptq", "awq", "ft", "lora", "cpt")
N_SLOTS = 4

MODEL_CARD_COLUMNS: list[str] = ["parent", "model_family", "params_exact", "layers", "width", "heads", "kv_heads", "mlp_type", "vocab", "linear_attn_layers"]

MODEL_COLS: list[str] = (
    ["log10_params_exact", "layers", "width", "heads", "kv_heads", "vocab", "kv_ratio"]
    + [f"model_family={f}" for f in MODEL_FAMILIES]
    + [f"mlp_type={m}" for m in MLP_TYPES]
)
QUALITY_COLS: list[str] = [f"src.nll_{t}" for t in TEXT_SET_NAMES] + [f"src.acc_{task}" for task in TASKS]
STATE_COLS: list[str] = [f"src.{f}" for f in STATE_FIELDS]
COMPRESSION_COLS: list[str] = ["cur_sparsity_num", "cur_is_nm", "cur_bits"]


def slot_identity_cols(j: int) -> list[str]:
    return [f"a{j}.op={op}" for op in OPS] + [f"a{j}.method={m}" for m in METHOD_NAMES] + [f"a{j}.present"]


def slot_setting_cols(j: int) -> list[str]:
    return [f"a{j}.{x}" for x in ("sparsity_num", "is_nm", "bits", "budget", "rank", "r", "lr_peak")]


SLOT_COLS: list[str] = [c for j in range(1, N_SLOTS + 1) for c in slot_identity_cols(j)] + [c for j in range(1, N_SLOTS + 1) for c in slot_setting_cols(j)]
SUMMARY_COLS: list[str] = ["n_actions", "n_prune", "n_quant", "n_train", "final_sparsity_num", "final_is_nm", "final_bits", "total_budget"]
HISTORY_COLS: list[str] = [
    "h.log10_tokens_seen", "h.stage_frac", "h.log10_current_lr", "h.log10_eta0", "h.steps_since_parent",
    "h.log10_tokens_since_parent_plus1", "h.lr_integral_since_parent", "h.has_mask", "h.has_quant",
]
REDUCED_KEEP: set[str] = {"log10_params_exact", "cur_sparsity_num", "cur_is_nm", "cur_bits", "src.nll_c4"} | set(SLOT_COLS) | set(SUMMARY_COLS)
MEASURED_COLS: set[str] = set(QUALITY_COLS) | set(STATE_COLS) | set(HISTORY_COLS)
GROUPS: dict[str, list[str]] = {
    "model": MODEL_COLS, "quality": QUALITY_COLS, "state": STATE_COLS, "compression": COMPRESSION_COLS,
    "slots": SLOT_COLS, "summary": SUMMARY_COLS, "history": HISTORY_COLS,
}


def feature_names(history_mode: str = "without", state_mode: str = "full") -> list[str]:
    cols = MODEL_COLS + QUALITY_COLS + STATE_COLS + COMPRESSION_COLS + SLOT_COLS + SUMMARY_COLS
    if history_mode == "with":
        cols = cols + HISTORY_COLS
    if state_mode == "reduced":
        keep = REDUCED_KEEP | (set(HISTORY_COLS) if history_mode == "with" else set())
        cols = [c for c in cols if c in keep]
    elif state_mode != "full":
        raise ValueError(f"unknown state_mode {state_mode}")
    return cols


def _log10(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    ok = np.isfinite(values) & (values > 0)
    out[ok] = np.log10(values[ok])
    return out


def _slot_block(actions: list[list[dict]], eta0: np.ndarray, n_slots: int) -> dict[str, np.ndarray]:
    n = len(actions)
    cols: dict[str, np.ndarray] = {}
    for j in range(1, n_slots + 1):
        for c in slot_identity_cols(j) + slot_setting_cols(j):
            cols[c] = np.zeros(n)
    for i, program in enumerate(actions):
        for j, action in enumerate(program[:n_slots], start=1):
            op = action.get("op", "")
            method = action.get("kind") if op == "train" else action.get("method")
            if op in OPS:
                cols[f"a{j}.op={op}"][i] = 1.0
            if method in METHOD_NAMES:
                cols[f"a{j}.method={method}"][i] = 1.0
            cols[f"a{j}.present"][i] = 1.0
            if "sparsity" in action:
                cols[f"a{j}.sparsity_num"][i] = H.sparsity_num(action["sparsity"])
                cols[f"a{j}.is_nm"][i] = float(H.is_nm(action["sparsity"]))
            if "bits" in action:
                cols[f"a{j}.bits"][i] = float(action["bits"])
            if "budget" in action:
                cols[f"a{j}.budget"][i] = float(action["budget"])
            if "rank" in action:
                cols[f"a{j}.rank"][i] = float(action["rank"])
            if "r" in action:
                cols[f"a{j}.r"][i] = float(action["r"])
            if op == "train":
                e = eta0[i]
                cols[f"a{j}.lr_peak"][i] = H.action_lr(action, e) if math.isfinite(e) else 0.0
    return cols


def _summary_block(actions: list[list[dict]], final_prefix: list[list[dict]] | None = None) -> dict[str, np.ndarray]:
    """Program summary. `final_prefix`, when given, is the program that defines the
    state after the last action (the whole prefix for one-step features), while
    the counts and the budget describe `actions` alone."""
    n = len(actions)
    cols = {c: np.zeros(n) for c in SUMMARY_COLS}
    for i, program in enumerate(actions):
        cols["n_actions"][i] = len(program)
        cols["n_prune"][i] = sum(a.get("op") == "prune" for a in program)
        cols["n_quant"][i] = sum(a.get("op") == "quant" for a in program)
        cols["n_train"][i] = sum(a.get("op") == "train" for a in program)
        hist = H.program_history(final_prefix[i] if final_prefix is not None else program, float("nan"))
        cols["final_sparsity_num"][i] = H.sparsity_num(hist["h.cur_sparsity"]) if hist["h.cur_sparsity"] != "0" else 0.0
        cols["final_is_nm"][i] = float(hist["h.cur_sparsity"] == "2:4")
        cols["final_bits"][i] = float(hist["h.cur_bits"])
        cols["total_budget"][i] = sum(float(a.get("budget", 0.0)) for a in program if a.get("op") == "train")
    return cols


def _model_block(cards: pd.DataFrame) -> dict[str, np.ndarray]:
    params = cards["params_exact"].to_numpy(dtype=float)
    heads = cards["heads"].to_numpy(dtype=float)
    kv = cards["kv_heads"].to_numpy(dtype=float)
    cols = {
        "log10_params_exact": _log10(params),
        "layers": cards["layers"].to_numpy(dtype=float),
        "width": cards["width"].to_numpy(dtype=float),
        "heads": heads,
        "kv_heads": kv,
        "vocab": cards["vocab"].to_numpy(dtype=float),
        "kv_ratio": np.where(heads > 0, kv / np.where(heads > 0, heads, 1.0), np.nan),
    }
    for f in MODEL_FAMILIES:
        cols[f"model_family={f}"] = (cards["model_family"].to_numpy() == f).astype(float)
    for m in MLP_TYPES:
        cols[f"mlp_type={m}"] = (cards["mlp_type"].to_numpy() == m).astype(float)
    return cols


def _history_block(frame: pd.DataFrame, stage_frac: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "h.log10_tokens_seen": _log10(frame["h.tokens_seen"].to_numpy(dtype=float)),
        "h.stage_frac": stage_frac,
        "h.log10_current_lr": _log10(frame["h.current_lr"].to_numpy(dtype=float)),
        "h.log10_eta0": _log10(frame["h.eta0"].to_numpy(dtype=float)),
        "h.steps_since_parent": frame["h.steps_since_parent"].to_numpy(dtype=float),
        "h.log10_tokens_since_parent_plus1": np.log10(1.0 + frame["h.tokens_since_parent"].to_numpy(dtype=float)),
        "h.lr_integral_since_parent": frame["h.lr_integral_since_parent"].to_numpy(dtype=float),
        "h.has_mask": frame["h.has_mask"].to_numpy(dtype=float),
        "h.has_quant": frame["h.has_quant"].to_numpy(dtype=float),
    }


def _assemble(cols: dict[str, np.ndarray], history_mode: str, state_mode: str) -> tuple[np.ndarray, list[str]]:
    names = feature_names(history_mode, state_mode)
    X = np.column_stack([np.asarray(cols[c], dtype=float) for c in names]) if names else np.zeros((0, 0))
    return X, names


def _cards_for(parents: pd.Series, model_cards: pd.DataFrame) -> pd.DataFrame:
    cards = model_cards.set_index("parent")
    missing = sorted(set(parents) - set(cards.index))
    if missing:
        raise KeyError(f"no model card for parents {missing[:3]}")
    return cards.loc[parents.to_numpy()].reset_index()


def unit_features(units: pd.DataFrame, model_cards: pd.DataFrame, history_mode: str = "without",
                  state_mode: str = "full") -> tuple[np.ndarray, list[str]]:
    """One-shot features: root state and quality, slots 1 to n, whole-program summary."""
    n = len(units)
    cards = _cards_for(units["parent"], model_cards)
    cols = _model_block(cards)
    for t in TEXT_SET_NAMES:
        cols[f"src.nll_{t}"] = units[f"y0_{t}"].to_numpy(dtype=float)
    for task in TASKS:
        cols[f"src.acc_{task}"] = units[f"acc0_{task}"].to_numpy(dtype=float)
    for f in STATE_FIELDS:
        cols[f"src.{f}"] = units[f"s0.{f}"].to_numpy(dtype=float)
    cols["cur_sparsity_num"] = np.zeros(n)
    cols["cur_is_nm"] = np.zeros(n)
    cols["cur_bits"] = np.full(n, 16.0)
    actions = [json.loads(pj) for pj in units["program_json"]]
    eta0 = units["h.eta0"].to_numpy(dtype=float)
    cols.update(_slot_block(actions, eta0, N_SLOTS))
    cols.update(_summary_block(actions))
    cols.update(_history_block(units, units["stage_frac"].to_numpy(dtype=float)))
    return _assemble(cols, history_mode, state_mode)


def transition_features(trans: pd.DataFrame, model_cards: pd.DataFrame, history_mode: str = "without",
                        state_mode: str = "full") -> tuple[np.ndarray, list[str]]:
    """One-step features: source state and quality, slot 1 only, single-action summary.

    The source compression is the state before this edge, derived from the prefix
    without its last action. The history columns are those of the row, which the
    transition table records at the destination.
    """
    n = len(trans)
    cards = _cards_for(trans["parent"], model_cards)
    cols = _model_block(cards)
    for t in TEXT_SET_NAMES:
        cols[f"src.nll_{t}"] = trans[f"src.nll_{t}"].to_numpy(dtype=float)
    for task in TASKS:
        cols[f"src.acc_{task}"] = trans[f"src.acc_{task}"].to_numpy(dtype=float)
    for f in STATE_FIELDS:
        cols[f"src.{f}"] = trans[f"src.{f}"].to_numpy(dtype=float)
    prefixes = [json.loads(pj) for pj in trans["prefix_json"]]
    cur_s = np.zeros(n)
    cur_nm = np.zeros(n)
    cur_bits = np.full(n, 16.0)
    for i, prefix in enumerate(prefixes):
        before = H.program_history(prefix[:-1], float("nan"))
        cur_s[i] = H.sparsity_num(before["h.cur_sparsity"]) if before["h.cur_sparsity"] != "0" else 0.0
        cur_nm[i] = float(before["h.cur_sparsity"] == "2:4")
        cur_bits[i] = float(before["h.cur_bits"])
    cols["cur_sparsity_num"], cols["cur_is_nm"], cols["cur_bits"] = cur_s, cur_nm, cur_bits
    actions = [[json.loads(a)] for a in trans["action_json"]]
    eta0 = trans["h.eta0"].to_numpy(dtype=float)
    cols.update(_slot_block(actions, eta0, N_SLOTS))
    cols.update(_summary_block(actions, final_prefix=prefixes))
    cols.update(_history_block(trans, trans["stage_frac"].to_numpy(dtype=float)))
    return _assemble(cols, history_mode, state_mode)


def variant_modes(variant: str) -> tuple[str, str]:
    """Map a method variant suffix such as `reduced:with_history` to (state_mode, history_mode)."""
    parts = [p for p in variant.split(":") if p]
    state_mode = "reduced" if "reduced" in parts else "full"
    history_mode = "with" if "with_history" in parts else "without"
    unknown = [p for p in parts if p not in ("reduced", "with_history")]
    if unknown:
        raise ValueError(f"unknown variant parts {unknown}")
    return state_mode, history_mode
