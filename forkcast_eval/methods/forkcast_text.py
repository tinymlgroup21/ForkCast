"""Text encoding of the ForkCast method: the state record, the action text, the
change record, the prompt and the strict parser (build prompt section 2), and the
Program block and prompt of the one-shot variants (one-shot build prompt section 2).

Numbers have 4 significant digits in the state record and three decimals with a
sign in the change record, which is the target format of the team's predictor.
Missing values are the word `unavailable`. Field names are the keys of
labels.json and the unit-table columns.

The functions `words`, `METHOD_TEXT`, the signed three-decimal number format and
`until_stop` are copied from code/wm/predictor.py (the team's working copy,
replaced on every update) so that the prompts an adapter was trained with do not
change under it. tests/test_forkcast.py checks the copies against that module.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import history as H
from ..loader import STATE_FIELDS, TASKS, TEXT_SET_NAMES

# ---------------------------------------------------------------------------
# Copied from code/wm/predictor.py
# ---------------------------------------------------------------------------

# code/wm/predictor.py METHOD_TEXT: one sentence per compression method.
METHOD_TEXT: dict[str, str] = {
    "wanda": "Wanda prunes the weights with the smallest product of magnitude and input-activation norm within each output row.",
    "sparsegpt": "SparseGPT prunes by an approximate second-order criterion and updates each row's remaining weights to compensate.",
    "magnitude": "Magnitude pruning removes the weights with the smallest absolute value in each weight matrix.",
    "rtn": "RTN rounds each group of 128 weights to the nearest of 2^bits evenly spaced levels between the group's min and max.",
    "gptq": "GPTQ quantizes the columns one at a time and updates the columns not yet quantized to compensate, using second-order "
            "statistics of the inputs on calibration data.",
    "awq": "AWQ scales each input channel by a power of its mean activation magnitude and clips the weights, both chosen per layer "
           "on calibration data, before round-to-nearest group quantization, so the salient channels lose less precision.",
    "hqq": "HQQ (half-quadratic quantization) rounds each group of 128 weights to 2^bits evenly spaced levels from the group's "
           "min-max range, with the zero point fitted without calibration data by a half-quadratic solver that minimizes an "
           "outlier-robust lp (p < 1) norm of the weight error.",
    "nf4": "NF4 (4-bit NormalFloat, from QLoRA) scales each block of 64 weights by its largest absolute value and rounds each "
           "weight to the nearest of 16 fixed levels placed at quantiles of a standard normal distribution, without calibration data.",
    "ria": "RIA prunes the weights with the lowest relative importance, the weight's magnitude divided by the summed magnitudes of "
           "its input channel plus that divided by the summed magnitudes of its output channel, times the square root of the "
           "input channel's activation norm on calibration data, compared within each weight matrix.",
}


def words(a: dict) -> str:
    """code/wm/predictor.py words(): one action in words."""
    if a["op"] == "prune":
        s = "2:4 semi-structured" if a["sparsity"] == "2:4" else f"{int(a['sparsity'] * 100)}% unstructured"
        return f"prune with {a['method']} to {s}"
    if a["op"] == "quant":
        unit = "block 64" if a["method"] == "nf4" else "group 128"
        return f"quantize weights with {a['method']} to {a['bits']}-bit, {unit}" + (", act-order" if a.get("act_order") else "")
    if a["kind"] == "lora":
        return f"recover with LoRA rank {a['rank']} for {a['budget']} B"
    if a["kind"] == "cpt":
        return f"continue pretraining for {a['budget']} B"
    return f"recover with full fine-tuning at r={a['r']} for {a['budget']} B"


def signed(x: float) -> str:
    """code/wm/predictor.py target(): a signed number with three decimals."""
    return f"{x:+.3f}"


def until_stop(ids: list[int], stop: list[int] | set[int]) -> list[int]:
    """code/wm/predictor.py until_stop(): the generated ids up to the first stop id."""
    k = next((i for i, t in enumerate(ids) if t in stop), len(ids))
    return ids[:k]


# ---------------------------------------------------------------------------
# Field lists
# ---------------------------------------------------------------------------

UNAVAILABLE = "unavailable"
CARD_FIELDS: tuple[str, ...] = ("family", "params", "layers", "width", "heads", "kv_heads", "mlp_type", "vocab")
HISTORY_FIELDS: tuple[str, ...] = ("stage_frac", "tokens_seen", "current_lr", "eta0")
NLL_FIELDS: tuple[str, ...] = tuple(f"nll_{t}" for t in TEXT_SET_NAMES)
ACC_FIELDS: tuple[str, ...] = tuple(f"acc_{task}" for task in TASKS)
SPARSITY_FIELDS: tuple[str, ...] = tuple(f for f in STATE_FIELDS if ".sparsity." in f)
PREDICTED_STATE_FIELDS: tuple[str, ...] = tuple(f for f in STATE_FIELDS if f not in SPARSITY_FIELDS)
# The change record of the full method: 4 NLL, 6 accuracies, 8 global and 64 block fields.
FULL_CHANGE_FIELDS: tuple[str, ...] = NLL_FIELDS + ACC_FIELDS + PREDICTED_STATE_FIELDS
# The change record of the `effects` variant: the team's stepwise arm.
EFFECT_CHANGE_FIELDS: tuple[str, ...] = NLL_FIELDS
assert len(FULL_CHANGE_FIELDS) == 82 and len(PREDICTED_STATE_FIELDS) == 72

SYSTEM = ("You are a world model of LLM compression. Given a checkpoint state and one action, write the change of every "
          "field after the action. Positive means the value goes up. Answer with the Change block only.")
# The one-shot variants (one-shot build prompt section 2.4). SYSTEM stays as it is,
# because the stepwise adapters were trained with it.
SYSTEM_ONESHOT = ("You are a world model of LLM compression. Given a checkpoint state and a program of actions, write the change "
                  "of every field after the whole program. Positive means the value goes up. Answer with the Change block only.")

_LINE = re.compile(r"^([A-Za-z0-9_.]+)=([+-]?\d+\.\d+|unavailable)$")


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

def _is_missing(x: Any) -> bool:
    if x is None:
        return True
    if isinstance(x, str):
        return x == "" or x == UNAVAILABLE
    try:
        return bool(pd.isna(x))
    except (TypeError, ValueError):
        return False


def sig4(x: Any) -> str:
    """A state-record value: 4 significant digits, `unavailable` for a missing value."""
    if _is_missing(x):
        return UNAVAILABLE
    return f"{float(x):.4g}"


def card_value(x: Any) -> str:
    """A model-card value: an integer as digits, a string as is, a missing value as `unavailable`."""
    if _is_missing(x):
        return UNAVAILABLE
    if isinstance(x, str):
        return x
    f = float(x)
    if f.is_integer():
        return str(int(f))
    return f"{f:.4g}"


def change_value(x: Any) -> str:
    """A change-record value: signed, three decimals, `unavailable` for a missing value."""
    if _is_missing(x):
        return UNAVAILABLE
    f = float(x)
    if not math.isfinite(f):
        return UNAVAILABLE
    return signed(f)


def log10_or_missing(x: Any) -> float:
    if _is_missing(x):
        return float("nan")
    f = float(x)
    return math.log10(f) if f > 0 else float("nan")


# ---------------------------------------------------------------------------
# The record: the state of a checkpoint before an action
# ---------------------------------------------------------------------------

def compression_of(prefix: list[dict]) -> dict[str, Any]:
    """`sparsity`, `pattern` and `bits` after the actions of `prefix` (section 2.1)."""
    hist = H.program_history(prefix, float("nan"))
    label = hist["h.cur_sparsity"]
    if label == "0":
        return {"sparsity": 0.0, "pattern": "none", "bits": int(hist["h.cur_bits"])}
    return {"sparsity": H.sparsity_num(label), "pattern": "2:4" if label == "2:4" else "unstructured", "bits": int(hist["h.cur_bits"])}


def record_from_root(unit: pd.Series, card: dict[str, Any]) -> dict[str, Any]:
    """The record of a unit's root from the score or fit view (root columns only)."""
    return {
        "card": dict(card),
        "prefix": [],
        "nll": {f"nll_{t}": float(unit[f"y0_{t}"]) for t in TEXT_SET_NAMES},
        "acc": {f"acc_{task}": float(unit[f"acc0_{task}"]) for task in TASKS},
        "state": {f: float(unit[f"s0.{f}"]) for f in STATE_FIELDS},
        "stage": unit.get("stage"),
        "history": {"stage_frac": unit.get("stage_frac", float("nan")), "tokens_seen": unit.get("h.tokens_seen", float("nan")),
                    "current_lr": unit.get("h.current_lr", float("nan")), "eta0": unit.get("h.eta0", float("nan"))},
    }


def record_from_source(edge: pd.Series, card: dict[str, Any], prefix_before: list[dict], acc: dict[str, float] | None = None) -> dict[str, Any]:
    """The record of a transition's source node (`src.*` columns of the transition view).
    `acc` replaces the source accuracies: the record shows the last measured
    accuracies, which are the root's for every internal node."""
    return {
        "card": dict(card),
        "prefix": list(prefix_before),
        "nll": {f"nll_{t}": float(edge[f"src.nll_{t}"]) for t in TEXT_SET_NAMES},
        "acc": dict(acc) if acc is not None else {f"acc_{task}": float(edge[f"src.acc_{task}"]) for task in TASKS},
        "state": {f: float(edge[f"src.{f}"]) for f in STATE_FIELDS},
        "stage": edge.get("stage"),
        "history": {"stage_frac": edge.get("stage_frac", float("nan")), "tokens_seen": edge.get("h.tokens_seen", float("nan")),
                    "current_lr": edge.get("h.current_lr", float("nan")), "eta0": edge.get("h.eta0", float("nan"))},
    }


def state_record(record: dict[str, Any], history_mode: str = "without") -> str:
    """Section 2.1. Blocks separated by one blank line, every line ending with a newline."""
    blocks: list[list[str]] = []
    card = record["card"]
    blocks.append(["Model card"] + [f"{k}: {card_value(card.get(k))}" for k in CARD_FIELDS])
    if history_mode == "with":
        h = record.get("history") or {}
        blocks.append(["History", f"stage_frac: {sig4(h.get('stage_frac'))}", f"tokens_seen: {sig4(log10_or_missing(h.get('tokens_seen')))}",
                       f"current_lr: {sig4(log10_or_missing(h.get('current_lr')))}", f"eta0: {sig4(log10_or_missing(h.get('eta0')))}"])
    comp = compression_of(record["prefix"])
    blocks.append(["Current compression", f"sparsity: {comp['sparsity']:g}", f"pattern: {comp['pattern']}", f"bits: {comp['bits']}"])
    quality = ["Quality"] + [f"{k}: {sig4(record['nll'].get(k))}" for k in NLL_FIELDS] + [f"{k}: {sig4(record['acc'].get(k))}" for k in ACC_FIELDS]
    blocks.append(quality)
    blocks.append(["State"] + [f"{f}: {sig4(record['state'].get(f))}" for f in STATE_FIELDS])
    return "\n".join("\n".join(lines) + "\n" for lines in blocks)


def action_text(action: dict) -> str:
    """Section 2.2: `words()` of the team's predictor, then the method sentence."""
    lines = ["Action", words(action)]
    if action.get("op") in ("prune", "quant"):
        method = action.get("method")
        if method not in METHOD_TEXT:
            raise KeyError(f"no method sentence for {method!r}")
        lines.append("Methods: " + METHOD_TEXT[method])
    return "\n".join(lines) + "\n"


def program_text(actions: list[dict]) -> str:
    """One-shot build prompt section 2.2: the Program block. Each step is the body of
    the stepwise `action_text` (its lines after the `Action` header) with `Step k: `
    before the first line, so a one-action program reads as the stepwise action text
    with `Program` in place of `Action` and the step number added."""
    if not actions:
        raise ValueError("a program has at least one action")
    lines = ["Program"]
    for k, action in enumerate(actions, start=1):
        body = action_text(action).rstrip("\n").split("\n")[1:]
        lines.append(f"Step {k}: {body[0]}")
        lines.extend(body[1:])
    return "\n".join(lines) + "\n"


def change_record(changes: dict[str, Any], fields: tuple[str, ...]) -> str:
    """Section 2.3: one line per field in the fixed order, no trailing newline (the
    end token follows it in training)."""
    return "\n".join(f"{f}={change_value(changes.get(f))}" for f in fields)


def prompt_text(record: dict[str, Any], action: dict, history_mode: str = "without") -> str:
    """Section 2.4. The model continues after `Change`."""
    return f"System: {SYSTEM}\n\n{state_record(record, history_mode)}\n{action_text(action)}\nChange\n"


def oneshot_prompt_text(record: dict[str, Any], program: list[dict]) -> str:
    """One-shot build prompt section 2.4: the root record and the whole program. No
    History block (O2)."""
    return f"System: {SYSTEM_ONESHOT}\n\n{state_record(record, 'without')}\n{program_text(program)}\nChange\n"


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def parse_change(text: str, fields: tuple[str, ...], strict: bool = True) -> dict[str, float | None] | None:
    """Parse a change record. A value is a float, or None for `unavailable`.

    Strict: every non-empty line is `name=value`, every name is in `fields`, no
    name repeats and no field is missing, else None. Not strict: the well-formed
    lines whose name is in `fields` (first occurrence), for the per-field count
    rule of the build prompt (F5).
    """
    allowed = set(fields)
    out: dict[str, float | None] = {}
    for raw in text.strip().split("\n"):
        line = raw.strip()
        if not line:
            if strict:
                return None
            continue
        m = _LINE.match(line)
        if m is None or m.group(1) not in allowed or m.group(1) in out:
            if strict:
                return None
            continue
        name, value = m.group(1), m.group(2)
        out[name] = None if value == UNAVAILABLE else float(value)
    if strict and set(out) != allowed:
        return None
    return out


def summarize_samples(parsed: list[dict[str, float | None]], fields: tuple[str, ...], min_samples: int) -> dict[str, dict[str, float]]:
    """Per field: the median and the 10th and 90th percentiles of the numeric
    samples, or NaN when fewer than `min_samples` are numeric (F5)."""
    out: dict[str, dict[str, float]] = {}
    for f in fields:
        values = np.array([p[f] for p in parsed if p.get(f) is not None], dtype=float)
        if values.size < min_samples:
            out[f] = {"median": float("nan"), "q10": float("nan"), "q90": float("nan"), "n": int(values.size)}
        else:
            out[f] = {"median": float(np.median(values)), "q10": float(np.percentile(values, 10, method="linear")),
                      "q90": float(np.percentile(values, 90, method="linear")), "n": int(values.size)}
    return out


# ---------------------------------------------------------------------------
# The team's text format, for adapters trained with code/wm/predictor.py
# ---------------------------------------------------------------------------

# (team short name, team split key, field of this evaluation), in the team's order.
TEAM_TARGETS: tuple[tuple[str, str, str], ...] = (
    ("c4", "heldout_c4", "nll_c4"), ("fwe", "heldout_fwe", "nll_fwe"), ("wiki", "wikitext_val", "nll_wikitext"), ("w26", "heldout_wiki26", "nll_wiki26"),
)
TEAM_PROMPT_DEFAULTS: dict[str, Any] = {"masked": False, "state": "full", "strong": False, "targets": ["c4", "fwe", "wiki", "w26"]}


def team_module(repo_root: str):
    """`wm.predictor` imported from <repo_root>/code. Here the import is right: a
    pretrained adapter must see exactly the text the team's current code writes."""
    import importlib
    import sys

    code = str(Path(repo_root) / "code")
    if code not in sys.path:
        sys.path.insert(0, code)
    return importlib.import_module("wm.predictor")


def _plain(x: Any) -> Any:
    """Integers as Python ints (the model-card table may hold them as floats), NaN as None."""
    if _is_missing(x):
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return int(x) if float(x).is_integer() else float(x)
    return x


def team_asked(opts: dict[str, Any]) -> list[tuple[str, str]]:
    wanted = list(opts.get("targets", TEAM_PROMPT_DEFAULTS["targets"]))
    return [(short, split) for short, split, _ in TEAM_TARGETS if short in wanted]


def team_fields(opts: dict[str, Any]) -> tuple[str, ...]:
    wanted = list(opts.get("targets", TEAM_PROMPT_DEFAULTS["targets"]))
    return tuple(field for short, _, field in TEAM_TARGETS if short in wanted)


def team_prompt(mod, record: dict[str, Any], action: dict, opts: dict[str, Any]) -> str:
    """The team's `prompt()` on the state before the step with the one action as the
    program (the stepwise arm as read from results/single_action.md), plus the newline
    the team's `_encode` appends."""
    return team_program_prompt(mod, record, [action], opts)


def team_program_prompt(mod, record: dict[str, Any], program: list[dict], opts: dict[str, Any]) -> str:
    """The team's `prompt()` on a record and a list of actions, plus the newline the
    team's `_encode` appends. With the root record and the whole program it is the
    team's one-shot arm (one-shot build prompt O10)."""
    card = record["card"]
    row = {"root_model": {k: _plain(card.get(k)) for k in ("family", "layers", "width", "heads", "kv_heads", "vocab")},
           "root_state": dict(record["state"]), "program": list(program)}
    frac = record.get("history", {}).get("stage_frac")
    parent = {"stage": record.get("stage"), "stage_frac": None if _is_missing(frac) else float(frac), "params": _plain(card.get("params"))}
    return mod.prompt(row, parent, masked=bool(opts.get("masked", False)), state=str(opts.get("state", "full")), strong=bool(opts.get("strong", False)),
                      asked=team_asked(opts)) + "\n"


def team_target(mod, changes: dict[str, Any], opts: dict[str, Any]) -> str:
    """The team's `target()`: `c4=+0.540 fwe=+0.517 ...`. Every asked value must be a number."""
    asked = team_asked(opts)
    by_split = {split: field for _, split, field in TEAM_TARGETS}
    vals = {}
    for _, split in asked:
        v = changes.get(by_split[split])
        if _is_missing(v) or not math.isfinite(float(v)):
            raise ValueError(f"the team's target format has no word for an unavailable value ({by_split[split]})")
        vals[split] = float(v)
    return mod.target(vals, asked)


def parse_team(mod, text: str, opts: dict[str, Any], strict: bool = True) -> dict[str, float | None] | None:
    """The team's `parse()` mapped to this evaluation's field names. Strict: every
    asked target must be present, else None."""
    asked = team_asked(opts)
    found = mod.parse(text, asked)
    by_split = {split: field for _, split, field in TEAM_TARGETS}
    if strict and any(split not in found for _, split in asked):
        return None
    return {by_split[split]: float(v) for split, v in found.items()}
