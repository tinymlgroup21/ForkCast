"""History fields (spec section 3.4).

History is what cannot be observed by probing the checkpoint: tokens seen,
the learning rate at the stage, the peak learning rate, and the training
done by the program itself.
"""

from __future__ import annotations

import math
from typing import Any

# Constants of the recovery and continued-training runs (spec sections 2.2 and 3.4).
STEPS_PER_BUDGET = 256
TOKENS_PER_TRAIN_STEP = 524_288
TRAIN_WARMUP_STEPS = 16
BUDGET_1_TOKENS = STEPS_PER_BUDGET * TOKENS_PER_TRAIN_STEP  # 134,217,728

UNAVAILABLE = "unavailable"
DERIVED = "derived"
PUBLISHED_TOTAL = "published_total"


def stage_step(stage: str) -> int | None:
    """Integer after `step` in the stage label, None for `final` or anything else."""
    if isinstance(stage, str) and stage.startswith("step"):
        try:
            return int(stage[4:])
        except ValueError:
            return None
    return None


def sparsity_num(sparsity: Any) -> float:
    """Sparsity as a number. `"2:4"` is 0.5. None is NaN."""
    if sparsity is None:
        return float("nan")
    if isinstance(sparsity, str):
        if sparsity == "2:4":
            return 0.5
        return float(sparsity)
    return float(sparsity)


def is_nm(sparsity: Any) -> bool:
    return sparsity == "2:4"


def sparsity_label(sparsity: Any) -> str:
    """Sparsity as written in the registry: `0.3`, `0.5`, `2:4`. `0` for none."""
    if sparsity is None:
        return "0"
    if isinstance(sparsity, str):
        return sparsity
    return repr(float(sparsity))


def lr_integral_constant(budget: float) -> float:
    """Sum of the per-step learning-rate factor over the run, divided by the steps.

    Schedule: linear warm-up over 16 steps (factor t/16 at step t = 1..16), then
    cosine decay to 0 over the remaining steps, evaluated at the half-step grid.
    This reproduces the recorded `lr_integral` of every training node:
    0.50195 times lr times steps for budget 1 and 0.50391 for budget 0.5.
    """
    steps = int(round(STEPS_PER_BUDGET * float(budget)))
    if steps <= TRAIN_WARMUP_STEPS:
        raise ValueError(f"budget {budget} gives {steps} steps, below the warm-up")
    warm = sum(t / TRAIN_WARMUP_STEPS for t in range(1, TRAIN_WARMUP_STEPS + 1))
    rest = steps - TRAIN_WARMUP_STEPS
    decay = sum((1.0 + math.cos(math.pi * (i + 0.5) / rest)) / 2.0 for i in range(rest))
    return (warm + decay) / steps


def action_lr(action: dict, eta0: float) -> float:
    """Peak learning rate of a training action: eta0 times r for ft, eta0 otherwise."""
    if action.get("op") != "train":
        return 0.0
    if action.get("kind") == "ft":
        return float(eta0) * float(action.get("r", float("nan")))
    return float(eta0)


def schedule_lr(eta0: float, step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float) -> float:
    """Learning rate of the pretraining schedule at `step` (spec section 3.4)."""
    if step < warmup_steps:
        return float(eta0) * step / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr_ratio * eta0 + (1.0 - min_lr_ratio) * eta0 * (1.0 + math.cos(math.pi * progress)) / 2.0


def eta0_for_parent(parent: dict, config: dict) -> tuple[float, str]:
    """Peak pretraining learning rate and its source from the config table.

    `history.eta0` is a list of rules with `family`, optional `params_nominal`,
    optional `stage` (a checkpoint taken from a stage has the peak rate of that
    stage), `eta0` and `source`. The first matching rule wins.
    """
    for rule in config["history"].get("eta0", []):
        if rule.get("family") != parent.get("family"):
            continue
        if "params_nominal" in rule and not math.isclose(
            float(rule["params_nominal"]), float(parent["params"]), rel_tol=1e-9
        ):
            continue
        if "stage" in rule and rule["stage"] != parent.get("stage"):
            continue
        return float(rule["eta0"]), str(rule["source"])
    return float("nan"), UNAVAILABLE


def parent_history(parent: dict, config: dict) -> dict[str, Any]:
    """Parent-level history: tokens seen, current learning rate, eta0."""
    hist = config["history"]
    family = parent.get("family")
    schedule = hist.get("schedules", {}).get(family)
    step = stage_step(parent.get("stage"))
    eta0, eta0_source = eta0_for_parent(parent, config)

    tokens_seen = float("nan")
    tokens_source = UNAVAILABLE
    current_lr = float("nan")
    if schedule is not None and step is not None:
        tokens_seen = float(step) * float(schedule["tokens_per_step"])
        tokens_source = DERIVED
        if not math.isnan(eta0):
            current_lr = schedule_lr(
                eta0,
                step,
                int(schedule["total_steps"]),
                int(schedule["warmup_steps"]),
                float(schedule["min_lr_ratio"]),
            )
    elif hist.get("published_totals") and parent["id"] in hist.get("published_total_tokens", {}):
        tokens_seen = float(hist["published_total_tokens"][parent["id"]])
        tokens_source = PUBLISHED_TOTAL

    return {
        "h.tokens_seen": tokens_seen,
        "h.tokens_seen_source": tokens_source,
        "h.current_lr": current_lr,
        "h.eta0": eta0,
        "h.eta0_source": eta0_source,
    }


def program_history(actions: list[dict], eta0: float) -> dict[str, Any]:
    """History derived from a program prefix: training done, mask, quantization."""
    steps = 0.0
    tokens = 0.0
    lr_integral = 0.0
    has_mask = False
    has_quant = False
    cur_sparsity = "0"
    cur_bits = 16
    for action in actions:
        op = action.get("op")
        if op == "train":
            budget = float(action.get("budget", float("nan")))
            n_steps = STEPS_PER_BUDGET * budget
            steps += n_steps
            tokens += n_steps * TOKENS_PER_TRAIN_STEP
            lr_integral += lr_integral_constant(budget) * action_lr(action, eta0) * n_steps
        elif op == "prune":
            has_mask = True
            cur_sparsity = sparsity_label(action.get("sparsity"))
        elif op == "quant":
            has_quant = True
            cur_bits = int(action.get("bits"))
    return {
        "h.steps_since_parent": steps,
        "h.tokens_since_parent": tokens,
        "h.lr_integral_since_parent": lr_integral,
        "h.has_mask": has_mask,
        "h.has_quant": has_quant,
        "h.cur_sparsity": cur_sparsity,
        "h.cur_bits": cur_bits,
    }


HISTORY_COLUMNS: tuple[str, ...] = (
    "h.tokens_seen", "h.tokens_seen_source", "h.current_lr", "h.eta0", "h.eta0_source",
    "h.steps_since_parent", "h.tokens_since_parent", "h.lr_integral_since_parent",
    "h.has_mask", "h.has_quant", "h.cur_sparsity", "h.cur_bits",
)
