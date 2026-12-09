"""The `all-cpu` command (spec section 12): steps 0 to 8 for methods 1 to 5 (and
6 when installed) on every development split and fold, then every table."""

from __future__ import annotations

import logging
import time
from typing import Any

from .config import results_root
from .util import append_timing

log = logging.getLogger(__name__)

CPU_METHODS = ["parent_copy", "program_mean", "action_mean", "lookup", "scaling_law", "gbdt", "gbdt:reduced", "gbdt:with_history", "gbdt:reduced:with_history"]
DEV_SPLITS = ["heldout_seed", "new_programs", "new_programs_other", "heldout_stage", "heldout_stage_b", "heldout_size", "new_family", "loso"]
TABLES = ["T1", "T1b", "T2", "T2s", "T3", "T4", "T5", "T5b", "T6", "T7", "T8"]


def run_all_cpu(config: dict, methods: list[str] | None = None, splits: list[str] | None = None,
                full_state_splits: list[str] | None = None, tables: list[str] | None = None) -> dict[str, Any]:
    from .methods.base import run_method_all_folds
    from .noise import run_noise
    from .splits import run_build_splits
    from .tables_build import run_build
    from . import cli as _cli
    import importlib

    t0 = time.time()
    timings: dict[str, float] = {}
    methods = methods or CPU_METHODS
    splits = splits or DEV_SPLITS
    full_state_splits = ["heldout_seed"] if full_state_splits is None else full_state_splits
    tables = tables or TABLES

    t = time.time()
    run_build(config)
    timings["build_tables"] = time.time() - t
    t = time.time()
    run_build_splits(config)
    timings["build_splits"] = time.time() - t
    t = time.time()
    run_noise(config)
    timings["noise"] = time.time() - t

    for method in methods:
        t = time.time()
        for split in splits:
            cfg = config
            if method == "gbdt" and split in full_state_splits:
                cfg = dict(config)
                cfg["methods"] = {**config.get("methods", {}), "gbdt": {**config.get("methods", {}).get("gbdt", {}), "full_state": True, "one_step": True}}
            run_method_all_folds(cfg, method, split)
        timings[f"method:{method}"] = time.time() - t
        log.info("%s done in %.0f s", method, timings[f"method:{method}"])

    for name in tables:
        t = time.time()
        module_name, func_name = _cli.TABLE_BUILDERS[name].split(":")
        getattr(importlib.import_module(module_name), func_name)(config)
        timings[f"table:{name}"] = time.time() - t

    timings["total"] = time.time() - t0
    append_timing(results_root(config) / "logs" / "timing.csv", "all_cpu", timings["total"], f"methods={len(methods)}")
    return timings
