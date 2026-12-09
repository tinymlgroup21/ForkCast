"""The `forkcast-eval` command line (spec section 12).

Commands are added step by step. Every command takes `--config`.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_config, validate_config


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, help="path to a YAML config")
    parser.add_argument("--allow-count-drift", action="store_true",
                        help="do not fail when a count differs from Appendix A")


def cmd_build_tables(args: argparse.Namespace) -> int:
    from .tables_build import run_build

    config = load_config(args.config)
    validate_config(config, cli=True)
    if args.allow_count_drift:
        config["registry"]["allow_count_drift"] = True
    paths = run_build(config)
    print(json.dumps(paths, indent=1))
    return 0


def cmd_build_splits(args: argparse.Namespace) -> int:
    from .splits import run_build_splits

    config = load_config(args.config)
    validate_config(config, cli=True)
    if args.allow_count_drift:
        config["registry"]["allow_count_drift"] = True
    report = run_build_splits(config)
    summary = {
        "splits_manifest_hash": report["splits_manifest_hash"],
        "count_differences": len(report.get("count_differences", [])),
        "splits": {
            split: {fold: {k: c[k] for k in ("train_units", "score_units", "main_units", "sets_ge3")} for fold, c in by_fold.items()}
            for split, by_fold in report["counts"].items()
        },
    }
    print(json.dumps(summary, indent=1))
    return 0


def cmd_noise(args: argparse.Namespace) -> int:
    from .noise import run_noise

    config = load_config(args.config)
    validate_config(config, cli=True)
    summary = run_noise(config)
    print(json.dumps({k: summary[k] for k in ("n_pairs", "n_replicate_parents", "appendix_a3", "seed_spread")}, indent=1))
    return 0


def cmd_fit_predict(args: argparse.Namespace) -> int:
    from .methods.base import run_method_all_folds

    config = load_config(args.config)
    validate_config(config, cli=True)
    splits = args.split.split(",")
    for split in splits:
        folds = args.fold.split(",") if args.fold else None
        paths = run_method_all_folds(config, args.method, split, folds, skip_existing=args.skip_existing)
        print(json.dumps({args.method: {split: [p["csv"] for p in paths]}}, indent=1))
    return 0


TABLE_BUILDERS = {
    "T1": "forkcast_eval.tables.t1_summary:write_t1",
    "T1b": "forkcast_eval.tables.t1_summary:write_t1b",
    "T2": "forkcast_eval.tables.t2_accuracy:write_t2",
    "T2s": "forkcast_eval.tables.t2s_single_action:write_t2s",
    "T2f": "forkcast_eval.tables.t2f_fewshot:write_t2f",
    "T3": "forkcast_eval.tables.t3_ranking:write_t3",
    "T4": "forkcast_eval.tables.t4_markov:write_t4",
    "T5": "forkcast_eval.tables.t5_order:write_t5",
    "T5b": "forkcast_eval.tables.t5_order:write_t5b",
    "T6": "forkcast_eval.tables.t6_t7:write_t6",
    "T7": "forkcast_eval.tables.t6_t7:write_t7",
    "T8": "forkcast_eval.tables.t8_breakdown:write_t8",
}


def cmd_table(args: argparse.Namespace) -> int:
    import importlib

    config = load_config(args.config)
    validate_config(config, cli=True)
    names = list(TABLE_BUILDERS) if args.table == "all" else [args.table]
    for name in names:
        if name not in TABLE_BUILDERS:
            raise SystemExit(f"unknown table {name}; known: {', '.join(TABLE_BUILDERS)}")
        module_name, func_name = TABLE_BUILDERS[name].split(":")
        func = getattr(importlib.import_module(module_name), func_name)
        paths = func(config)
        print(json.dumps({name: paths}, indent=1))
    return 0


def cmd_build_prompts(args: argparse.Namespace) -> int:
    from .methods.fewshot_llm import build_prompts

    config = load_config(args.config)
    validate_config(config, cli=True)
    for split in args.split.split(","):
        folds = args.fold.split(",") if args.fold else None
        if folds is None:
            from .splits import read_manifest

            manifest, _ = read_manifest(config)
            folds = sorted(manifest[split])
        for fold in folds:
            print(json.dumps(build_prompts(config, split, fold, args.variant), indent=1))
    return 0


def cmd_all_cpu(args: argparse.Namespace) -> int:
    from .pipeline import run_all_cpu

    config = load_config(args.config)
    validate_config(config, cli=True)
    if args.allow_count_drift:
        config["registry"]["allow_count_drift"] = True
    timings = run_all_cpu(config)
    print(json.dumps({k: round(v, 1) for k, v in timings.items()}, indent=1))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="forkcast-eval")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-tables", help="build the unit table and the transition table (step 0)")
    _add_config(p)
    p.set_defaults(func=cmd_build_tables)

    p = sub.add_parser("build-splits", help="build the splits manifest (step 0b)")
    _add_config(p)
    p.set_defaults(func=cmd_build_splits)

    p = sub.add_parser("noise", help="noise floor from replicate pairs (step 1)")
    _add_config(p)
    p.set_defaults(func=cmd_noise)

    p = sub.add_parser("fit-predict", help="fit a method on a split and write its prediction files")
    _add_config(p)
    p.add_argument("--method", required=True, help="method name with optional variant suffix, for example gbdt:reduced")
    p.add_argument("--split", required=True, help="split name, or several separated by commas")
    p.add_argument("--fold", default="", help="fold name(s) separated by commas; default every fold of the split")
    p.add_argument("--skip-existing", action="store_true", help="leave folds with an existing prediction file alone (restartable jobs)")
    p.set_defaults(func=cmd_fit_predict)

    p = sub.add_parser("build-prompts", help="write the few-shot prompts of a split for review (no model call)")
    _add_config(p)
    p.add_argument("--split", required=True)
    p.add_argument("--fold", default="")
    p.add_argument("--variant", default="", help="for example with_history")
    p.set_defaults(func=cmd_build_prompts)

    p = sub.add_parser("all-cpu", help="steps 0 to 8 for the CPU methods on every development split, then every table")
    _add_config(p)
    p.set_defaults(func=cmd_all_cpu)

    p = sub.add_parser("table", help="write one table, or all tables with --table all")
    _add_config(p)
    p.add_argument("--table", required=True, help="T1, T1b, ... or all")
    p.set_defaults(func=cmd_table)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
