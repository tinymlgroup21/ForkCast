"""Write configs/splits_fewshot.yaml and results/v3_fewshot/shots.json: the
derived few-shot splits of label version v3, and check them after the build.

A derived split `<base>_k<k>` moves k measured units of every score parent of a
base split to the training side and scores the units that remain. Every
existing method then runs on it unchanged. The decisions K1 to K7 of the
few-shot build prompt fix the rules (build log, "Few-shot adaptation"):

- K1. Base splits: `new_family`, `heldout_stage`, `heldout_size`.
- K2. Shots per score parent: k = 0, 1, 2, 4, 8.
- K3. Shot pool: the parent's main units with one action.
- K4. Selection: for score parent j (position in the sorted list of score
  parents), sort the pool's unit ids, permute them with
  `numpy.random.default_rng(seed + j)` and take the first k. The shots of a
  smaller k are the first shots of every larger k (nested).
- K5. Evaluation units: the base split's score units minus the shots of the
  largest k. Every derived split of a base split scores exactly these units.
- K6. Training side: the base split's training rule, plus the shots of k.
- K7. Inner folds: the base split's rule, applied to the derived training side.

Usage, from the repo root, inside `forkworld`:

    python scripts/fewshot/make_splits.py write [--config configs/v3.yaml]
    python scripts/fewshot/make_splits.py check [--config configs/v3_fewshot.yaml] [--base-config configs/v3.yaml]

`write` reads the unit table and the split manifest of the base config's results
root. `check` reads the manifest that `forkcast-eval build-splits` wrote for the
few-shot config and verifies the checks of the build prompt's section 2.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from forkcast_eval.config import load_config, results_root  # noqa: E402
from forkcast_eval.splits import build_fold, load_split_definitions, read_manifest  # noqa: E402
from forkcast_eval.tableio import read_parquet  # noqa: E402

BASES = ("new_family", "heldout_stage", "heldout_size")
KS = (0, 1, 2, 4, 8)
POOL = "main units with one action"
# The decisions of the few-shot build prompt, recorded in shots.json and in the T2f sidecar.
DECISIONS = {
    "K1": "base splits new_family, heldout_stage, heldout_size",
    "K2": "k = 0, 1, 2, 4, 8 shots per score parent",
    "K3": "shot pool: the parent's main units with one action",
    "K4": "nested seeded selection: permutation of the sorted pool with numpy.random.default_rng(seed + j), j the parent's position among the sorted score parents, first k",
    "K5": "evaluation units: the base split's score units minus the shots of the largest k, the same for every k, shots never scored",
    "K6": "training side: the base split's training side plus the shots of k",
    "K7": "inner folds: the base split's rule applied to the derived training side",
    "K8": "methods: parent_copy, program_mean, action_mean, lookup, gbdt, scaling_law, tabpfn, latent_wm; forkcast:effects:oneshot at k = 0 and 8 on new_family only if the budget allows",
    "K9": "main cell: per-parent d_c4 MAE on the main evaluation units with the parent bootstrap interval",
    "K10": "comparisons: each k against k = 0 for tabpfn and gbdt, and tabpfn minus gbdt at each k, paired parent bootstrap",
}
OUT_YAML = REPO / "configs" / "splits_fewshot.yaml"
OUT_SHOTS = REPO / "results" / "v3_fewshot" / "shots.json"

HEADER = """# Derived few-shot splits of label version v3, written by
# scripts/fewshot/make_splits.py from the v3 unit table and split manifest.
# Do not edit by hand: rerun the script, which writes the same bytes.
#
# `<base>_k<k>` moves k measured units of every score parent of the base split
# (its main units with one action, chosen in a fixed seeded order) to the
# training side, and scores the evaluation units: the base split's score units
# minus the shots of the largest k. Every derived split of a base split scores
# the same units, so the cells of a column rest on the same units.
#
# Training side: the base split's rule, plus the shots of k as a unit list (the
# union of the two filters). Inner folds: the base split's rule.
# The evaluation-unit list of a base split is written once, at k = 0, and the
# other k refer to it with a YAML alias (`&id00n` and `*id00n`).
# The shots per parent and k are in results/v3_fewshot/shots.json.
"""


class FewshotError(RuntimeError):
    pass


def split_name(base: str, k: int) -> str:
    return f"{base}_k{k}"


# ---------------------------------------------------------------------------
# Shots and derived splits
# ---------------------------------------------------------------------------

def score_parents(units: pd.DataFrame, entry: dict) -> list[str]:
    return sorted(units.loc[units["unit_id"].isin(set(entry["score_units"])), "parent"].unique())


def shot_pools(units: pd.DataFrame, entry: dict) -> dict[str, list[str]]:
    """K3: per score parent, the sorted ids of its main units with one action."""
    main = units[units["unit_id"].isin(set(entry["main_units"]))]
    single = main[main["n_actions"].astype(int) == 1]
    by_parent = {p: sorted(g["unit_id"]) for p, g in single.groupby("parent", sort=True)}
    return {p: by_parent.get(p, []) for p in score_parents(units, entry)}


def select_shots(pools: dict[str, list[str]], k_max: int, seed: int) -> dict[str, list[str]]:
    """K4: the first `k_max` units of each parent's seeded permutation of its pool.

    The shots of k are the first k entries of the returned list, so they are
    nested across k by construction.
    """
    out: dict[str, list[str]] = {}
    for j, parent in enumerate(sorted(pools)):
        pool = pools[parent]
        if len(pool) < k_max:
            raise FewshotError(f"score parent {parent} has {len(pool)} units in its shot pool, fewer than k = {k_max}")
        perm = np.random.default_rng(seed + j).permutation(len(pool))
        out[parent] = [pool[int(i)] for i in perm[:k_max]]
    return out


def shots_of(shots: dict[str, list[str]], k: int) -> list[str]:
    return sorted(u for ids in shots.values() for u in ids[:k])


def _train_rules(rule: Any) -> list[Any]:
    return copy.deepcopy(rule) if isinstance(rule, list) else [copy.deepcopy(rule)]


def derive(units: pd.DataFrame, base_manifest: dict, base_defs: dict, bases=BASES, ks=KS, seed: int = 0
           ) -> tuple[dict[str, dict], dict[str, Any]]:
    """The derived split definitions and the shots record (K1 to K7)."""
    ks = sorted({int(k) for k in ks})
    if ks[0] < 0:
        raise FewshotError("k must be zero or positive")
    k_max = ks[-1]
    splits: dict[str, dict] = {}
    record: dict[str, Any] = {"pool": POOL, "seed": int(seed), "ks": ks, "decisions": dict(DECISIONS), "bases": {}}
    for base in bases:
        if base not in base_manifest or "all" not in base_manifest[base]:
            raise FewshotError(f"base split {base} is not in the manifest")
        spec = base_defs["splits"][base]
        entry = base_manifest[base]["all"]
        pools = shot_pools(units, entry)
        shots = select_shots(pools, k_max, seed)
        evaluation = sorted(set(entry["score_units"]) - set(shots_of(shots, k_max)))
        main = set(entry["main_units"])
        for k in ks:
            if k == 0:
                train = copy.deepcopy(spec["train"])
            else:
                train = _train_rules(spec["train"]) + [{"unit_id": {"in": shots_of(shots, k)}}]
            derived: dict[str, Any] = {"train": train, "score": {"unit_id": {"in": evaluation}}, "inner": spec.get("inner", "parents")}
            if spec.get("strata"):
                derived["strata"] = copy.deepcopy(spec["strata"])
            splits[split_name(base, k)] = derived
        record["bases"][base] = {
            "splits": [split_name(base, k) for k in ks],
            "score_parents": len(pools),
            "base_score_units": len(entry["score_units"]),
            "evaluation_units": len(evaluation),
            "evaluation_main_units": len(main & set(evaluation)),
            "pool_size": {p: len(v) for p, v in pools.items()},
            "shots": {str(k): {p: ids[:k] for p, ids in shots.items()} for k in ks if k > 0},
        }
    return splits, record


def dump_yaml(splits: dict[str, dict]) -> str:
    text = yaml.safe_dump({"splits": splits, "folds": {}}, sort_keys=False, default_flow_style=None, width=100)
    return HEADER + "\n" + text


def dump_shots(record: dict[str, Any]) -> str:
    return json.dumps(record, indent=1, sort_keys=True) + "\n"


def counts(units: pd.DataFrame, splits: dict[str, dict], record: dict[str, Any], include_magnitude: bool = False) -> list[dict[str, Any]]:
    """Counts per derived split, from the same fold builder as `build-splits`."""
    rows = []
    for base, info in record["bases"].items():
        for name in info["splits"]:
            spec = splits[name]
            fold = build_fold(units, name, "all", spec, spec.get("inner", "parents"), spec.get("strata"), include_magnitude)
            k = int(name.rsplit("_k", 1)[1])
            rows.append({
                "split": name, "base": base, "k": k,
                "train_units": fold.counts["train_units"], "train_parents": fold.counts["train_parents"],
                "score_units": fold.counts["score_units"], "main_units": fold.counts["main_units"],
                "score_parents": fold.counts["score_parents"], "shots": k * info["score_parents"],
                "inner_folds": fold.counts["inner_folds"],
            })
    return rows


# ---------------------------------------------------------------------------
# Checks after the build (build prompt section 2)
# ---------------------------------------------------------------------------

def check(units: pd.DataFrame, fewshot_manifest: dict, base_manifest: dict, record: dict[str, Any]) -> list[str]:
    """Every check of section 2. Returns the problems found (empty when none)."""
    problems: list[str] = []
    paths = units.set_index("unit_id")["path_json"]
    by_id = units.set_index("unit_id")
    ks = [int(k) for k in record["ks"]]
    for base, info in record["bases"].items():
        b = base_manifest[base]["all"]
        k_max = max(ks)
        shots = {int(k): v for k, v in info["shots"].items()}
        shot_lists = {k: sorted(u for ids in shots.get(k, {}).values() for u in ids) for k in ks}
        all_shots = set(shot_lists[k_max])
        evaluation = sorted(set(b["score_units"]) - all_shots)
        previous: set[str] | None = None
        for k in ks:
            name = split_name(base, k)
            if name not in fewshot_manifest:
                problems.append(f"{name}: not in the few-shot manifest")
                continue
            f = fewshot_manifest[name]["all"]
            score, train = set(f["score_units"]), set(f["train_units"])
            tag = f"{name}"
            if sorted(score) != evaluation:
                problems.append(f"{tag}: the score side is not the evaluation units")
            if score & all_shots:
                problems.append(f"{tag}: {len(score & all_shots)} shot(s) on the score side")
            if sorted(f["main_units"]) != sorted(set(b["main_units"]) - all_shots):
                problems.append(f"{tag}: the main units are not the base main units minus the shots")
            if train != set(b["train_units"]) | set(shot_lists[k]):
                problems.append(f"{tag}: the training side is not the base training side plus the shots of k")
            if k == 0 and sorted(train) != sorted(b["train_units"]):
                problems.append(f"{tag}: the training side differs from the base split's")
            if previous is not None and not previous < train:
                problems.append(f"{tag}: the training side does not strictly contain that of the previous k")
            previous = train
            # Training targets (spec section 4.1): nodes on training paths that are not score endpoints.
            on_train_paths: set[str] = set()
            for uid in train:
                on_train_paths.update(json.loads(paths[uid]))
            targets = set(f["train_targets"])
            if targets & score:
                problems.append(f"{tag}: a score endpoint is a training target")
            if not targets <= on_train_paths:
                problems.append(f"{tag}: a training target lies on no training unit's path")
            internal = set()
            for uid in score:
                internal.update(json.loads(paths[uid])[:-1])
            only_score = internal - on_train_paths
            if only_score & targets:
                problems.append(f"{tag}: an internal node passed only by evaluation units is a training target")
            # Inner folds stay inside the training side and every shot parent is in one inner score set.
            inner_score: set[str] = set()
            for inner in f["inner_folds"]:
                if not set(inner["train_units"]) | set(inner["score_units"]) <= train:
                    problems.append(f"{tag}: an inner fold leaves the training side")
                inner_score |= set(inner["score_units"])
            if inner_score != train:
                problems.append(f"{tag}: the inner score sets do not cover the training side")
        # Shots: nested, k per parent, main single-action units of their parent.
        for k in ks:
            if k == 0:
                continue
            for parent, ids in shots[k].items():
                if len(ids) != k or ids != shots[k_max][parent][:k]:
                    problems.append(f"{base}: shots of k = {k} on {parent} are not the first {k} shots of k = {k_max}")
                for uid in ids:
                    row = by_id.loc[uid]
                    if row["parent"] != parent or int(row["n_actions"]) != 1 or uid not in set(b["main_units"]):
                        problems.append(f"{base}: shot {uid} is not a main single-action unit of {parent}")
    return problems


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _read_units(config: dict) -> pd.DataFrame:
    return read_parquet(results_root(config) / "data" / "unit_table.parquet")


def cmd_write(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    units = _read_units(config)
    manifest, digest = read_manifest(config)
    defs = load_split_definitions(config)
    ks = [int(k) for k in args.ks.split(",")]
    bases = args.bases.split(",")
    splits, record = derive(units, manifest, defs, bases, ks, int(config["seed"]))
    record["base_config"] = str(Path(config["config_path"]).relative_to(REPO)) if Path(config["config_path"]).is_relative_to(REPO) else config["config_path"]
    record["base_splits_manifest_hash"] = digest
    record["label_version"] = config["labels"]["version"]
    out_yaml = Path(args.out)
    out_shots = Path(args.shots)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_shots.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(dump_yaml(splits))
    out_shots.write_text(dump_shots(record))
    print(f"wrote {out_yaml} and {out_shots}")
    rows = counts(units, splits, record)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    base_config = load_config(args.base_config)
    units = _read_units(config)
    fewshot_manifest, digest = read_manifest(config)
    base_manifest, _ = read_manifest(base_config)
    record = json.loads(Path(args.shots).read_text())
    problems = check(units, fewshot_manifest, base_manifest, record)
    print(f"few-shot manifest {digest[:12]}: {len(problems)} problem(s)")
    for p in problems:
        print(f"  {p}")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("write", help="write the derived split definitions and the shots file")
    p.add_argument("--config", default=str(REPO / "configs" / "v3.yaml"), help="the base config (unit table and split manifest)")
    p.add_argument("--bases", default=",".join(BASES))
    p.add_argument("--ks", default=",".join(str(k) for k in KS))
    p.add_argument("--out", default=str(OUT_YAML))
    p.add_argument("--shots", default=str(OUT_SHOTS))
    p.set_defaults(func=cmd_write)
    p = sub.add_parser("check", help="check the built few-shot manifest against the base manifest")
    p.add_argument("--config", default=str(REPO / "configs" / "v3_fewshot.yaml"))
    p.add_argument("--base-config", default=str(REPO / "configs" / "v3.yaml"))
    p.add_argument("--shots", default=str(OUT_SHOTS))
    p.set_defaults(func=cmd_check)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
