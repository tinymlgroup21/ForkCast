"""Write results/v3/tables/T2t_team_scoring: every method on the five views of the
team's single-action table (results/single_action.md), scored with the team's
definition.

The team's definition is `summary` of code/wm/metrics.py: each score is computed
per parent, then averaged over parents, without a bootstrap here. Effect MAE
counts every parent; Kendall tau, top-1 and regret need at least two programs. The module is imported from code/, never
copied, because the point of the table is the team's current definition. Its
SHA256 goes into the table's sidecar.

For each view (`sa_*` split of configs/v3_single_action.yaml) and each method
with a one-shot `d_c4` file, the rows with an available prediction and a measured
value become the team's rows: `parent`, `mu` (prediction), `d` (measured `d_c4`)
and `target` (`comp_target` of the unit's program). With `--predictions`, the
team's own per-unit file (results/single_action_predictions.csv) is scored the
same way, with its `measured_d`, into blocks of its own.

Each unit of the new-programs view has a parent of its own, so only effect MAE
is defined there. A further block gives that view's effect MAE
over every parent (spec section 8.1), where a parent with one unit counts.

Usage, from the repo root:

    python scripts/single_action/score_team.py [--config configs/v3_single_action.yaml]
        [--predictions results/single_action_predictions.csv] [--out-dir results/v3/tables]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
for _path in (REPO, REPO / "code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forkcast_eval import metrics as M  # noqa: E402
from forkcast_eval.config import load_config  # noqa: E402
from forkcast_eval.tables.common import coverage_text, load_split  # noqa: E402
from forkcast_eval.tables.render import Cell, Table, write_table  # noqa: E402
from forkcast_eval.tables.t2_accuracy import method_sort_key  # noqa: E402
from wm import metrics as W  # noqa: E402

TEAM_METRICS = REPO / "code" / "wm" / "metrics.py"
TARGET = "d_c4"
MODE = "one_shot"

# (split of configs/splits_single_action.yaml, view name of the team's table and file)
VIEWS = [
    ("sa_heldout_seed", "Held-out seed"),
    ("sa_new_programs", "New programs"),
    ("sa_heldout_stage", "Held-out stage"),
    ("sa_heldout_size", "Held-out size"),
    ("sa_new_family", "New family"),
]
NEW_PROGRAMS = "sa_new_programs"

# (key of wm.metrics.summary, block title)
SCORES = [
    ("effect_mae", "Effect MAE, nats per token, lower is better"),
    ("kendall_tau", "Kendall tau per parent, higher is better"),
    ("top1", "Top-1 within the same compression target, higher is better"),
    ("regret", "Regret within the same compression target, nats per token, lower is better"),
]

# The row order of results/single_action.md. Methods not listed follow in name order.
TEAM_ORDER = ["Parent copy", "Program mean", "Lookup", "GBDT (quantile)", "TabPFN-3.5", "LLM one-shot", "LLM stepwise"]


def team_rows(frame: pd.DataFrame, programs: dict[str, str], pred_col: str = "pred", truth_col: str = "truth") -> list[dict[str, Any]]:
    """The team's rows (`parent`, `mu`, `d`, `target`) of the units with a finite prediction and measured value."""
    mu = frame[pred_col].to_numpy(dtype=float)
    d = frame[truth_col].to_numpy(dtype=float)
    ok = np.isfinite(mu) & np.isfinite(d)
    if "available" in frame:
        ok &= frame["available"].to_numpy(dtype=bool)
    if "truth_available" in frame:
        ok &= frame["truth_available"].to_numpy(dtype=bool)
    rows = []
    for unit, parent, m, t in zip(frame["unit_id"].to_numpy()[ok], frame["parent"].to_numpy()[ok], mu[ok], d[ok]):
        rows.append({"parent": parent, "mu": float(m), "d": float(t), "target": W.comp_target(json.loads(programs[unit]))})
    return rows


def tied_groups(rows: list[dict[str, Any]]) -> tuple[int, int]:
    """(groups whose lowest prediction is tied, groups): the groups of 2 or more rows of one parent and
    compression target, which top-1 and regret score. `_pick` takes the first of tied rows."""
    groups: dict[tuple[Any, str], list[float]] = {}
    for r in rows:
        groups.setdefault((r["parent"], r["target"]), []).append(r["mu"])
    scored = [v for v in groups.values() if len(v) >= 2]
    return sum(v.count(min(v)) > 1 for v in scored), len(scored)


def score(frame: pd.DataFrame, programs: dict[str, str], n_total: int, **cols: str) -> dict[str, Any]:
    """`wm.metrics.summary` of the frame's rows, with the number of rows used, of units in the view
    and of groups with a tied lowest prediction."""
    rows = team_rows(frame, programs, **cols)
    out = dict(W.summary(rows))
    out["n_available"] = len(rows)
    out["n_total"] = int(n_total)
    out["tied_groups"], out["target_groups"] = tied_groups(rows)
    return out


def ties_cell(block: str, row: str, column: str, summary: dict[str, Any] | None) -> Cell:
    if summary is None:
        return Cell(block, row, column, status="no_method_output")
    if not summary["target_groups"]:
        return Cell(block, row, column, kind="count", status="no_data")
    return Cell(block, row, column, value=float(summary["tied_groups"]), n_units=summary["n_available"],
                n_sets=summary["target_groups"], kind="count", text=f"{summary['tied_groups']} of {summary['target_groups']}")


def _value_text(value: float, ci_low: float = float("nan"), ci_high: float = float("nan")) -> str:
    text = f"{value:.4f}"
    if math.isfinite(ci_low) and math.isfinite(ci_high):
        text += f" [{ci_low:.4f}, {ci_high:.4f}]"
    return text


def score_cell(block: str, row: str, column: str, summary: dict[str, Any] | None, key: str, config_hash: str = "") -> Cell:
    """One cell: the value, the number of parents and, when some units have no row, the coverage."""
    if summary is None:
        return Cell(block, row, column, status="no_method_output")
    n_av, n_tot = summary["n_available"], summary["n_total"]
    cov = coverage_text(n_av, n_tot) if n_av < n_tot else ""
    value = summary.get(key, float("nan"))
    parents = int(summary.get("parents", 0))
    if value is None or not math.isfinite(value):
        return Cell(block, row, column, n_units=n_av, n_parents=parents, coverage=cov, config_hash=config_hash, status="no_data")
    detail = f"{parents} parents" + (f", {cov}" if cov else "")
    return Cell(block, row, column, value=float(value), n_units=n_av, n_parents=parents, coverage=cov, config_hash=config_hash,
                text=f"{_value_text(value)} ({detail})")


def every_parent_cell(block: str, row: str, column: str, frame: pd.DataFrame | None, n_total: int, config_hash: str = "") -> Cell:
    """Effect MAE over every parent with a scored unit (spec section 8.1), with the interval at 6 parents or more."""
    if frame is None:
        return Cell(block, row, column, status="no_method_output")
    agg = M.effect_mae(frame)
    n_av = agg["n_units"]
    cov = coverage_text(n_av, n_total) if n_av < n_total else ""
    if agg["status"] == "no_data":
        return Cell(block, row, column, n_units=n_av, n_parents=0, coverage=cov, config_hash=config_hash, status="no_data")
    detail = f"{agg['n_parents']} parents" + (f", {cov}" if cov else "")
    return Cell(block, row, column, value=agg["value"], ci_low=agg["ci_low"], ci_high=agg["ci_high"], n_units=n_av,
                n_parents=agg["n_parents"], coverage=cov, config_hash=config_hash,
                text=f"{_value_text(agg['value'], agg['ci_low'], agg['ci_high'])} ({detail})")


def _column(label: str, n_units: int) -> str:
    return f"{label} ({n_units:,} units)"


def build_table(config: dict, team_file: str | Path | None = None, views: list[tuple[str, str]] | None = None,
                every_parent_split: str | None = NEW_PROGRAMS) -> Table:
    """The table. `views` and `every_parent_split` default to the five team views and the new-programs view."""
    views = VIEWS if views is None else views
    table = Table(name="T2t_team_scoring", title="T2t. The team's single-action views scored with the team's definition, `d_c4`, mode `one_shot`")
    ours: dict[str, dict[str, dict[str, Any]]] = {}
    hashes: dict[tuple[str, str], str] = {}
    frames: dict[tuple[str, str], pd.DataFrame] = {}
    columns: dict[str, str] = {}
    n_totals: dict[str, int] = {}
    programs: dict[str, str] = {}
    for split, label in views:
        data = load_split(config, split)
        if not programs:
            programs = dict(zip(data.units["unit_id"], data.units["program_json"]))
        n_total = len(data.score_units())
        n_totals[split] = n_total
        columns[split] = _column(label, n_total)
        for method in data.methods:
            if not data.has(method, TARGET, MODE):
                continue
            frame = data.frame(method, TARGET, MODE)
            ours.setdefault(method, {})[split] = score(frame, programs, n_total)
            hashes[(method, split)] = data.config_hash(method)
            frames[(method, split)] = frame

    team: dict[str, dict[str, dict[str, Any]]] = {}
    if team_file is not None:
        tf = pd.read_csv(team_file, dtype={"node": str})
        by_view = {label: split for split, label in views}
        for (view, method), sub in tf.groupby(["view", "method"], sort=False):
            split = by_view.get(view)
            if split is None:
                continue
            sub = sub.rename(columns={"node": "unit_id"})
            team.setdefault(method, {})[split] = score(sub, programs, len(sub), pred_col="predicted_d", truth_col="measured_d")

    our_methods = sorted(ours, key=method_sort_key)
    team_methods = [m for m in TEAM_ORDER if m in team] + sorted(m for m in team if m not in TEAM_ORDER)
    for key, title in SCORES:
        block = key
        table.block_titles[block] = f"{title}. This evaluation's methods"
        for method in our_methods:
            for split, _ in views:
                table.add(score_cell(block, method, columns[split], ours[method].get(split), key, hashes.get((method, split), "")))
        if team_file is not None:
            tblock = f"{key}, team"
            table.block_titles[tblock] = f"{title}. The team's methods, from its per-unit file"
            for method in team_methods:
                for split, _ in views:
                    table.add(score_cell(tblock, method, columns[split], team[method].get(split), key))

    tblocks = [("ties", "This evaluation's methods", our_methods, ours)]
    if team_file is not None:
        tblocks.append(("ties, team", "The team's methods", team_methods, team))
    for block, who, methods, scores in tblocks:
        table.block_titles[block] = f"Compression-target groups whose lowest prediction is tied, of the groups that top-1 and regret score. {who}"
        for method in methods:
            for split, _ in views:
                table.add(ties_cell(block, method, columns[split], scores[method].get(split)))

    ep = every_parent_split if every_parent_split in columns else None
    if ep is not None:
        sblock = "every parent"
        label = dict(views)[ep]
        table.block_titles[sblock] = f"Effect MAE on the {label.lower()} view over every parent (spec section 8.1), with the parent bootstrap. This evaluation's methods"
        for method in our_methods:
            table.add(every_parent_cell(sblock, method, columns[ep], frames.get((method, ep)), n_totals[ep], hashes.get((method, ep), "")))

    table.header.append("The team's definition (`summary` of `code/wm/metrics.py`, imported, not copied): each score per parent over the parents with at least two programs, then the mean over parents. No bootstrap, as in the team's table.")
    table.header.append("Each cell gives the value and the number of parents scored. A method that predicts only some of a view's units also shows how many it predicts. Only units with a prediction and a measured value enter.")
    table.header.append("Rows of this evaluation: the one-shot `d_c4` prediction against the unit's `d_c4`. Rows of the team: `predicted_d` against `measured_d` of its per-unit file. `target` is `comp_target` of the unit's program in both.")
    table.notes.append("`forkcast:effects` is the ForkCast Effect Predictor (Version A) and `forkcast` the ForkCast State Predictor (Version B). Earlier notes call them ForkCast A and B.")
    if ep is not None:
        label = dict(views)[ep].lower()
        table.notes.append(f"The team's definition needs two programs per parent. On the {label} view, which holds out one program per parent, it scores no parent, and the column shows `n/a (no_data)`. The last block gives that view's effect MAE over every parent instead (spec section 8.1). With one unit per parent, it is the mean over units. Kendall tau, top-1 and regret are not defined with one unit per parent.")
    table.notes.append("Kendall tau is undefined for a parent whose predictions are all equal, so a method that predicts one value per parent shows `n/a (no_data)` in that block.")
    table.notes.append("Top-1 and regret pick the row with the lowest prediction of each group, and of tied rows the first (`_pick` in `wm.metrics`). Where a group's lowest prediction is tied, these two scores depend on the row order. The ties blocks count those groups. Rows of this evaluation come in unit-id order, rows of the team in the order of its per-unit file.")
    if team_file is not None:
        table.notes.append("The noise floor row of the team's table comes from replicate measurements, which the per-unit file does not hold, so it is not scored here.")
        table.notes.append("The team's blocks reproduce every effect MAE of `results/single_action.md`. Kendall tau, top-1 and regret can differ where the per-unit file's predictions, rounded to 4 decimals, tie. For `Parent copy`, which predicts 0 for every unit, every group is tied, so its top-1 and regret here follow the file's row order and differ from that table.")
    return table


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> dict[str, str]:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default="configs/v3_single_action.yaml")
    p.add_argument("--predictions", default=None, help="the team's per-unit file, e.g. results/single_action_predictions.csv")
    p.add_argument("--out-dir", default="results/v3/tables")
    args = p.parse_args(argv)
    config = load_config(REPO / args.config if not Path(args.config).is_absolute() else args.config)
    team_file = None
    if args.predictions:
        team_file = Path(args.predictions) if Path(args.predictions).is_absolute() else REPO / args.predictions
    table = build_table(config, team_file)
    out_dir = Path(args.out_dir) if Path(args.out_dir).is_absolute() else REPO / args.out_dir
    extra = {
        "source_config": str(Path(config["config_path"]).relative_to(REPO)) if config.get("config_path") else "",
        "team_metrics_module": "code/wm/metrics.py",
        "team_metrics_sha256": sha256_file(TEAM_METRICS),
        "team_predictions_file": str(team_file.relative_to(REPO)) if team_file is not None and team_file.is_relative_to(REPO) else (str(team_file) if team_file else ""),
        "team_predictions_sha256": sha256_file(team_file) if team_file is not None else "",
        "prediction_config_hashes": sorted({c.config_hash for c in table.cells if c.config_hash}),
        "bootstrap": "none for the team's definition; spec section 8.1 for the every-parent block",
    }
    paths = write_table(config, table, extra, out_dir=out_dir)
    for kind, path in paths.items():
        print(f"wrote {kind}: {Path(path).relative_to(REPO) if Path(path).is_relative_to(REPO) else path}")
    return paths


if __name__ == "__main__":
    main()
