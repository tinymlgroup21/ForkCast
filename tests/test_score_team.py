"""The team's scoring of the single-action views (scripts/single_action/score_team.py, W4 of the
table-gaps build): the script's scores against `wm.metrics.summary`, the parent rule, coverage and ties."""

from __future__ import annotations

import importlib.util
import json
import math
import shutil

import pandas as pd
import pytest

from conftest import REPO_ROOT


def _load_script():
    spec = importlib.util.spec_from_file_location("score_team", REPO_ROOT / "scripts" / "single_action" / "score_team.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ST = _load_script()
from wm import metrics as W  # noqa: E402  (code/ is on sys.path once the script is loaded)


def _prune(method: str, sparsity) -> str:
    return json.dumps([{"op": "prune", "method": method, "sparsity": sparsity}])


def _quant(method: str, bits: int) -> str:
    return json.dumps([{"op": "quant", "method": method, "bits": bits}])


LORA = json.dumps([{"op": "train", "kind": "lora", "r": 16, "budget": "B"}])

# unit, parent, program, prediction, measured, available
HAND = [
    ("u1", "A", _prune("wanda", 0.5), 0.40, 0.50, True),
    ("u2", "A", _prune("sparsegpt", 0.5), 0.30, 0.20, True),
    ("u3", "A", _quant("gptq", 4), 0.10, 0.15, True),
    ("u4", "A", _quant("rtn", 4), 0.10, 0.05, True),
    ("u5", "B", LORA, 0.02, 0.01, True),
    ("u6", "B", _prune("wanda", 0.5), 0.90, 1.20, True),
    ("u7", "B", _prune("wanda", 0.3), 0.60, 0.40, False),
    ("u8", "C", _quant("gptq", 3), 0.70, 0.30, True),
]


def _hand_frame() -> tuple[pd.DataFrame, dict[str, str]]:
    frame = pd.DataFrame(HAND, columns=["unit_id", "parent", "program_json", "pred", "truth", "available"])
    frame["truth_available"] = True
    return frame, dict(zip(frame["unit_id"], frame["program_json"]))


def test_scores_equal_the_team_module_and_one_program_parents_count_for_effect_mae():
    frame, programs = _hand_frame()
    s = ST.score(frame, programs, n_total=len(frame))
    rows = [{"parent": p, "mu": mu, "d": d, "target": W.comp_target(json.loads(pj))}
            for _, p, pj, mu, d, ok in HAND if ok]
    direct = W.summary(rows)
    for key in ("effect_mae", "kendall_tau", "top1", "regret", "parents"):
        assert s[key] == direct[key], key
    # by hand: parent A over its four programs, B over its two available ones; C has one program, which counts for
    # effect MAE (code/wm/metrics.py: a one-program parent keeps effect MAE; tau, top-1 and regret need two)
    mae_a = (0.10 + 0.10 + 0.05 + 0.05) / 4
    mae_b = (0.01 + 0.30) / 2
    mae_c = 0.40
    assert s["parents"] == 3 and math.isclose(s["effect_mae"], (mae_a + mae_b + mae_c) / 3)
    assert s["n_available"] == 7 and s["n_total"] == 8
    assert W.comp_target(json.loads(programs["u1"])) == "50%" and W.comp_target(json.loads(programs["u3"])) == "4 bit"


def test_cells_report_parents_coverage_and_ties():
    frame, programs = _hand_frame()
    s = ST.score(frame, programs, n_total=len(frame))
    cell = ST.score_cell("effect_mae", "m", "View", s, "effect_mae")
    assert cell.status == "ok" and cell.coverage == "7 of 8" and cell.n_parents == 3
    assert cell.text == f"{s['effect_mae']:.4f} (3 parents, 7 of 8)"
    full = ST.score(frame[frame["available"]], programs, n_total=7)
    assert ST.score_cell("effect_mae", "m", "View", full, "effect_mae").text == f"{full['effect_mae']:.4f} (3 parents)"
    assert ST.score_cell("effect_mae", "m", "View", None, "effect_mae").status == "no_method_output"
    # groups of two or more of one parent and target: A 50%, A 4 bit (tied at 0.10), B none and B 50% are single
    assert (s["tied_groups"], s["target_groups"]) == (1, 2)
    assert ST.ties_cell("ties", "m", "View", s).text == "1 of 2"
    single = ST.score(frame[frame["parent"] == "C"], programs, n_total=1)
    assert single["parents"] == 1 and math.isclose(single["effect_mae"], 0.40)  # one program: effect MAE only


@pytest.fixture(scope="module")
def team_env(pipeline, tmp_path_factory):
    """A copy of the fixture results with `parent_copy` and `program_mean` on `heldout_seed` and `new_programs`."""
    from forkcast_eval.methods.base import run_method

    root = tmp_path_factory.mktemp("team") / "results"
    shutil.copytree(pipeline["results_root"], root, ignore=shutil.ignore_patterns("predictions", "models", "tables"))
    cfg = dict(pipeline, results_root=str(root))
    for method in ("parent_copy", "program_mean"):
        for split in ("heldout_seed", "new_programs"):
            run_method(cfg, method, split, "all")
    return cfg


def test_fixture_table_against_the_team_module(team_env, tmp_path):
    from forkcast_eval import metrics as M
    from forkcast_eval.tableio import read_csv
    from forkcast_eval.tables.common import load_split
    from forkcast_eval.tables.render import CELL_SCHEMA, write_table

    views = [("heldout_seed", "Held-out seed"), ("new_programs", "New programs")]
    data = load_split(team_env, "heldout_seed")
    programs = dict(zip(data.units["unit_id"], data.units["program_json"]))
    frame = data.frame("parent_copy", "d_c4", "one_shot")
    # the team's per-unit format, from the parent_copy predictions
    team = pd.DataFrame({"view": "Held-out seed", "method": "Parent copy", "parent": frame["parent"], "action_type": "",
                         "action": "", "node": frame["unit_id"], "measured_d": frame["truth"], "predicted_d": frame["pred"]})
    team_path = tmp_path / "team.csv"
    team.to_csv(team_path, index=False)

    table = ST.build_table(team_env, team_path, views=views, every_parent_split="new_programs")
    by = {(c.block, c.row, c.column): c for c in table.cells}
    col = f"Held-out seed ({len(data.score_units()):,} units)"
    rows = [{"parent": p, "mu": float(mu), "d": float(d), "target": W.comp_target(json.loads(programs[u]))}
            for u, p, mu, d in zip(frame["unit_id"], frame["parent"], frame["pred"], frame["truth"])]
    direct = W.summary(rows)
    cell = by[("effect_mae", "parent_copy", col)]
    assert math.isclose(cell.value, direct["effect_mae"]) and cell.n_parents == direct["parents"]
    assert math.isclose(by[("effect_mae, team", "Parent copy", col)].value, cell.value)
    assert by[("kendall_tau", "parent_copy", col)].status == "no_data", "every prediction equal: tau undefined"
    assert by[("effect_mae, team", "Parent copy", f"New programs ({len(load_split(team_env, 'new_programs').score_units()):,} units)")].status == "no_method_output"
    pm = by[("effect_mae", "program_mean", col)]
    scored = M.scored(data.frame("program_mean", "d_c4", "one_shot"))
    if len(scored) < len(data.score_units()):
        assert pm.coverage == f"{len(scored):,} of {len(data.score_units()):,}"
    ep = [c for c in table.cells if c.block == "every parent" and c.row == "parent_copy"][0]
    expected = M.effect_mae(load_split(team_env, "new_programs").frame("parent_copy", "d_c4", "one_shot"))
    assert math.isclose(ep.value, expected["value"]) and ep.n_parents == expected["n_parents"]

    paths = write_table(team_env, table, {"team_metrics_sha256": ST.sha256_file(ST.TEAM_METRICS)}, out_dir=tmp_path / "out")
    df = read_csv(paths["csv"], CELL_SCHEMA)
    assert (df["status"] != "ok").sum() == (df["text"].str.startswith("n/a")).sum()
    assert json.load(open(paths["meta"]))["team_metrics_sha256"] == ST.sha256_file(ST.TEAM_METRICS)
    assert not (tmp_path.parent / "tables" / "T2t_team_scoring.csv").exists()
