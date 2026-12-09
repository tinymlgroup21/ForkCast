"""The derived few-shot splits and table T2f on the synthetic fixture (few-shot
build prompt, section 5). No model is loaded."""

from __future__ import annotations

import importlib.util
import json
import shutil

import numpy as np
import pytest
import yaml

from conftest import REPO_ROOT
from forkcast_eval import metrics as M
from forkcast_eval import predictions as P
from forkcast_eval.bootstrap import paired_difference
from forkcast_eval.methods.base import run_method
from forkcast_eval.splits import build_splits, load_split_definitions, read_manifest, write_splits
from forkcast_eval.tableio import read_csv, read_parquet
from forkcast_eval.tables import t2f_fewshot as T2F
from forkcast_eval.tables.common import load_split
from forkcast_eval.tables.render import CELL_SCHEMA


def _load_script():
    spec = importlib.util.spec_from_file_location("fewshot_make_splits", REPO_ROOT / "scripts" / "fewshot" / "make_splits.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MS = _load_script()
# The fixture's score parents have 6 main units with one action, so k stops at 4 here.
KS = (0, 1, 2, 4)
BASES = ("new_family", "heldout_stage", "heldout_size")
SMALL_GRID = [{"num_leaves": 7, "learning_rate": 0.1, "min_child_samples": 5, "lambda_l2": 0},
              {"num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 5, "lambda_l2": 1}]


@pytest.fixture(scope="module")
def fewshot(pipeline, tmp_path_factory):
    """A second results root with the derived splits of the fixture's three base splits."""
    root = tmp_path_factory.mktemp("fewshot")
    units = read_parquet(f"{pipeline['results_root']}/data/unit_table.parquet")
    base_manifest, _ = read_manifest(pipeline)
    splits, record = MS.derive(units, base_manifest, load_split_definitions(pipeline), BASES, KS, int(pipeline["seed"]))
    split_file = root / "splits_fewshot.yaml"
    split_file.write_text(MS.dump_yaml(splits))
    (root / "shots.json").write_text(MS.dump_shots(record))
    cfg = dict(pipeline)
    cfg["results_root"] = str(root)
    cfg["splits"] = {"config": str(split_file)}
    cfg["tables"] = {"t2f_out_dir": str(root / "extra_tables")}
    cfg["methods"] = {"gbdt": {"grid": SMALL_GRID, "max_rounds": 200, "early_stopping": 20}}
    for sub in ("data", "noise"):
        shutil.copytree(f"{pipeline['results_root']}/{sub}", root / sub, dirs_exist_ok=True)
    report = write_splits(cfg, build_splits(cfg, units), units)
    assert report["problems"] == []
    return {"cfg": cfg, "units": units, "base": base_manifest, "record": record, "manifest": read_manifest(cfg)[0]}


# -- split script ----------------------------------------------------------------------

def test_derived_splits_pass_every_check(fewshot):
    """Section 2: common score side, nested shots, no shot scored, k = 0 is the base split."""
    manifest, base, record = fewshot["manifest"], fewshot["base"], fewshot["record"]
    assert MS.check(fewshot["units"], manifest, base, record) == []
    for b in BASES:
        shots = {int(k): v for k, v in record["bases"][b]["shots"].items()}
        all_shots = {u for ids in shots[max(KS)].values() for u in ids}
        scores = [manifest[f"{b}_k{k}"]["all"]["score_units"] for k in KS]
        assert all(s == scores[0] for s in scores)
        assert scores[0] == sorted(set(base[b]["all"]["score_units"]) - all_shots)
        assert not set(scores[0]) & all_shots
        assert manifest[f"{b}_k0"]["all"]["train_units"] == base[b]["all"]["train_units"]
        trains = [set(manifest[f"{b}_k{k}"]["all"]["train_units"]) for k in KS]
        assert all(a < c for a, c in zip(trains, trains[1:]))
        for k in KS[1:]:
            for parent, ids in shots[k].items():
                assert len(ids) == k and ids == shots[max(KS)][parent][:k]
            assert trains[KS.index(k)] - trains[0] == {u for ids in shots[k].values() for u in ids}
        # Every score parent contributes k shots, and the shots are main units with one action.
        units = fewshot["units"].set_index("unit_id")
        assert set(shots[max(KS)]) == set(units.loc[base[b]["all"]["score_units"], "parent"])
        assert (units.loc[sorted(all_shots), "n_actions"] == 1).all()
        assert all_shots <= set(base[b]["all"]["main_units"])


def test_check_reports_a_broken_split(fewshot):
    """The check is not vacuous: a shot on the score side and a missing shot are found."""
    manifest = json.loads(json.dumps(fewshot["manifest"]))
    entry = manifest["heldout_size_k2"]["all"]
    shot = fewshot["record"]["bases"]["heldout_size"]["shots"]["2"]
    first = sorted(shot)[0]
    moved = shot[first][0]
    entry["train_units"].remove(moved)
    entry["score_units"] = sorted(entry["score_units"] + [moved])
    problems = MS.check(fewshot["units"], manifest, fewshot["base"], fewshot["record"])
    assert any("heldout_size_k2: the score side is not the evaluation units" in p for p in problems)
    assert any("shot(s) on the score side" in p for p in problems)
    assert any("heldout_size_k2: the training side is not the base training side plus the shots of k" in p for p in problems)


def test_pool_too_small_is_an_error(fewshot):
    units, base = fewshot["units"], fewshot["base"]
    with pytest.raises(MS.FewshotError, match="fewer than k = 8"):
        MS.derive(units, base, {"splits": {"new_family": {"train": {"family": "fakeia"}, "inner": "parents"}}}, ("new_family",), (0, 8), 0)


def test_script_is_deterministic(pipeline, tmp_path):
    """Two runs of the script give byte-identical split and shots files."""
    cfg_file = tmp_path / "config.yaml"
    cfg = {k: v for k, v in pipeline.items() if k != "config_path"}
    cfg_file.write_text(yaml.safe_dump(cfg, sort_keys=True))
    outs = []
    for run in ("a", "b"):
        out, shots = tmp_path / f"{run}.yaml", tmp_path / f"{run}.json"
        assert MS.main(["write", "--config", str(cfg_file), "--ks", ",".join(map(str, KS)), "--out", str(out), "--shots", str(shots)]) == 0
        outs.append((out.read_bytes(), shots.read_bytes()))
    assert outs[0] == outs[1]
    loaded = yaml.safe_load(outs[0][0])
    assert sorted(loaded["splits"]) == sorted(f"{b}_k{k}" for b in BASES for k in KS)
    # The evaluation list is shared across k through a YAML alias and loads as equal lists.
    lists = [loaded["splits"][f"new_family_k{k}"]["score"]["unit_id"]["in"] for k in KS]
    assert all(x == lists[0] for x in lists)


# -- firewall --------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["gbdt", "action_mean"])
def test_method_on_a_derived_split_never_reads_a_score_label(fewshot, method, transition_table):
    """The firewall pattern of tests/test_forkcast.py on one derived split: NaN in every
    label column of the score units, and in every label column of the transitions
    whose destination is not a training target, changes no byte of the file."""
    cfg, units, manifest = fewshot["cfg"], fewshot["units"], fewshot["manifest"]
    split = "heldout_size_k2"
    entry = manifest[split]["all"]
    path = P.prediction_path(cfg, split, method, "all")
    run_method(cfg, method, split, "all")
    first = path.read_bytes()
    blanked = units.copy()
    score = blanked["unit_id"].isin(entry["score_units"])
    for col in P.DROPPED_UNIT_COLUMNS:
        if blanked[col].dtype.kind == "f":
            blanked.loc[score, col] = np.nan
    trans = transition_table.copy()
    off_target = ~trans["dst_node"].isin(set(entry["train_targets"]))
    assert off_target.any()
    for col in P.DROPPED_TRANSITION_COLUMNS:
        if trans[col].dtype.kind == "f":
            trans.loc[off_target, col] = np.nan
    run_method(cfg, method, split, "all", units=blanked, transitions=trans, manifest=manifest)
    assert path.read_bytes() == first
    meta = json.loads(P.sidecar_path(cfg, split, method, "all").read_text())
    assert meta["n_train_units"] == len(entry["train_units"])


# -- table -----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def t2f(fewshot):
    cfg = fewshot["cfg"]
    for k in KS:
        run_method(cfg, "parent_copy", f"heldout_size_k{k}", "all")
        run_method(cfg, "gbdt", f"heldout_size_k{k}", "all")
    paths = T2F.write_t2f(cfg)
    cells = read_csv(paths["csv"], CELL_SCHEMA)
    return cfg, paths, cells


def _cell(cells, block, row, col):
    sub = cells[(cells["block"] == block) & (cells["row"] == row) & (cells["column"] == col)]
    assert len(sub) == 1, (block, row, col)
    return sub.iloc[0]


def test_t2f_renders_with_parent_copy_and_gbdt(t2f, fewshot):
    cfg, paths, cells = t2f
    assert paths["md"].startswith(cfg["tables"]["t2f_out_dir"])
    meta = json.loads(open(paths["meta"]).read())
    assert sorted(meta["fewshot_decisions"]) == sorted(f"K{i}" for i in range(1, 11))
    md = open(paths["md"]).read()
    assert "`heldout_size_k4`" in md
    for b in BASES:
        assert f"`{b}`" in md
    for k in KS:
        col = f"k = {k}"
        for m in ("parent_copy", "gbdt"):
            c = _cell(cells, "mae:heldout_size", m, col)
            assert c["status"] in ("ok", "too_few_parents") and np.isfinite(c["value"])
        assert _cell(cells, "mae:heldout_size", "tabpfn", col)["status"] == "no_method_output"
        assert _cell(cells, "mae:heldout_size", "latent_wm", col)["status"] == "no_method_output"
        assert _cell(cells, "mae:new_family", "gbdt", col)["status"] == "no_method_output"
        assert _cell(cells, "diff_m:heldout_size", "tabpfn minus gbdt", col)["status"] == "no_method_output"
        nf = _cell(cells, "mae:heldout_size", "noise floor", col)
        assert nf["value"] == _cell(cells, "mae:heldout_size", "noise floor", "k = 0")["value"]
    # parent_copy predicts 0, so its error is the same on every k: the units are the same.
    values = {_cell(cells, "mae:heldout_size", "parent_copy", f"k = {k}")["value"] for k in KS}
    assert len(values) == 1


def test_t2f_paired_differences_match_the_bootstrap(t2f):
    cfg, _paths, cells = t2f
    datasets = {k: load_split(cfg, f"heldout_size_k{k}") for k in KS}
    units = datasets[0].main_units()

    def series(k, method):
        return M.mae_per_parent(M.scored(datasets[k].frame(method, "d_c4", "one_shot", units)))

    for k in KS[1:]:
        expected = paired_difference(series(k, "gbdt"), series(0, "gbdt"))
        got = _cell(cells, "diff_k:heldout_size", "gbdt: k minus k = 0", f"k = {k}")
        assert got["value"] == pytest.approx(expected["value"], abs=1e-15)
        assert got["n_parents"] == expected["n_parents"]
        assert got["status"] == expected["status"]
        assert _cell(cells, "diff_k:heldout_size", "tabpfn: k minus k = 0", f"k = {k}")["status"] == "no_method_output"
    mae = _cell(cells, "mae:heldout_size", "gbdt", "k = 2")["value"]
    assert mae == pytest.approx(float(series(2, "gbdt").mean()), abs=1e-15)


def test_t2f_skips_a_config_without_derived_splits(pipeline, tmp_path):
    """`table --table all` on a config without derived splits writes nothing."""
    cfg = dict(pipeline)
    cfg["tables"] = {"t2f_out_dir": str(tmp_path)}
    assert T2F.write_t2f(cfg) == {}
    assert not list(tmp_path.iterdir())
