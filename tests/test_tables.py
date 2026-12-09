"""Table rendering tests (spec section 14, tables area): T1 and T1b on the fixture."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import make_synthetic as S
from conftest import REPO_ROOT, fixture_config_dict
from forkcast_eval.tableio import read_csv
from forkcast_eval.tables.render import CELL_SCHEMA, Cell, Table, cell_text, write_table
from forkcast_eval.tables.t1_summary import T1_COLUMNS, build_t1, build_t1b, write_t1, write_t1b
from forkcast_eval.tables_build import write_build_outputs

SPLITS_YAML = REPO_ROOT / "tests" / "fixtures" / "splits_synthetic.yaml"


@pytest.fixture(scope="module")
def table_env(fixture_root, tmp_path_factory, built, registry, loader):
    from forkcast_eval import noise as N
    from forkcast_eval.splits import build_splits, write_splits

    results = tmp_path_factory.mktemp("tables")
    cfg = fixture_config_dict(fixture_root, results, splits={"config": str(SPLITS_YAML)},
                              noise={"triple_draws": 1000, "bootstrap_resamples": 200})
    write_build_outputs(cfg, built)
    write_splits(cfg, build_splits(cfg, built.unit_table), built.unit_table)
    N.run_noise(cfg, registry, loader)
    return cfg


def test_cell_text_and_status():
    assert cell_text(Cell("b", "r", "c", value=0.12345)) == "0.1235"
    assert cell_text(Cell("b", "r", "c", value=0.1, ci_low=0.05, ci_high=0.2)) == "0.1000 [0.0500, 0.2000]"
    assert cell_text(Cell("b", "r", "c", value=1234, kind="count")) == "1,234"
    assert cell_text(Cell("b", "r", "c", status="no_data")) == "n/a (no_data)"
    assert cell_text(Cell("b", "r", "c", value=0.5, coverage="3 of 4")) == "0.5000 (3 of 4)"
    with pytest.raises(ValueError):
        Cell("b", "r", "c", status="whatever")


def test_write_table_round_trip(table_env, tmp_path):
    cfg = dict(table_env, results_root=str(tmp_path))
    table = Table(name="T0_test", title="Test table", header=["line one"], notes=["a note"])
    table.add(Cell("main", "row a", "col 1", value=1.5, n_units=3, n_parents=2))
    table.add(Cell("main", "row a", "col 2", status="no_method_output"))
    table.add(Cell("main", "row b", "col 1", value=2.5, ci_low=2.0, ci_high=3.0, config_hash="abc"))
    paths = write_table(cfg, table)
    df = read_csv(paths["csv"], CELL_SCHEMA)
    assert list(df["row"]) == ["row a", "row a", "row b"] and list(df["status"]) == ["ok", "no_method_output", "ok"]
    assert df.loc[1, "text"] == "n/a (no_method_output)" and df.loc[2, "config_hash"] == "abc"
    md = open(paths["md"]).read()
    assert "| row a | 1.5000 | n/a (no_method_output) |" in md and "- line one" in md and "- a note" in md
    meta = json.load(open(paths["meta"]))
    assert meta["label_version"] == "v2" and "unit_table_hash" in meta and "splits_manifest_hash" in meta


def test_t1_rows_and_columns(table_env):
    table = build_t1(table_env)
    rows = {c.row for c in table.cells}
    assert rows == {"heldout_seed", "new_programs", "new_programs_other", "heldout_stage", "heldout_stage_b", "heldout_size", "new_family", "loso/seed1", "loso/seed2"}
    cols = {c.column for c in table.cells}
    assert cols == set(T1_COLUMNS)
    by = {(c.row, c.column): c for c in table.cells}
    hs = by[("heldout_seed", "Score units")]
    # Four seed-2 parents with 16 val units each, minus the unlabelled magnitude unit.
    assert hs.value == 4 * 15 and hs.kind == "count"
    assert by[("heldout_seed", "Replicate pairs on the score parents")].value == 0, "seed-2 parents have no replicates"
    assert by[("loso/seed1", "Replicate pairs on the score parents")].value > 0
    floor = by[("heldout_seed", "Noise floor of the split")]
    assert floor.status == "ok" and math.isclose(floor.value, S.REPLICATE_DELTA, abs_tol=1e-9) and floor.n_parents == 4
    assert by[("heldout_seed", "Swapped-order pairs")].value == 4
    assert by[("heldout_seed", "Units without labels")].value == 4, "one magnitude unit per score parent"
    assert any("429" in line for line in table.header) and any("Runtime" in line for line in table.header)


def test_t1b_blocks(table_env):
    table = build_t1b(table_env)
    blocks = {c.block for c in table.cells}
    assert blocks == {"d_c4", "d_fwe", "d_wiki26", "d_wikitext"}
    by = {(c.block, c.row, c.column): c for c in table.cells}
    all_c4 = by[("d_c4", "All", "Mean absolute difference, per parent")]
    assert math.isclose(all_c4.value, S.REPLICATE_DELTA, abs_tol=1e-9) and all_c4.status == "ok"
    assert by[("d_c4", "All", "Pairs")].kind == "count"
    assert by[("d_c4", "All", "Seed spread (reference)")].status == "no_data", "two seeds only"
    assert ("d_c4", "By last op: prune", "Pairs") in by
    assert ("d_c4", "By size and stage: 10m/step100", "Pairs") in by
    assert ("d_wikitext", "By effect decile: 10", "Pairs") in by


def test_t2_parent_copy_cell_is_the_mean_absolute_effect(pipeline, unit_table):
    import shutil

    from forkcast_eval.methods.base import run_method
    from forkcast_eval.tables.t2_accuracy import build_t2, write_t2

    for method in ("parent_copy", "program_mean", "lookup"):
        run_method(pipeline, method, "heldout_seed", "all")
    run_method(pipeline, "parent_copy", "new_programs", "all")
    run_method(pipeline, "program_mean", "new_programs", "all")
    table, rows = build_t2(pipeline)
    by = {(c.block, c.row, c.column): c for c in table.cells}
    manifest = json.load(open(f"{pipeline['results_root']}/data/splits.json"))
    main = unit_table[unit_table["unit_id"].isin(manifest["heldout_seed"]["all"]["main_units"])]
    expected = main.groupby("parent")["d_c4"].apply(lambda s: s.abs().mean()).mean()
    cell = by[("d_c4", "parent_copy", "Held-out seed")]
    assert cell.status == "too_few_parents" and math.isclose(cell.value, expected) and cell.n_parents == 4 and cell.n_units == len(main)
    assert by[("d_c4", "noise floor", "Held-out seed")].status == "ok"
    assert by[("d_c4", "parent_copy", "Leave one seed out")].status == "no_method_output"
    pm = by[("d_c4", "program_mean", "New programs, new")]
    assert pm.status == "no_data" and pm.coverage == "0 of 4"
    assert by[("d_c4", "parent_copy on program_mean units", "New programs, new")].status == "no_data"
    lk = by[("d_c4", "lookup", "Held-out seed")]
    assert lk.status == "no_data" and lk.coverage == f"0 of {len(main)}", "no residual percentiles on a one-seed training side"
    assert by[("d_c4", "parent_copy on lookup units", "Held-out seed")].status == "no_data"
    pm_seed = by[("d_c4", "program_mean", "Held-out seed")]
    assert pm_seed.status == "too_few_parents" and pm_seed.coverage == f"{len(main)} of {len(main)}"
    comp = by[("d_c4", "parent_copy on program_mean units", "Held-out seed")]
    assert math.isclose(comp.value, cell.value)
    sk = by[("skill", "program_mean", "Held-out seed")]
    assert sk.status == "too_few_parents" and 0 < sk.value <= 1
    assert ("cpt", "parent_copy", "Held-out seed") in by
    paths = write_t2(pipeline)
    assert all(Path(p).is_file() for p in paths.values())
    assert any(r["row"] == "parent_copy" for r in rows)


def test_t2s_single_action(pipeline, unit_table):
    from forkcast_eval.methods.base import run_method
    from forkcast_eval.tables.t2s_single_action import build_t2s, write_t2s

    for method in ("parent_copy", "program_mean"):
        run_method(pipeline, method, "heldout_seed", "all")
    table, rows = build_t2s(pipeline)
    by = {(c.block, c.row, c.column): c for c in table.cells}
    manifest = json.load(open(f"{pipeline['results_root']}/data/splits.json"))
    main = unit_table[unit_table["unit_id"].isin(manifest["heldout_seed"]["all"]["main_units"])]
    single = main[main["n_actions"] == 1]
    assert by[("mae", "units", "Held-out seed")].value == len(single)
    cell = by[("mae", "parent_copy", "Held-out seed")]
    assert cell.n_units == len(single) and math.isclose(cell.value, single.groupby("parent")["d_c4"].apply(lambda s: s.abs().mean()).mean())
    tau = by[("tau_parent", "program_mean", "Held-out seed")]
    assert tau.status in ("ok", "too_few_parents") and -1 <= tau.value <= 1
    assert by[("tau_parent", "parent_copy", "Held-out seed")].status == "no_data", "every prediction equal: tau undefined"
    paths = write_t2s(pipeline)
    assert all(Path(p).is_file() for p in paths.values())


def test_t1_and_t1b_render(table_env, tmp_path):
    cfg = dict(table_env, results_root=str(tmp_path))
    import shutil

    shutil.copytree(f"{table_env['results_root']}/data", tmp_path / "data")
    shutil.copytree(f"{table_env['results_root']}/noise", tmp_path / "noise")
    for writer, name in ((write_t1, "T1_dataset_summary"), (write_t1b, "T1b_noise_floor")):
        paths = writer(cfg)
        assert (tmp_path / "tables" / f"{name}.csv").is_file() and (tmp_path / "tables" / f"{name}.md").is_file()
        df = read_csv(paths["csv"], CELL_SCHEMA)
        assert set(df["status"]) <= {"ok", "no_data"}
        assert (df.loc[df["status"] != "ok", "text"].str.startswith("n/a")).all()


# -- W2 and W3 of the table-gaps build: named predicted blocks in T5 and T5b, few-parent values in T8 --

def test_cell_text_few_parents():
    few = Cell("b", "r", "c", value=0.0548, n_parents=3, status="too_few_parents")
    assert cell_text(few) == "n/a (too_few_parents)", "a table without the setting renders as before"
    assert cell_text(few, 3) == "0.0548 (3 parents, no interval)"
    assert cell_text(Cell("b", "r", "c", value=0.0548, n_parents=2, status="too_few_parents"), 3) == "n/a (too_few_parents)"
    assert cell_text(Cell("b", "r", "c", n_parents=4, status="too_few_parents"), 3) == "n/a (too_few_parents)", "no value, nothing shown"
    assert cell_text(Cell("b", "r", "c", value=0.5, n_parents=4, coverage="10 of 12", status="too_few_parents"), 3) == "0.5000 (4 parents, no interval, 10 of 12)"
    for cell in (Cell("b", "r", "c", value=0.1, ci_low=0.05, ci_high=0.2, n_parents=8), Cell("b", "r", "c", status="no_data", n_parents=4),
                 Cell("b", "r", "c", value=12, kind="count", n_parents=4)):
        assert cell_text(cell, 3) == cell_text(cell), "only too_few_parents cells change"


def test_write_table_few_parents_keeps_the_status(table_env, tmp_path):
    cfg = dict(table_env, results_root=str(tmp_path))
    table = Table(name="T0_few", title="Few", show_few_parents=3)
    table.add(Cell("main", "row", "col", value=0.0548, n_parents=3, status="too_few_parents"))
    paths = write_table(cfg, table, out_dir=tmp_path / "elsewhere")
    assert Path(paths["csv"]).parent == tmp_path / "elsewhere" and not (tmp_path / "tables").exists()
    df = read_csv(paths["csv"], CELL_SCHEMA)
    assert df.loc[0, "status"] == "too_few_parents" and math.isclose(df.loc[0, "value"], 0.0548)
    assert df.loc[0, "text"] == "0.0548 (3 parents, no interval)"
    assert "| row | 0.0548 (3 parents, no interval) |" in open(paths["md"]).read()


@pytest.fixture(scope="module")
def t5_env(pipeline, tmp_path_factory):
    """A copy of the fixture results with `parent_copy` and `action_mean` on `heldout_seed` and `loso`,
    the setup of tests/fixtures/make_golden_t5.py."""
    import shutil

    import make_golden_t5 as G5

    root = tmp_path_factory.mktemp("t5") / "results"
    shutil.copytree(pipeline["results_root"], root, ignore=shutil.ignore_patterns("predictions", "models", "tables"))
    cfg = dict(pipeline, results_root=str(root))
    G5.run_methods(cfg)
    return cfg


def _fake_method_file(cfg: dict, method: str) -> dict[str, float]:
    """A one-shot file for `method` on `heldout_seed`: the `action_mean` file with every prediction changed.
    Returns the `d_c4` one-shot predictions by unit."""
    import shutil

    import numpy as np

    from forkcast_eval import predictions as P

    frame = P.read_predictions(P.prediction_path(cfg, "heldout_seed", "action_mean", "all"))
    rng = np.random.default_rng(1)
    shift = frame["pred"] * -0.5 + rng.normal(0, 0.1, len(frame))
    for col in ("pred", "q10", "q90"):
        frame[col] = frame[col] + shift
    out = P.prediction_path(cfg, "heldout_seed", method, "all")
    out.parent.mkdir(parents=True, exist_ok=True)
    from forkcast_eval.tableio import write_csv

    write_csv(frame, out, P.PRED_SCHEMA)
    shutil.copy(P.sidecar_path(cfg, "heldout_seed", "action_mean", "all"), P.sidecar_path(cfg, "heldout_seed", method, "all"))
    sub = frame[(frame["target"] == "d_c4") & (frame["mode"] == "one_shot") & frame["available"]]
    return dict(zip(sub["unit_id"], sub["pred"]))


def test_t5_best_method_blocks_unchanged(t5_env):
    """With the default config the best method's predicted blocks render as commit c455162 did."""
    import make_golden_t5 as G5

    from forkcast_eval.tables.t5_order import DEFAULT_PREDICTED_METHODS, build_t5, build_t5b, predicted_methods

    assert predicted_methods(t5_env) == DEFAULT_PREDICTED_METHODS
    fixtures = REPO_ROOT / "tests" / "fixtures"
    t5, t5b = build_t5(t5_env), build_t5b(t5_env)
    assert G5.blocks_markdown(t5, G5.T5_BLOCKS) == (fixtures / "golden_t5_predicted.md").read_text()
    assert G5.blocks_markdown(t5b, G5.T5B_BLOCKS) == (fixtures / "golden_t5b_predicted.md").read_text()
    for table in (t5, t5b):
        for method in DEFAULT_PREDICTED_METHODS:
            cells = [c for c in table.cells if c.block == f"predicted: {method}"]
            assert len(cells) == 1 and cells[0].status == "no_method_output", "no file, one row"


def test_t5_named_method_block(t5_env, tmp_path):
    import shutil

    from forkcast_eval.analyses import interactions as I
    from forkcast_eval.analyses import order_effects as O
    from forkcast_eval.tables.t5_order import _labelled_main, build_t5, build_t5b

    root = tmp_path / "results"
    shutil.copytree(t5_env["results_root"], root)
    cfg = dict(t5_env, results_root=str(root), tables={"predicted_methods": ["forkcast:effects", "forkcast"]})
    pred = _fake_method_file(cfg, "forkcast:effects")
    lab = _labelled_main(cfg)

    t5 = build_t5(cfg)
    by = {(c.block, c.row, c.column): c for c in t5.cells}
    pairs = O.order_effect_pairs(lab)
    sub = pairs[pairs["row_type"] == "prune then train versus train then prune"]
    expected = O.predicted_summary(O.predicted_omega(sub, pred))
    block = "predicted: forkcast:effects"
    row = "prune then train versus train then prune"
    assert expected["pairs"] > 0
    assert by[(block, row, "Pairs")].value == expected["pairs"]
    assert math.isclose(by[(block, row, "MAE of predicted Omega")].value, expected["mae"])
    assert math.isclose(by[(block, row, "Sign agreement")].value, expected["sign_agreement"])
    assert math.isclose(by[(block, row, "Mean predicted Omega")].value, expected["mean_pred"])
    assert (block + " omega", row, "Mean") in by
    assert t5.block_titles[block] == "Predicted by `forkcast:effects`, pairs with both units scored on `heldout_seed`"
    assert by[("predicted: forkcast", row, "Pairs")].status == "no_method_output"
    assert not any(c.block.startswith("predicted: forkcast:effects:oneshot") for c in t5.cells), "the config list replaces the default"

    t5b = build_t5b(cfg)
    by = {(c.block, c.row, c.column): c for c in t5b.cells}
    triples = I.interaction_triples(lab)
    no_cpt = triples[~triples["with_cpt"]]
    for first, second in (("prune", "quant"), ("prune", "train"), ("train", "quant"), ("train", "prune")):
        sub = no_cpt[(no_cpt["first_op"] == first) & (no_cpt["second_op"] == second)]
        expected = I.predicted_summary(I.predicted_interactions(sub, pred))
        cell = by[("predicted: forkcast:effects", f"{first} then {second}", "Triples")]
        assert cell.value == expected["triples"]
        if expected["triples"]:
            assert math.isclose(by[("predicted: forkcast:effects", f"{first} then {second}", "MAE of predicted I")].value, expected["mae"])
            assert math.isclose(by[("predicted: forkcast:effects", f"{first} then {second}", "Sign agreement")].value, expected["sign_agreement"])
    assert by[("predicted: forkcast", "prune then quant", "Triples")].status == "no_method_output"


def test_t5b_cpt_block_counts_the_cpt_triples(t5_env, tmp_path):
    import shutil

    from forkcast_eval.analyses import interactions as I
    from forkcast_eval.tables.t5_order import _labelled_main, _pred_by_unit, best_full_coverage_method, build_t5b
    from forkcast_eval.tables.common import load_split

    root = tmp_path / "results"
    shutil.copytree(t5_env["results_root"], root)
    cfg = dict(t5_env, results_root=str(root), tables={"predicted_methods": ["forkcast:effects", "forkcast"]})
    pred = _fake_method_file(cfg, "forkcast:effects")
    best, _ = best_full_coverage_method(cfg)
    best_pred = _pred_by_unit(load_split(cfg, "heldout_seed"), best)
    triples = I.interaction_triples(_labelled_main(cfg))
    cpt = triples[triples["with_cpt"]]
    table = build_t5b(cfg)
    by = {(c.block, c.row, c.column): c for c in table.cells}
    total = 0
    for second in ("prune", "quant"):
        sub = cpt[(cpt["first_op"] == "train") & (cpt["second_op"] == second)]
        scored = [all(u in best_pred for u in t) for t in zip(sub["unit_ab"], sub["unit_a"], sub["unit_b"])]
        assert by[("predicted cpt", f"train then {second}", "Triples")].value == sum(scored)
        expected = I.predicted_summary(I.predicted_interactions(sub, pred))
        assert by[("predicted cpt: forkcast:effects", f"train then {second}", "Triples")].value == expected["triples"]
        total += sum(scored)
    assert total > 0, "the fixture has cpt triples on heldout_seed"
    assert by[("predicted cpt: forkcast", "train then prune", "Triples")].status == "no_method_output"


def test_t8_shows_few_parent_values(t5_env, tmp_path):
    import re
    import shutil

    from forkcast_eval.tables.t8_breakdown import SHOW_FEW_PARENTS, build_t8, write_t8

    cfg = dict(t5_env, results_root=str(tmp_path / "results"))
    shutil.copytree(t5_env["results_root"], cfg["results_root"])
    table = build_t8(cfg)
    assert table.show_few_parents == SHOW_FEW_PARENTS == 3
    few = [c for c in table.cells if c.status == "too_few_parents" and c.n_parents is not None and c.n_parents >= 3 and math.isfinite(c.value)]
    fewer = [c for c in table.cells if c.status == "too_few_parents" and c.n_parents is not None and c.n_parents < 3]
    assert few, "the fixture's heldout_seed has 4 parents"
    paths = write_t8(cfg)
    df = read_csv(paths["csv"], CELL_SCHEMA)
    shown = df[df["status"] == "too_few_parents"]
    md = open(paths["md"]).read()
    for _, r in shown.iterrows():
        if pd_notna(r["value"]) and r["n_parents"] >= 3:
            assert re.fullmatch(rf"{r['value']:.4f} \({r['n_parents']} parents, no interval(, .+)?\)", r["text"]), r["text"]
            assert r["text"] in md
        else:
            assert r["text"] == "n/a (too_few_parents)"
    assert len(shown) >= len(few)
    for c in fewer:
        assert cell_text(c, table.show_few_parents) == "n/a (too_few_parents)"


def pd_notna(v) -> bool:
    import pandas as pd

    return bool(pd.notna(v))
