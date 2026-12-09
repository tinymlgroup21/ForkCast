"""Unit table and transition table tests (spec sections 3 and 14)."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
import yaml

import make_synthetic as S
from conftest import fixture_config_dict
from forkcast_eval.config import validate_config
from forkcast_eval.loader import RUNTIME_FIELDS, STATE_FIELDS, TASKS, TEXT_SET_NAMES
from forkcast_eval.tableio import frame_hash, read_csv, read_parquet
from forkcast_eval.tables_build import (
    ANCHOR_PROGRAMS_A4, TRANSITION_COLUMNS, UNIT_COLUMNS, UNIT_SCHEMA, CountDriftError, build_tables,
    write_build_outputs,
)


def _keys_by_program_json() -> dict[str, list[str]]:
    out = {}
    for keys, _ in S.ANCHORS and [(k, "") for k in S.ANCHORS] + S.EXTRAS + S.SET_EXTRAS:
        out[S.program_json(keys)] = keys
    return out


KEYS = _keys_by_program_json()


def _expected_unit_columns() -> list[str]:
    """Spec section 3.1, written out independently of the package."""
    cols = ["unit_id", "parent", "family", "model_family", "params_nominal", "params_exact", "size_label",
            "seed", "stage", "stage_frac", "stage_step", "split", "is_sealed",
            "program_json", "n_actions", "path_json"]
    cols += [f"a{k}_{x}" for k in range(1, 5) for x in ("op", "method", "kind")]
    cols += [f"a{k}_{x}" for k in range(1, 5) for x in ("sparsity", "bits", "budget", "rank", "r")]
    cols += [f"a{k}_is_nm" for k in range(1, 5)]
    cols += ["last_op", "last_method", "final_sparsity", "final_bits", "target_key", "is_anchor", "program_seen_any"]
    for s in TEXT_SET_NAMES:
        cols += [f"y0_{s}", f"y_{s}", f"d_{s}", f"d_{s}_se", f"avail_d_{s}"]
    for t in TASKS:
        cols += [f"acc0_{t}", f"acc_{t}", f"dacc_{t}", f"avail_acc_{t}"]
    cols += [f"s0.{f}" for f in STATE_FIELDS] + [f"sn.{f}" for f in STATE_FIELDS] + ["avail_sn"]
    cols += [f"rt0.{f}" for f in RUNTIME_FIELDS] + [f"rtn.{f}" for f in RUNTIME_FIELDS] + ["avail_rt0", "avail_rtn"]
    cols += ["h.tokens_seen", "h.tokens_seen_source", "h.current_lr", "h.eta0", "h.eta0_source",
             "h.steps_since_parent", "h.tokens_since_parent", "h.lr_integral_since_parent",
             "h.has_mask", "h.has_quant", "h.cur_sparsity", "h.cur_bits"]
    cols += ["labelled", "tag_cpt", "tag_magnitude", "n_sealed_on_path", "avail_last_step_measured", "has_replicate"]
    cols += [f"d_{s}_rep" for s in TEXT_SET_NAMES] + ["gpu_seconds_path", "avail_gpu_seconds_path"]
    return cols


def test_unit_table_columns(unit_table):
    expected = _expected_unit_columns()
    assert list(unit_table.columns) == expected
    assert len(expected) == 296
    assert UNIT_COLUMNS == expected


def test_transition_table_columns(transition_table):
    assert list(transition_table.columns) == TRANSITION_COLUMNS
    assert len(TRANSITION_COLUMNS) == 249
    for col in ("src_sealed", "dst_sealed", "src_labelled", "dst_labelled", "tag_cpt_edge", "tag_cpt_upstream"):
        assert transition_table[col].dtype == bool


def test_row_counts_match_generator(unit_table, transition_table, registry):
    n_units = sum(len(S.programs_for(p["id"])) for p in S.parent_records())
    assert len(unit_table) == n_units == len(registry.units)
    assert len(transition_table) == len(registry.nodes)
    assert unit_table["unit_id"].is_monotonic_increasing
    assert transition_table["edge_id"].is_monotonic_increasing


def test_dtypes(unit_table):
    assert unit_table["seed"].dtype.name == "Int64" and unit_table["stage_step"].dtype.name == "Int64"
    assert unit_table["params_exact"].dtype.name == "Int64" and unit_table["final_bits"].dtype.name == "Int64"
    assert unit_table["d_c4"].dtype == float and unit_table["labelled"].dtype == bool
    assert pd.api.types.is_string_dtype(unit_table["program_json"])
    assert (unit_table.loc[unit_table["n_actions"] == 1, "a2_op"] == "").all(), "absent strings are empty, not missing"
    other = unit_table[unit_table["parent"] == S.OTHER_PARENT]
    assert other["seed"].isna().all() and other["stage_step"].isna().all() and other["stage_frac"].isna().all()
    assert (unit_table.loc[unit_table["family"] == S.FAMILY, "stage_step"].isin([100, 200])).all()


def test_labelled_flags(unit_table):
    lab = unit_table[unit_table["labelled"]]
    dev = unit_table[unit_table["split"].isin(["train", "val"])]
    assert len(lab) == len(dev) - int(dev["tag_magnitude"].sum())
    assert not unit_table.loc[unit_table["is_sealed"], "labelled"].any()
    mag = unit_table[unit_table["tag_magnitude"]]
    assert len(mag) == 9 and not mag["labelled"].any() and mag["d_c4"].isna().all()
    test_e = unit_table[unit_table["split"] == "test_E"]
    assert len(test_e) == 9 and test_e["is_sealed"].all() and not test_e["labelled"].any()


def test_effects_match_closed_form(unit_table):
    lab = unit_table[unit_table["labelled"]]
    for _, row in lab.iterrows():
        keys = KEYS[row["program_json"]]
        for s in TEXT_SET_NAMES:
            assert math.isclose(row[f"d_{s}"], S.effect(row["parent"], keys, s), abs_tol=1e-9), (row["unit_id"], s)
            assert math.isclose(row[f"y0_{s}"], S.root_nll(row["parent"])[s], abs_tol=1e-12)
            assert math.isclose(row[f"y_{s}"] - row[f"y0_{s}"], row[f"d_{s}"], abs_tol=1e-12)
            assert row[f"avail_d_{s}"]


def test_paired_standard_error(unit_table, loader):
    lab = unit_table[unit_table["labelled"]].head(40)
    for _, row in lab.iterrows():
        rec = loader.node(row["parent"], row["unit_id"])
        root = loader.root(row["parent"])
        for s in TEXT_SET_NAMES:
            diff = rec.nll_rows(s) - root.nll_rows(s)
            expected = np.std(diff, ddof=1) / math.sqrt(diff.size)
            assert math.isclose(row[f"d_{s}_se"], expected, rel_tol=1e-9)
            assert row[f"d_{s}_se"] > 0
    assert unit_table.loc[~unit_table["labelled"], "d_c4_se"].isna().all()


def test_program_columns(unit_table):
    parent = S.SET_PARENT
    three = unit_table[(unit_table["parent"] == parent) & (unit_table["program_json"] == S.program_json(["sgpt50", "lora16", "gptq4"]))].iloc[0]
    assert three["n_actions"] == 3
    assert (three["a1_op"], three["a1_method"], three["a1_sparsity"]) == ("prune", "sparsegpt", 0.5)
    assert (three["a2_op"], three["a2_method"], three["a2_kind"], three["a2_rank"], three["a2_budget"]) == ("train", "lora", "lora", 16.0, 1.0)
    assert (three["a3_op"], three["a3_method"], three["a3_bits"]) == ("quant", "gptq", 4.0)
    assert three["a4_op"] == "" and math.isnan(three["a4_bits"]) and not three["a4_is_nm"]
    assert (three["last_op"], three["last_method"], three["final_sparsity"], three["final_bits"], three["target_key"]) == ("quant", "gptq", "0.5", 4, "0.5|4")
    assert three["h.has_mask"] and three["h.has_quant"] and three["h.cur_sparsity"] == "0.5" and three["h.cur_bits"] == 4
    nm = unit_table[(unit_table["parent"] == parent) & (unit_table["program_json"] == S.program_json(["sgpt24"]))].iloc[0]
    assert nm["a1_is_nm"] and nm["a1_sparsity"] == 0.5 and nm["final_sparsity"] == "2:4" and nm["target_key"] == "2:4|16"
    ft = unit_table[(unit_table["parent"] == parent) & (unit_table["program_json"] == S.program_json(["ft01"]))].iloc[0]
    assert ft["a1_r"] == 0.1 and ft["a1_method"] == "ft" and ft["final_bits"] == 16 and ft["target_key"] == "0|16"
    assert json.loads(ft["path_json"]) == [S.node_id(parent, ["ft01"])]


def test_anchor_and_seen_flags(unit_table):
    anchors = unit_table[unit_table["is_anchor"]]
    assert len(anchors) == 12 * 9
    assert set(anchors["program_json"]) == set(ANCHOR_PROGRAMS_A4)
    assert anchors["program_seen_any"].all()
    swap = unit_table[unit_table["program_json"] == S.program_json(["lora16", "wanda50"])]
    assert len(swap) == 8 and (swap["split"] == "val").all() and not swap["program_seen_any"].any()
    qp = unit_table[unit_table["program_json"] == S.program_json(["rtn4", "wanda50"])]
    assert qp["program_seen_any"].all(), "a train unit of this program exists on other parents"


def test_tags_and_sealed_path(unit_table):
    parent = S.SET_PARENT
    rows = unit_table[unit_table["parent"] == parent].set_index("program_json")
    through = rows.loc[S.program_json(["sgpt50", "gptq4"])]
    assert through["labelled"] and through["n_sealed_on_path"] == 1 and not through["avail_last_step_measured"]
    assert not through["avail_gpu_seconds_path"] and math.isnan(through["gpu_seconds_path"])
    three = rows.loc[S.program_json(["sgpt50", "lora16", "gptq4"])]
    assert three["n_sealed_on_path"] == 1 and not three["avail_last_step_measured"]
    clean = rows.loc[S.program_json(["wanda50", "lora16"])]
    assert clean["n_sealed_on_path"] == 0 and clean["avail_last_step_measured"] and clean["avail_gpu_seconds_path"]
    single = rows.loc[S.program_json(["rtn4"])]
    assert single["avail_last_step_measured"]
    cpt = rows.loc[S.program_json(["cpt", "wanda50"])]
    assert cpt["tag_cpt"] and not rows.loc[S.program_json(["wanda50"])]["tag_cpt"]
    sealed = rows.loc[S.program_json(["sgpt50"])]
    assert sealed["is_sealed"] and not sealed["labelled"] and math.isnan(sealed["d_c4"]) and math.isnan(sealed["sn.probe_nll"])
    assert not sealed["avail_last_step_measured"] and sealed["n_sealed_on_path"] == 0


def test_gpu_seconds_path(unit_table, loader):
    parent = S.SET_PARENT
    row = unit_table[(unit_table["parent"] == parent) & (unit_table["program_json"] == S.program_json(["wanda50", "lora16"]))].iloc[0]
    total = 0.0
    for nid in json.loads(row["path_json"]):
        total += sum(loader.node(parent, nid).node["gpu_seconds"].values())
    assert math.isclose(row["gpu_seconds_path"], total)


def test_state_downstream_runtime(unit_table):
    lab = unit_table[unit_table["labelled"]]
    assert lab["avail_sn"].all(), "the fixture has state on every node, quantized included"
    assert lab["avail_rt0"].all() and lab["avail_rtn"].all()
    assert unit_table["avail_rt0"].all()
    assert not unit_table.loc[~unit_table["labelled"], "avail_rtn"].any()
    assert lab[[f"avail_acc_{t}" for t in TASKS]].all().all()
    row = lab.iloc[0]
    keys = KEYS[row["program_json"]]
    state = S.state_from_blocks(row["parent"], keys, row["y_c4"])
    for f in STATE_FIELDS[:12]:
        assert math.isclose(row[f"sn.{f}"], state[f], rel_tol=1e-9)
    root_state = S.state_from_blocks(row["parent"], [], row["y0_c4"])
    assert math.isclose(row["s0.probe_nll"], root_state["probe_nll"])
    assert math.isclose(row["dacc_piqa"], row["acc_piqa"] - row["acc0_piqa"])


def test_candidate_sets_on_the_set_parent(unit_table):
    main = unit_table[(unit_table["parent"] == S.SET_PARENT) & unit_table["labelled"] & ~unit_table["tag_cpt"]]
    sizes = main.groupby("target_key").size()
    assert sizes["0|4"] == 4 and sizes["2:4|16"] == 2
    d = main.set_index("program_json")["d_c4"]
    assert math.isclose(d[S.program_json(["gptq4"])] - d[S.program_json(["rtn4"])], S.TIE_DELTA, abs_tol=1e-9)


def test_replicates(unit_table):
    lab = unit_table[unit_table["labelled"]]
    seed1 = lab["parent"].str.contains("seed1")
    assert lab.loc[seed1, "has_replicate"].all()
    assert not lab.loc[~seed1, "has_replicate"].any()
    for _, row in lab[seed1].head(20).iterrows():
        keys = KEYS[row["program_json"]]
        for s in TEXT_SET_NAMES:
            assert math.isclose(row[f"d_{s}_rep"], S.replicate_effect(row["parent"], keys, s), abs_tol=1e-9)
    assert lab.loc[~seed1, "d_c4_rep"].isna().all()


def test_transition_rows(transition_table, unit_table):
    t = transition_table
    parent = S.SET_PARENT
    tp = t[t["parent"] == parent].set_index("dst_node")
    sealed = S.node_id(parent, ["sgpt50"])
    row = tp.loc[sealed]
    assert row["dst_sealed"] and not row["dst_labelled"] and row["src_node"] == "root" and row["k"] == 1
    assert math.isnan(row["dst.nll_c4"]) and math.isnan(row["dst.probe_nll"]) and math.isnan(row["d_step_c4"])
    assert row["dst_is_endpoint"] and row["dst_unit_split"] == "test_A"
    assert row["splits_through_dst"] == "test_A|train"
    assert row["check_json"] == "" and math.isnan(row["gpu_seconds_action"])
    child = tp.loc[S.node_id(parent, ["sgpt50", "gptq4"])]
    assert child["src_sealed"] and not child["src_labelled"] and child["src_node"] == sealed
    assert math.isnan(child["src.nll_c4"]) and not child["avail_src_state"] and child["dst_labelled"]
    assert math.isfinite(child["d_cum_c4"]) and math.isnan(child["d_step_c4"])
    internal = tp.loc[S.node_id(parent, ["sgpt50", "lora16"])]
    assert not internal["dst_is_endpoint"] and internal["dst_unit_split"] == "" and internal["avail_dst_state"]
    assert not internal["avail_dst_acc"] and internal["avail_dst_nll"]
    assert internal["steps"] == 256 and internal["keep_mask"] and math.isclose(internal["eta0"], S.ETA0["10m"])
    assert internal["kind"] == "lora" and internal["op"] == "train" and internal["rank"] == 16
    assert internal["prefix_json"] == S.program_json(["sgpt50", "lora16"])
    assert internal["h.steps_since_parent"] == 256 and internal["h.cur_sparsity"] == "0.5"
    cpt_edge = tp.loc[S.node_id(parent, ["cpt", "wanda50"])]
    assert not cpt_edge["tag_cpt_edge"] and cpt_edge["tag_cpt_upstream"]
    assert tp.loc[S.node_id(parent, ["cpt"])]["tag_cpt_edge"]
    assert tp["edge_id"].str.startswith(f"{parent}/").all()


def test_step_effects_sum_to_cumulative(transition_table):
    t = transition_table
    by_dst = t.set_index("dst_node")
    checked = 0
    for _, row in t[t["dst_labelled"] & t["src_labelled"]].iterrows():
        upstream = 0.0 if row["src_node"] == "root" else by_dst.loc[row["src_node"], "d_cum_c4"]
        if math.isnan(upstream):
            continue
        assert math.isclose(row["d_step_c4"] + upstream, row["d_cum_c4"], abs_tol=1e-9)
        checked += 1
    assert checked > 50


def test_report_counts(built, registry):
    c = built.report["counts"]
    assert c["parents_with_folder"] == 9
    assert c["units_by_split"]["total"] == len(registry.units)
    assert c["labelled_train_val"] == int(built.unit_table["labelled"].sum())
    assert c["sealed_nodes_with_folder"] == 4 and c["sealed_replicate_twins"] == 4
    assert c["labelled_units_through_sealed"] == 18
    assert c["anchor_programs"] == 12 and built.report["anchor_programs_match_appendix_a4"]
    assert c["replicate_parents"] == 4
    assert c["replicate_pairs_usable"] == c["folders_replicate"] - c["sealed_replicate_twins"]
    assert c["swapped_pairs"] == 8 and c["swapped_pairs_by_kind"] == {"prune_lora": 8}
    # The set parent and the otherfam parent each have a target 0|4 set of size 4.
    assert c["candidate_sets_main"]["size_hist"]["4"] == 2
    assert c["distinct_targets"] == 5
    checks = built.report["checks"]
    assert checks["node_parent_violations"] == 0 and checks["eta0_mismatches"] == 0
    assert checks["lr_integral_mismatches"] == 0 and checks["state_field_order_violations"] == 0
    assert checks["visible_nodes_without_folder"] == 9 == checks["visible_nodes_without_folder_magnitude_only"]
    assert checks["nll_rows_mean_mismatches"] == 0


def test_build_is_deterministic(fixture_config, built):
    again = build_tables(fixture_config)
    assert frame_hash(again.unit_table, UNIT_SCHEMA) == frame_hash(built.unit_table, UNIT_SCHEMA)
    pd.testing.assert_frame_equal(again.transition_table, built.transition_table)


def test_write_outputs_round_trip(fixture_config, built, tmp_path):
    cfg = dict(fixture_config, results_root=str(tmp_path))
    paths = write_build_outputs(cfg, built)
    assert paths["unit_table_hash"] == frame_hash(built.unit_table, UNIT_SCHEMA)
    back = read_parquet(paths["unit_table"])
    pd.testing.assert_frame_equal(back, built.unit_table)
    csv_back = read_csv(tmp_path / "data" / "unit_table.csv", UNIT_SCHEMA)
    assert list(csv_back.columns) == UNIT_COLUMNS
    pd.testing.assert_frame_equal(csv_back, built.unit_table, check_dtype=False, atol=0, rtol=0)
    report = json.loads((tmp_path / "data" / "build_report.json").read_text())
    assert report["meta"]["unit_table_hash"] == paths["unit_table_hash"]


def test_count_drift_is_an_error(fixture_root, tmp_path):
    expected = tmp_path / "expected.yaml"
    expected.write_text(yaml.safe_dump({"counts": {"parents_with_folder": 8, "anchor_programs": 12}}))
    cfg = fixture_config_dict(fixture_root, tmp_path / "r", registry={"expected_counts": str(expected)})
    with pytest.raises(CountDriftError, match="parents_with_folder"):
        build_tables(cfg)
    cfg = fixture_config_dict(fixture_root, tmp_path / "r", registry={"expected_counts": str(expected), "allow_count_drift": True})
    result = build_tables(cfg)
    assert result.report["count_differences"] == [{"key": "parents_with_folder", "expected": 8, "observed": 9}]


def test_cli_refuses_a_data_root_under_tests(fixture_config):
    with pytest.raises(ValueError, match="tests"):
        validate_config(fixture_config, cli=True)
