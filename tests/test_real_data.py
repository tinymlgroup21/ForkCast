"""Real-data regression tests (spec section 14, real data area). Skipped when
data/forkcast_db is absent."""

from __future__ import annotations

import math

import pytest

from conftest import real_data
from forkcast_eval.tables_build import build_tables

pytestmark = real_data


@pytest.fixture(scope="module")
def real_build(real_config):
    return build_tables(real_config)


def test_every_appendix_a_count_reproduces(real_build):
    assert real_build.report["count_differences"] == []
    assert real_build.report["anchor_programs_match_appendix_a4"]
    checks = real_build.report["checks"]
    assert checks["node_parent_violations"] == 0
    assert checks["eta0_mismatches"] == 0 and checks["lr_integral_mismatches"] == 0
    assert checks["state_field_order_violations"] == 0 and checks["nll_rows_mean_mismatches"] == 0
    assert checks["visible_nodes_without_folder"] - checks["visible_nodes_without_folder_magnitude_only"] == 16


def test_sealed_leftovers_have_nan_label_columns(real_build, real_config):
    from forkcast_eval.loader import Loader
    from forkcast_eval.registry import load_registry

    u = real_build.unit_table
    registry = load_registry(real_config)
    loader = Loader(real_config, registry)
    sealed = u[u["is_sealed"]]
    with_folder = sealed[[loader.has_folder(p, n) for p, n in zip(sealed["parent"], sealed["unit_id"])]]
    assert len(with_folder) == 106
    assert (with_folder["split"] == "test_A").all()
    label_cols = [c for c in u.columns if c.startswith(("y_", "d_", "acc_", "dacc_", "sn.", "rtn."))]
    assert with_folder[label_cols].isna().all().all()
    assert not with_folder["labelled"].any() and not with_folder["has_replicate"].any()


def test_quantized_endpoint_has_no_state(real_build):
    u = real_build.unit_table
    lab = u[u["labelled"]]
    quant = lab[lab["last_op"] == "quant"]
    assert len(quant) == 1904 and not quant["avail_sn"].any() and quant["sn.probe_nll"].isna().all()
    assert lab.loc[lab["last_op"] != "quant", "avail_sn"].all()
    assert not u["avail_rt0"].any() and not u["avail_rtn"].any()


def test_last_step_measured_unavailable_exactly_through_sealed(real_build):
    u = real_build.unit_table
    lab = u[u["labelled"]]
    assert int((lab["n_sealed_on_path"] > 0).sum()) == 195
    assert ((~lab["avail_last_step_measured"]) == (lab["n_sealed_on_path"] > 0)).all()


def test_appendix_a3_reference_numbers(real_build):
    ref = real_build.report["reference"]
    d = ref["d_c4"]
    for key, value in {"median": 0.1926, "mean": 0.3904, "p10": -0.024, "p90": 1.093, "min": -0.101, "max": 4.952, "top10_threshold": 1.095, "top10_share_of_total": 0.444}.items():
        assert math.isclose(d[key], value, abs_tol=0.0005), (key, d[key])
    assert d["top10_units"] == 432 and math.isclose(d["share_above_zero"], 0.83, abs_tol=0.005)
    se = ref["d_c4_se"]
    for key, value in {"median": 0.0032, "mean": 0.0131, "p10": 0.0007, "p90": 0.0171}.items():
        assert math.isclose(se[key], value, abs_tol=0.0005), (key, se[key])
    by_op = ref["d_c4_by_last_op"]
    for op, (median, mean) in {"prune": (0.544, 0.822), "quant": (0.165, 0.366), "train": (0.081, 0.184)}.items():
        assert math.isclose(by_op[op]["median"], median, abs_tol=0.0005)
        assert math.isclose(by_op[op]["mean"], mean, abs_tol=0.0005)


def test_appendix_a5_gpu_seconds_pythia(real_build):
    gpu = real_build.report["reference"]["gpu_seconds_median_by_size"]
    expected = {
        "70m": {"wanda": 1.1, "sparsegpt": 2.9, "gptq": 3.8, "rtn": 0.2, "ft": 263, "lora": 279, "cpt": 263},
        "160m": {"wanda": 3.1, "sparsegpt": 9.0, "gptq": 11.7, "rtn": 0.2, "ft": 553, "lora": 612, "cpt": 554},
        "410m": {"wanda": 9.4, "sparsegpt": 25.8, "gptq": 33.2, "rtn": 0.3, "ft": 1325, "lora": 1487, "cpt": 1328},
    }
    for size, row in expected.items():
        for method, value in row.items():
            tol = 1.0 if value >= 100 else 0.15
            assert math.isclose(gpu[size][method], value, abs_tol=tol), (size, method, gpu[size][method])


@pytest.fixture(scope="module")
def real_pipeline(real_config, real_build):
    from forkcast_eval import noise as N
    from forkcast_eval.splits import build_splits, write_splits
    from forkcast_eval.tables_build import write_build_outputs

    write_build_outputs(real_config, real_build)
    write_splits(real_config, build_splits(real_config, real_build.unit_table), real_build.unit_table)
    N.run_noise(real_config)
    return real_config


def test_heldout_seed_regression_numbers(real_pipeline):
    import json

    import pandas as pd

    from forkcast_eval.methods.base import run_method
    from forkcast_eval.predictions import prediction_path, read_predictions

    cfg = real_pipeline
    units = pd.read_parquet(f"{cfg['results_root']}/data/unit_table.parquet", columns=["unit_id", "parent", "d_c4"]).set_index("unit_id")
    entry = json.load(open(f"{cfg['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    expected = {
        "parent_copy": {"all": (0.3979, 0.3979, 720), "main": (0.3990, None, 672)},
        "program_mean": {"all": (0.2594, 0.2618, 582), "main": (0.2611, None, 541)},
        "lookup": {"all": (0.0653, 0.0667, 396), "main": (0.0649, None, 358)},
        "action_mean": {"all": (0.3133, None, 720)},
    }
    for method, blocks in expected.items():
        run_method(cfg, method, "heldout_seed", "all")
        p = read_predictions(prediction_path(cfg, "heldout_seed", method, "all"))
        p = p[(p["target"] == "d_c4") & (p["mode"] == "one_shot")].set_index("unit_id")
        for block, (per_parent, pooled, covered) in blocks.items():
            ids = entry["score_units"] if block == "all" else entry["main_units"]
            q = p.loc[ids]
            q = q[q["available"]]
            err = (q["pred"] - units.loc[q.index, "d_c4"]).abs()
            assert len(q) == covered, (method, block)
            assert round(float(err.groupby(units.loc[q.index, "parent"]).mean().mean()), 4) == per_parent, (method, block)
            if pooled is not None:
                assert round(float(err.mean()), 4) == pooled, (method, block)


def test_unit_and_transition_sizes(real_build):
    assert len(real_build.unit_table) == 12066
    assert len(real_build.transition_table) == 16583
    t = real_build.transition_table
    assert int(t["dst_sealed"].sum()) == 16583 - 8327
    assert int((t["dst_labelled"]).sum()) == 6047
