"""Print every row of spec Appendix A and exit with an error on any difference.

Usage, from the repo root inside the forkworld environment:

    python scripts/verify_counts.py [--config configs/default.yaml] [--rebuild]

Integer counts (Appendix A.1 and A.2) come from results/data/build_report.json
and must match configs/expected_counts.yaml exactly. Reference numbers
(Appendix A.3 and A.5) are compared with the tolerances of spec section 14;
an expected counts file may carry its own `reference` block (label version v3).
Rows whose inputs are produced by a later step print `pending`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from forkcast_eval.config import load_config  # noqa: E402
from forkcast_eval.tables_build import _flat, compare_counts  # noqa: E402

# Spec Appendix A.3 and A.5 values that the unit table build can check.
REFERENCE = {
    "d_c4": {"median": 0.1926, "mean": 0.3904, "p10": -0.024, "p90": 1.093, "min": -0.101, "max": 4.952,
             "share_above_zero": 0.83, "top10_share_of_total": 0.444, "top10_units": 432},
    "d_c4_se": {"median": 0.0032, "mean": 0.0131, "p10": 0.0007, "p90": 0.0171},
    "d_c4_by_last_op": {"prune": {"median": 0.544, "mean": 0.822}, "quant": {"median": 0.165, "mean": 0.366},
                        "train": {"median": 0.081, "mean": 0.184}},
    "gpu_seconds_median_by_size": {
        "70m": {"wanda": 1.1, "sparsegpt": 2.9, "gptq": 3.8, "rtn": 0.2, "ft": 263, "lora": 279, "cpt": 263},
        "160m": {"wanda": 3.1, "sparsegpt": 9.0, "gptq": 11.7, "rtn": 0.2, "ft": 553, "lora": 612, "cpt": 554},
        "410m": {"wanda": 9.4, "sparsegpt": 25.8, "gptq": 33.2, "rtn": 0.3, "ft": 1325, "lora": 1487, "cpt": 1328},
        "135m": {"wanda": 9.2, "sparsegpt": 23.3, "gptq": 27.3, "rtn": 0.4, "ft": 1072, "lora": 1300, "cpt": 1059},
        "360m": {"wanda": 18.1, "sparsegpt": 41.5, "gptq": 51.8, "rtn": 0.4, "ft": 1868, "lora": 2208, "cpt": 1887},
        "600m": {"wanda": 23.2, "sparsegpt": 50.1, "gptq": 60.0, "rtn": 0.4, "ft": 3523, "lora": 3747, "cpt": 3534},
    },
}


def tolerance(key: str, expected: float) -> float:
    if key.startswith("gpu_seconds_median_by_size"):
        # The spec medians were taken over every node folder, including the
        # replicate folders and the sealed leftovers. The build report uses the
        # visible labelled non-replicate nodes only (rules 4 and 5). On Pythia
        # the two agree to 0.1 second. On the three non-Pythia parents the
        # samples are small and the medians move by up to 1.3 seconds for
        # compression and 10 seconds for training.
        non_pythia = any(f".{s}." in key for s in ("135m", "360m", "600m"))
        if expected >= 100:
            return 10.0 if non_pythia else 1.0
        return 1.5 if non_pythia else 0.15
    if key.endswith("top10_units"):
        return 0.5
    if key.endswith("share_above_zero") or key.endswith("top10_share_of_total"):
        return 0.005
    if "by_last_op" in key:
        return 0.0005
    return 0.0005


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO / "configs" / "default.yaml"))
    ap.add_argument("--rebuild", action="store_true", help="rebuild the tables first")
    args = ap.parse_args()
    config = load_config(args.config)
    report_path = Path(config["results_root"]) / "data" / "build_report.json"
    if args.rebuild or not report_path.is_file():
        from forkcast_eval.tables_build import build_tables, write_build_outputs

        config["registry"]["allow_count_drift"] = True
        write_build_outputs(config, build_tables(config))
    with open(report_path) as f:
        report = json.load(f)
    with open(config["registry"]["expected_counts"]) as f:
        expected = yaml.safe_load(f)

    failures = 0
    print("Appendix A.1 and A.2: integer counts")
    obs = _flat(report["counts"])
    for key, value in _flat(expected["counts"]).items():
        got = obs.get(key, "missing")
        ok = got == value
        failures += not ok
        print(f"  {'ok ' if ok else 'DIFF'}  {key}: expected {value}, observed {got}")
    diffs = compare_counts(report["counts"], expected["counts"])
    assert len(diffs) == failures

    print("\nAppendix A.3 and A.5: reference numbers (tolerance in brackets)")
    ref_obs = _flat(report.get("reference", {}))
    # The spec numbers describe the v2 labels. Another label version lists its
    # own reference numbers in its expected counts file.
    for key, value in _flat(expected.get("reference", REFERENCE)).items():
        got = ref_obs.get(key)
        tol = tolerance(key, float(value))
        if got is None:
            print(f"  pending  {key}: expected {value}")
            continue
        ok = math.isclose(float(got), float(value), abs_tol=tol)
        failures += not ok
        print(f"  {'ok ' if ok else 'DIFF'}  {key}: expected {value}, observed {round(float(got), 5)} [{tol}]")

    print("\nSections 4.3, 4.4 and Appendix A.2b: split counts")
    splits_report = Path(config["results_root"]) / "data" / "splits_report.json"
    if splits_report.is_file() and "splits" in expected:
        with open(splits_report) as f:
            sr = json.load(f)
        obs_splits = _flat(sr["counts"])
        for key, value in _flat(expected["splits"]).items():
            got = obs_splits.get(key, "missing")
            ok = got == value
            failures += not ok
            print(f"  {'ok ' if ok else 'DIFF'}  {key}: expected {value}, observed {got}")
        if sr.get("problems"):
            failures += len(sr["problems"])
            for p in sr["problems"]:
                print(f"  DIFF  invariant: {p}")
        print(f"  splits_manifest_hash {sr['splits_manifest_hash']}")
    else:
        print("  pending: results/data/splits_report.json (forkcast-eval build-splits)")

    print("\nSections 5.2 and 5.6, Appendix A.3: replicate statistics (four decimals)")
    noise_path = Path(config["results_root"]) / "noise" / "noise_floor.json"
    tau_path = Path(config["results_root"]) / "noise" / "tau_tie.csv"
    if noise_path.is_file() and tau_path.is_file() and "noise" in expected:
        import pandas as pd

        with open(noise_path) as f:
            noise = json.load(f)
        exp_noise = dict(expected["noise"])
        exp_tau = exp_noise.pop("tau_tie_c4", {})
        obs_noise = _flat(noise["appendix_a3"])
        for key, value in _flat(exp_noise).items():
            got = obs_noise.get(key)
            if got is None:
                ok = False
            elif key == "pairs":
                ok = got == value
            else:
                ok = round(float(got), 4) == round(float(value), 4)
            failures += not ok
            shown = got if key == "pairs" or got is None else round(float(got), 4)
            print(f"  {'ok ' if ok else 'DIFF'}  {key}: expected {value}, observed {shown}")
        tau = pd.read_csv(tau_path)
        tau = tau[tau["text_set"] == "c4"].set_index("parent")["tau_tie"]
        units = pd.read_parquet(Path(config["results_root"]) / "data" / "unit_table.parquet", columns=["parent", "size_label", "stage", "seed"])
        units = units.drop_duplicates("parent").set_index("parent")
        for size, by_stage in exp_tau.items():
            if isinstance(by_stage, dict):
                for stage, value in by_stage.items():
                    sel = units[(units["size_label"] == size) & (units["stage"] == stage)]
                    values = {round(float(tau[p]), 4) for p in sel.index if p in tau.index}
                    ok = values == {round(float(value), 4)}
                    failures += not ok
                    print(f"  {'ok ' if ok else 'DIFF'}  tau_tie {size} {stage} ({len(sel)} parents): expected {value}, observed {sorted(values)}")
            else:
                got = round(float(tau[size]), 4) if size in tau.index else None
                ok = got == round(float(by_stage), 4)
                failures += not ok
                print(f"  {'ok ' if ok else 'DIFF'}  tau_tie {size}: expected {by_stage}, observed {got}")
    else:
        print("  pending: results/noise/noise_floor.json and tau_tie.csv (forkcast-eval noise)")
    print("\nAppendix A.3: held-out seed 6 regression numbers (four decimals)")
    pred_root = Path(config["results_root"]) / "predictions" / "heldout_seed"
    manifest_path = Path(config["results_root"]) / "data" / "splits.json"
    if pred_root.is_dir() and manifest_path.is_file() and "heldout_seed_regression" in expected:
        import pandas as pd

        with open(manifest_path) as f:
            entry = json.load(f)["heldout_seed"]["all"]
        units = pd.read_parquet(Path(config["results_root"]) / "data" / "unit_table.parquet", columns=["unit_id", "parent", "d_c4"]).set_index("unit_id")
        for method, blocks in expected["heldout_seed_regression"].items():
            path = pred_root / method / "all.csv"
            if not path.is_file():
                print(f"  pending  {method}: {path} absent")
                continue
            p = pd.read_csv(path)
            p = p[(p["target"] == "d_c4") & (p["mode"] == "one_shot")].set_index("unit_id")
            for block, exp_vals in blocks.items():
                ids = entry["score_units"] if block == "all" else entry["main_units"]
                q = p.loc[ids]
                q = q[q["available"]]
                err = (q["pred"] - units.loc[q.index, "d_c4"]).abs()
                obs = {"per_parent": float(err.groupby(units.loc[q.index, "parent"]).mean().mean()), "pooled": float(err.mean()), "covered": int(len(q))}
                for name, value in exp_vals.items():
                    got = obs[name]
                    ok = got == value if name == "covered" else round(got, 4) == round(float(value), 4)
                    failures += not ok
                    shown = got if name == "covered" else round(got, 4)
                    print(f"  {'ok ' if ok else 'DIFF'}  {method} {block} {name}: expected {value}, observed {shown}")
    else:
        print("  pending: results/predictions/heldout_seed (forkcast-eval fit-predict)")

    print(f"\n{failures} difference(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
