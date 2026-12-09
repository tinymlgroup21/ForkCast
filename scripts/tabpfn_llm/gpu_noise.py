"""The m = 0 check of the LLM-features smoke run on the GPU (decision L5).

TabPFN on a GPU computes in mixed precision by default, and its documentation
says a prediction can change by a relative 1e-3 between runs. So the check
compares `tabpfn:llm` with m = 0 against `tabpfn` with two rules:

1. Same rows, the same selected `n_estimators`, and the 99th percentile of the
   relative difference per row at most 1e-3 (TabPFN's documented scale).
2. When a second run of `tabpfn` exists: its difference from the first run is
   TabPFN's own noise, and the m = 0 difference must be at most twice that noise
   (largest and median absolute difference). Two bit-identical `tabpfn` runs with a
   different m = 0 file would point at the code, not at the GPU.

    python scripts/tabpfn_llm/gpu_noise.py FIRST_DIR M0_DIR [RERUN_DIR]

Each folder holds `all.csv` and `all.meta.json` of one method on one split.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["unit_id", "target", "mode"]
REL_LIMIT = 1e-3
NOISE_FACTOR = 2.0


def load(folder: str | Path) -> tuple[pd.DataFrame, dict]:
    folder = Path(folder)
    frame = pd.read_csv(folder / "all.csv", keep_default_na=False, na_values=[""])
    with open(folder / "all.meta.json") as f:
        meta = json.load(f)
    return frame, meta


def selected(meta: dict) -> dict:
    s = (meta.get("selected_hyperparameters") or {}).get("one_shot") or {}
    return {"n_estimators": s.get("n_estimators"), "grid_scores": s.get("grid_scores"), "n_features": s.get("n_features")}


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Per-row differences of pred, q10 and q90 on the common rows."""
    same_rows = a[KEYS].reset_index(drop=True).equals(b[KEYS].reset_index(drop=True))
    x = a.merge(b, on=KEYS, suffixes=("_a", "_b"))
    out: dict = {"same_rows": bool(same_rows), "rows": int(len(x)), "targets": {}}
    all_abs, all_rel = [], []
    for target, g in x.groupby("target", sort=True):
        d = np.abs(np.concatenate([(g[f"{c}_a"] - g[f"{c}_b"]).to_numpy(float) for c in ("pred", "q10", "q90")]))
        scale = np.concatenate([np.maximum(np.abs(g[f"{c}_a"].to_numpy(float)), 1e-3) for c in ("pred", "q10", "q90")])
        rel = d / scale
        all_abs.append(d)
        all_rel.append(rel)
        out["targets"][target] = {"max": float(np.nanmax(d)), "median": float(np.nanmedian(d)),
                                  "identical": float(np.mean(d == 0)), "rel_p99": float(np.nanpercentile(rel, 99))}
    d, rel = np.concatenate(all_abs), np.concatenate(all_rel)
    out.update({"max": float(np.nanmax(d)), "median": float(np.nanmedian(d)), "identical": float(np.mean(d == 0)),
                "rel_p99": float(np.nanpercentile(rel, 99)), "rel_max": float(np.nanmax(rel))})
    return out


def check(first: str | Path, m0: str | Path, rerun: str | Path | None = None) -> dict:
    a, ma = load(first)
    b, mb = load(m0)
    report: dict = {"first": selected(ma), "m0": selected(mb), "m0_vs_first": compare(a, b)}
    c = report["m0_vs_first"]
    same_n = report["first"]["n_estimators"] == report["m0"]["n_estimators"]
    report["rule1"] = bool(c["same_rows"] and same_n and c["rel_p99"] <= REL_LIMIT)
    if rerun is not None and Path(rerun, "all.csv").is_file():
        r, mr = load(rerun)
        report["rerun"] = selected(mr)
        n = report["rerun_vs_first"] = compare(a, r)
        report["rule2"] = bool(c["same_rows"] and same_n and report["rerun"]["n_estimators"] == report["first"]["n_estimators"]
                               and c["max"] <= NOISE_FACTOR * n["max"] and c["median"] <= NOISE_FACTOR * n["median"])
    return report


def render(report: dict) -> str:
    lines = []
    for name in ("first", "m0", "rerun"):
        if name in report:
            s = report[name]
            lines.append(f"{name}: n_estimators {s['n_estimators']}, features {s['n_features']}, inner-fold scores {s['grid_scores']}")
    for pair in ("m0_vs_first", "rerun_vs_first"):
        if pair in report:
            c = report[pair]
            lines.append(f"{pair}: same rows {c['same_rows']}, largest {c['max']:.3g}, median {c['median']:.3g}, identical {c['identical']:.3f}, "
                         f"relative p99 {c['rel_p99']:.3g}, relative max {c['rel_max']:.3g}")
            for t, v in c["targets"].items():
                lines.append(f"  {t}: largest {v['max']:.3g}, median {v['median']:.3g}, identical {v['identical']:.3f}, relative p99 {v['rel_p99']:.3g}")
    lines.append(f"m = 0 check, rule 1 (same n_estimators, relative p99 at most {REL_LIMIT:g}): {'PASS' if report['rule1'] else 'FAIL'}")
    if "rule2" in report:
        lines.append(f"m = 0 check, rule 2 (within {NOISE_FACTOR:g} times the tabpfn rerun noise): {'PASS' if report['rule2'] else 'FAIL'}")
    else:
        lines.append("m = 0 check, rule 2: no rerun of tabpfn yet")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) not in (2, 3):
        print(__doc__)
        return 2
    report = check(*args)
    print(render(report))
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
