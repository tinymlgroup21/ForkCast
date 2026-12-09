"""Paired differences of the LLM-feature methods (TabPFN LLM-features build prompt,
decision L10 and run order step 6).

For every split of both results roots, new family first: the per-parent effect
MAE on `d_c4` (`one_shot`, main units, as in T2) of each method, and the paired
difference of each pair with the parent bootstrap of `bootstrap.paired_difference`.
On `new_family` it also gives the share of the gap from `tabpfn` to `gbdt` that
`tabpfn:llm` closes. Every number is a development-split number.

    python scripts/tabpfn_llm/compare.py [--out results/v3/tables/T2l_llm_features.md]
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from forkcast_eval.bootstrap import aggregate, paired_difference  # noqa: E402
from forkcast_eval.config import load_config  # noqa: E402
from forkcast_eval.splits import read_manifest  # noqa: E402
from forkcast_eval.tables.common import load_split  # noqa: E402
from forkcast_eval.tables.t2_accuracy import _units_for, mae_cell  # noqa: E402
from forkcast_eval.util import utc_now  # noqa: E402

PAIRS = [("tabpfn:llm", "tabpfn"), ("gbdt:llm", "gbdt"), ("tabpfn:llm", "gbdt:llm"), ("tabpfn:llm:cardonly", "tabpfn:llm"),
         ("tabpfn:llm:adapter", "tabpfn:llm"), ("gbdt:llm:adapter", "gbdt:llm")]
# (config, split, column label, stratum), new family first (run order step 6).
COLUMNS = [
    ("configs/v3.yaml", "new_family", "New family", None),
    ("configs/v3.yaml", "heldout_seed", "Held-out seed", None),
    ("configs/v3.yaml", "loso", "Leave one seed out", None),
    ("configs/v3.yaml", "new_programs", "New programs, seen", "seen"),
    ("configs/v3.yaml", "new_programs", "New programs, new", "new"),
    ("configs/v3.yaml", "heldout_stage", "Held-out stage", None),
    ("configs/v3.yaml", "heldout_size", "Held-out size", None),
    ("configs/v3_single_action.yaml", "sa_new_family", "Single action, new family", None),
    ("configs/v3_single_action.yaml", "sa_heldout_seed", "Single action, held-out seed", None),
    ("configs/v3_single_action.yaml", "sa_new_programs", "Single action, new programs", None),
    ("configs/v3_single_action.yaml", "sa_heldout_stage", "Single action, held-out stage", None),
    ("configs/v3_single_action.yaml", "sa_heldout_size", "Single action, held-out size", None),
]


def fmt(agg: dict) -> str:
    if agg is None or not math.isfinite(agg.get("value", float("nan"))):
        return "n/a"
    if math.isfinite(agg.get("ci_low", float("nan"))):
        return f"{agg['value']:+.4f} [{agg['ci_low']:+.4f}, {agg['ci_high']:+.4f}]" if agg.get("signed") else \
            f"{agg['value']:.4f} [{agg['ci_low']:.4f}, {agg['ci_high']:.4f}]"
    value = f"{agg['value']:+.4f}" if agg.get("signed") else f"{agg['value']:.4f}"
    return f"{value} ({agg['n_parents']} parents, no interval)"


def run(pairs: list[tuple[str, str]], columns: list[tuple[str, str, str, str | None]]) -> tuple[list[dict], dict]:
    methods = sorted({m for p in pairs for m in p} | {"tabpfn", "gbdt"})
    rows: list[dict] = []
    gap: dict = {}
    configs: dict[str, dict] = {}
    for cfg_path, split, label, stratum in columns:
        config = configs.setdefault(cfg_path, load_config(REPO / cfg_path))
        manifest, _ = read_manifest(config)
        if split not in manifest:
            continue
        data = load_split(config, split, methods=methods)
        units = _units_for(data, stratum, "main")
        series = {}
        for m in methods:
            if m in data.predictions:
                _cell, s, _ = mae_cell(data, m, "d_c4", "one_shot", units)
                series[m] = s
        for m in methods:
            if m in series:
                rows.append({"column": label, "kind": "mae", "a": m, "b": "", **aggregate(series[m])})
        for a, b in pairs:
            if a in series and b in series:
                rows.append({"column": label, "kind": "difference", "a": a, "b": b, "signed": True, **paired_difference(series[a], series[b])})
        if split == "new_family" and all(m in series for m in ("tabpfn", "tabpfn:llm", "gbdt")):
            t, tl, g = (aggregate(series[m])["value"] for m in ("tabpfn", "tabpfn:llm", "gbdt"))
            gap = {"tabpfn": t, "tabpfn:llm": tl, "gbdt": g, "share": (t - tl) / (t - g) if t != g else float("nan")}
    return rows, gap


def render(rows: list[dict], gap: dict) -> str:
    out = ["# T2l. LLM features: per-parent effect MAE and paired differences", "",
           f"Written {utc_now()}. Label version v3. Development splits only. `d_c4`, `one_shot`, main units, nats per token. "
           "A difference is the method on the left minus the method on the right, per parent, then averaged over parents, "
           "with the 95 percent parent bootstrap. A negative difference means the left method has the lower error.", ""]
    for kind, title in (("mae", "Per-parent MAE"), ("difference", "Paired differences")):
        sub = [r for r in rows if r["kind"] == kind]
        if not sub:
            continue
        out += [f"## {title}", "", "| Split | Method | Value | Parents |", "|---|---|---|---|"]
        for r in sub:
            name = f"`{r['a']}` - `{r['b']}`" if kind == "difference" else f"`{r['a']}`"
            out.append(f"| {r['column']} | {name} | {fmt(r)} | {r['n_parents']} |")
        out.append("")
    if gap:
        out += ["## Gap to `gbdt` on new family", "",
                f"`tabpfn` {gap['tabpfn']:.4f}, `tabpfn:llm` {gap['tabpfn:llm']:.4f}, `gbdt` {gap['gbdt']:.4f}. "
                f"Share of the gap from `tabpfn` to `gbdt` that `tabpfn:llm` closes: {gap['share']:.2f}.", ""]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(REPO / "results" / "v3" / "tables" / "T2l_llm_features.md"))
    p.add_argument("--pairs", default=None, help="comma-separated a-b pairs in place of the default, for example tabpfn-gbdt")
    args = p.parse_args(argv)
    pairs = [tuple(x.split("-", 1)) for x in args.pairs.split(",")] if args.pairs else PAIRS
    rows, gap = run(pairs, COLUMNS)
    text = render(rows, gap)
    Path(args.out).write_text(text + "\n")
    with open(Path(args.out).with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["column", "kind", "a", "b", "value", "ci_low", "ci_high", "n_parents", "status"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
