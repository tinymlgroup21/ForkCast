#!/usr/bin/env python3
"""Reproduce ForkCast published summary tables from the bundled CSV files.

Uses only the Python standard library so anyone can verify the reported
numbers on a laptop without installing GPU dependencies.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(checksum_file: Path) -> bool:
    if not checksum_file.exists():
        print(f"Missing checksum file: {checksum_file}", file=sys.stderr)
        return False
    ok = True
    for raw in checksum_file.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        expected, rel = line.split(None, 1)
        rel = rel.lstrip("*")
        target = ROOT / rel
        if not target.exists():
            print(f"FAIL (missing): {rel}", file=sys.stderr)
            ok = False
            continue
        actual = sha256_file(target)
        if actual != expected:
            print(f"FAIL (mismatch): {rel}\n  expected {expected}\n  actual   {actual}", file=sys.stderr)
            ok = False
        else:
            print(f"{rel}: OK")
    return ok


def kendall_tau_b(x: list[float], y: list[float]) -> float | None:
    """Compute exact Kendall tau-b without scipy."""
    n = len(x)
    if n < 2:
        return None
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        xi, yi = x[i], y[i]
        for j in range(i + 1, n):
            dx = xi - x[j]
            dy = yi - y[j]
            if dx == 0.0 and dy == 0.0:
                continue
            elif dx == 0.0:
                ties_x += 1
            elif dy == 0.0:
                ties_y += 1
            elif (dx > 0.0 and dy > 0.0) or (dx < 0.0 and dy < 0.0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom == 0.0:
        return None
    return (concordant - discordant) / denom


def compression_target(action_type: str, action: str) -> str:
    """Map a single action to its compression target (final sparsity / bit width)."""
    a = action.lower()
    if action_type == "prune":
        for tag in ("2:4", "30%", "50%"):
            if tag in a:
                return f"prune:{tag}"
    if action_type == "quantize":
        for b in ("4-bit", "6-bit", "8-bit", "4 bit", "6 bit", "8 bit"):
            if b in a:
                return f"quant:{b.replace(' ', '-')}"
    return "uncompressed"


def load_single_action_metrics(csv_path: Path) -> tuple[list[str], list[str], dict]:
    by_vm: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    views_seen: list[str] = []
    methods_seen: list[str] = []
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            v = row["view"]
            m = row["method"]
            if v not in views_seen:
                views_seen.append(v)
            if m not in methods_seen:
                methods_seen.append(m)
            by_vm[(v, m)].append(
                {
                    "parent": row["parent"],
                    "action_type": row["action_type"],
                    "action": row["action"],
                    "measured": float(row["measured_d"]),
                    "predicted": float(row["predicted_d"]),
                }
            )

    metrics: dict[tuple[str, str], dict] = {}
    for (v, m), rows in by_vm.items():
        mae_pooled = sum(abs(r["predicted"] - r["measured"]) for r in rows) / len(rows)

        # Follow code/wm/metrics.py: compute per parent, then average over parents
        # (each parent counts once). On New programs each parent has 1 single-action unit,
        # so per-parent and pooled MAE coincide and Kendall tau is pooled.
        by_parent = collections.defaultdict(list)
        for r in rows:
            by_parent[r["parent"]].append(r)
        parent_maes = [
            sum(abs(r["predicted"] - r["measured"]) for r in prows) / len(prows)
            for prows in by_parent.values()
        ]
        mae = sum(parent_maes) / len(parent_maes)

        parent_taus = []
        for prows in by_parent.values():
            if len(prows) >= 2:
                t = kendall_tau_b([r["measured"] for r in prows], [r["predicted"] for r in prows])
                if t is not None:
                    parent_taus.append(t)
        if parent_taus:
            tau = sum(parent_taus) / len(parent_taus)
        else:
            tau = kendall_tau_b([r["measured"] for r in rows], [r["predicted"] for r in rows])

        # Top-1 and regret: within (parent, compression_target), mean over groups, then over parents
        parent_top1 = []
        parent_regret = []
        for prows in by_parent.values():
            by_t = collections.defaultdict(list)
            for r in prows:
                by_t[compression_target(r["action_type"], r["action"])].append(r)
            gt, gr = [], []
            for grows in by_t.values():
                if len(grows) < 2:
                    continue
                min_pred = min(r["predicted"] for r in grows)
                min_meas = min(r["measured"] for r in grows)
                picked = [r for r in grows if r["predicted"] == min_pred]
                gt.append(sum(1.0 for r in picked if r["measured"] == min_meas) / len(picked))
                gr.append(sum(r["measured"] - min_meas for r in picked) / len(picked))
            if gt:
                parent_top1.append(sum(gt) / len(gt))
                parent_regret.append(sum(gr) / len(gr))

        metrics[(v, m)] = {
            "n": len(rows),
            "parents": len(by_parent),
            "mae": mae,
            "mae_pooled": mae_pooled,
            "tau": tau,
            "top1": (sum(parent_top1) / len(parent_top1)) if parent_top1 else None,
            "regret": (sum(parent_regret) / len(parent_regret)) if parent_regret else None,
        }
    return views_seen, methods_seen, metrics


def parse_published_mae(md_path: Path) -> dict[tuple[str, str], float]:
    """Extract Effect MAE table from results/single_action.md for cross-checking."""
    out: dict[tuple[str, str], float] = {}
    if not md_path.exists():
        return out
    lines = md_path.read_text().splitlines()
    in_mae = False
    headers: list[str] = []
    for line in lines:
        if line.startswith("## Effect MAE"):
            in_mae = True
            continue
        if in_mae and line.startswith("## "):
            break
        if in_mae and line.startswith("|"):
            parts = [p.strip() for p in line.strip().strip("|").split("|")]
            if parts[0] == "Method":
                headers = [re.sub(r"\s*\(n\s*\d+\)", "", h).strip() for h in parts[1:]]
                continue
            if all(set(p) <= {"-"} for p in parts):
                continue
            method = parts[0]
            for h, val in zip(headers, parts[1:]):
                if val and val != "-":
                    try:
                        out[(h, method)] = float(val)
                    except ValueError:
                        pass
    return out


def load_markov_summary(csv_path: Path) -> list[dict]:
    cols = [
        "action_only",
        "history",
        "state",
        "state_losses",
        "state_losses_reference",
        "printed_state",
        "printed_state_sparsity",
    ]
    by_act: dict[str, list[dict]] = collections.defaultdict(list)
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            by_act[row["last_action"]].append(row)
            by_act["all"].append(row)

    summary = []
    for act in ("all", "prune", "quantize", "recover"):
        rows = by_act.get(act, [])
        if not rows:
            continue
        item = {"last_action": act, "n": len(rows)}
        for c in cols:
            errs = [abs(float(r[c]) - float(r["measured_effect"])) for r in rows if r.get(c)]
            item[c] = sum(errs) / len(errs) if errs else None
        summary.append(item)
    return summary


def load_stage_shift_highlights(csv_path: Path) -> list[dict]:
    rows = []
    with csv_path.open(newline="") as f:
        for r in csv.DictReader(f):
            try:
                m4 = float(r["mean_4k"])
                m143 = float(r["mean_143k"])
                rows.append(
                    {
                        "model": r["model"],
                        "action": r["action"],
                        "mean_4k": m4,
                        "mean_16k": float(r["mean_16k"]),
                        "mean_64k": float(r["mean_64k"]),
                        "mean_143k": m143,
                        "delta": m143 - m4,
                    }
                )
            except (ValueError, KeyError):
                continue
    rows.sort(key=lambda r: abs(r["delta"]), reverse=True)
    return rows[:10]


def write_svg_bar_chart(out_path: Path, title: str, views: list[str], series: list[tuple[str, str, list[float | None]]], ylabel: str, ymax: float) -> None:
    """Write a clean standalone SVG grouped bar chart with zero dependencies."""
    W, H = 820, 360
    ml, mr, mt, mb = 64, 24, 58, 62
    pw, ph = W - ml - mr, H - mt - mb
    nv = len(views)
    ns = len(series)
    group_w = pw / nv
    bar_w = min(28.0, (group_w * 0.72) / max(1, ns))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1a1a1a;}</style>',
        f'<text x="{ml}" y="26" font-size="15" font-weight="bold" fill="#750014">{title}</text>',
    ]
    # Legend
    lx = ml
    for label, color, _ in series:
        parts.append(f'<rect x="{lx}" y="36" width="12" height="10" fill="{color}"/>')
        parts.append(f'<text x="{lx+16}" y="45" font-size="11">{label}</text>')
        lx += 16 + len(label) * 6.8 + 18

    # Y grid
    for k in range(5):
        yv = ymax * k / 4.0
        yy = mt + ph - (yv / ymax) * ph
        parts.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{W-mr}" y2="{yy:.1f}" stroke="#e2e0df" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{yy+4:.1f}" font-size="10.5" text-anchor="end">{yv:.2f}</text>')
    parts.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#8a8b8c" stroke-width="1.2"/>')
    parts.append(f'<line x1="{ml}" y1="{mt+ph}" x2="{W-mr}" y2="{mt+ph}" stroke="#8a8b8c" stroke-width="1.2"/>')
    parts.append(f'<text x="16" y="{mt+ph/2:.1f}" font-size="11" font-weight="bold" transform="rotate(-90 16 {mt+ph/2:.1f})" text-anchor="middle">{ylabel}</text>')

    for vi, v in enumerate(views):
        gx = ml + vi * group_w + (group_w - ns * bar_w - (ns - 1) * 3) / 2.0
        for si, (_, color, vals) in enumerate(series):
            val = vals[vi]
            if val is None:
                continue
            bh = max(0.0, min(ph, (val / ymax) * ph))
            bx = gx + si * (bar_w + 3)
            by = mt + ph - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{color}"/>')
            parts.append(f'<text x="{bx+bar_w/2:.1f}" y="{by-3:.1f}" font-size="8.5" text-anchor="middle">{val:.3f}</text>')
        cx = ml + (vi + 0.5) * group_w
        parts.append(f'<text x="{cx:.1f}" y="{mt+ph+18}" font-size="11" text-anchor="middle">{v}</text>')

    parts.append("</svg>")
    out_path.write_text("\n".join(parts) + "\n")


def fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce ForkCast summary tables from CSVs.")
    parser.add_argument("--out", default="reproduced", help="Output directory (relative to repo root).")
    parser.add_argument("--verify-checksums", action="store_true", help="Verify results/CHECKSUMS.sha256 and exit.")
    parser.add_argument("--plots", action="store_true", help="Write standalone SVG summary plots.")
    args = parser.parse_args()

    if args.verify_checksums:
        return 0 if verify_checksums(RESULTS / "CHECKSUMS.sha256") else 1

    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    views_order = ["Held-out seed", "New programs", "Held-out stage", "Held-out size", "New family"]
    _, methods, metrics = load_single_action_metrics(RESULTS / "single_action_predictions.csv")
    published = parse_published_mae(RESULTS / "single_action.md")

    # Cross-check MAE against published single_action.md (tolerance 0.0011 for 3-decimal rounding)
    checked = 0
    mismatches = []
    with (out_dir / "single_action_check.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["view", "method", "n", "mae_recomputed", "mae_published", "abs_diff", "tau_recomputed", "top1_recomputed", "regret_recomputed"])
        for v in views_order:
            for m in methods:
                rec = metrics.get((v, m))
                if not rec:
                    continue
                pub = published.get((v, m))
                diff = abs(rec["mae"] - pub) if pub is not None else None
                if diff is not None:
                    checked += 1
                    if diff > 0.0015:
                        mismatches.append((v, m, rec["mae"], pub, diff))
                w.writerow([
                    v, m, rec["n"],
                    f"{rec['mae']:.6f}",
                    "" if pub is None else f"{pub:.3f}",
                    "" if diff is None else f"{diff:.6f}",
                    "" if rec["tau"] is None else f"{rec['tau']:.6f}",
                    "" if rec["top1"] is None else f"{rec['top1']:.6f}",
                    "" if rec["regret"] is None else f"{rec['regret']:.6f}",
                ])

    markov = load_markov_summary(RESULTS / "markov_steps.csv")
    stage_top = load_stage_shift_highlights(RESULTS / "stage_shift.csv")

    md = [
        "# Reproduced ForkCast Summary",
        "",
        "Generated directly from `results/*.csv` by `scripts/reproduce_summary.py`.",
        "",
        f"MAE cross-check vs `results/single_action.md`: **{checked} cells checked, {len(mismatches)} mismatches (> 0.0015)**.",
        "",
        "## 1. Single-action Effect MAE (nats/token, lower is better)",
        "",
        "| Method | " + " | ".join(views_order) + " |",
        "|---|" + "|".join(["---:"] * len(views_order)) + "|",
    ]
    for m in methods:
        vals = [fmt(metrics[(v, m)]["mae"]) if (v, m) in metrics else "-" for v in views_order]
        md.append(f"| {m} | " + " | ".join(vals) + " |")

    md += [
        "",
        "## 2. Single-action Kendall tau-b (per parent; pooled on New programs)",
        "",
        "| Method | " + " | ".join(views_order) + " |",
        "|---|" + "|".join(["---:"] * len(views_order)) + "|",
    ]
    for m in methods:
        vals = [fmt(metrics[(v, m)]["tau"]) if (v, m) in metrics else "-" for v in views_order]
        md.append(f"| {m} | " + " | ".join(vals) + " |")

    md += [
        "",
        "## 3. Markov step MAE (from `results/markov_steps.csv`, Pythia seed-leave-one-out)",
        "",
        "| Last action | n | action_only | history | state | state+losses | printed_state | printed+sparsity |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in markov:
        md.append(
            f"| {r['last_action']} | {r['n']} | {fmt(r['action_only'])} | {fmt(r['history'])} | "
            f"{fmt(r['state'])} | {fmt(r['state_losses'])} | {fmt(r['printed_state'])} | {fmt(r['printed_state_sparsity'])} |"
        )

    md += [
        "",
        "## 4. Largest checkpoint stage shifts (step 4k to step 143k, `results/stage_shift.csv`)",
        "",
        "| Model | Action | 4k | 16k | 64k | 143k | 143k - 4k |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in stage_top:
        md.append(
            f"| {r['model']} | {r['action']} | {r['mean_4k']:+.3f} | {r['mean_16k']:+.3f} | "
            f"{r['mean_64k']:+.3f} | {r['mean_143k']:+.3f} | {r['delta']:+.3f} |"
        )

    (out_dir / "summary.md").write_text("\n".join(md) + "\n")

    if args.plots:
        plot_methods = [
            ("GBDT (quantile)", "#8a8b8c"),
            ("TabPFN-3.5", "#414346"),
            ("TabDPT", "#b2b0af"),
            ("LLM one-shot", "#b5535e"),
            ("LLM + GBDT + TabDPT", "#0e5a6d"),
            ("LLM + GBDT + TabPFN-3.5", "#750014"),
        ]
        mae_series = [
            (m, c, [metrics[(v, m)]["mae"] if (v, m) in metrics else None for v in views_order])
            for m, c in plot_methods
        ]
        tau_series = [
            (m, c, [metrics[(v, m)]["tau"] if (v, m) in metrics else None for v in views_order])
            for m, c in plot_methods
        ]
        write_svg_bar_chart(
            out_dir / "single_action_mae.svg",
            "ForkCast Single-Action Effect MAE (reproduced from CSV)",
            views_order, mae_series, "Effect MAE (nats/token)", 0.65,
        )
        write_svg_bar_chart(
            out_dir / "single_action_tau.svg",
            "ForkCast Single-Action Kendall tau-b (reproduced from CSV)",
            views_order, tau_series, "Kendall tau-b", 1.0,
        )

    print(f"[ForkCast] Verified {checked} MAE cells against results/single_action.md: {len(mismatches)} mismatches.")
    for v, m, rec_v, pub_v, diff in mismatches:
        print(f"  DIFF: ({v}, {m}) recomputed={rec_v:.4f} published={pub_v:.3f} diff={diff:.4f}")
    print(f"[ForkCast] Wrote {out_dir / 'summary.md'} and {out_dir / 'single_action_check.csv'}")
    if args.plots:
        print(f"[ForkCast] Wrote {out_dir / 'single_action_mae.svg'} and {out_dir / 'single_action_tau.svg'}")
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
