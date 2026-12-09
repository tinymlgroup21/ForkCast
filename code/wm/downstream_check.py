"""does the NLL change rank a parent's programs by accuracy change? Per task and model size.

  python -m wm.downstream_check ROWS.jsonl OUT.md [--nodes nodes] [--split heldout_c4]   # light: labels.json only

Per parent, over its visible endpoints with downstream labels: Kendall tau between -d(NLL) and the change in accuracy
(both "higher is better"); mean and standard error over parents, per (task, size). A task is at chance for a size when
the roots' mean accuracy is within 2 standard errors of chance; those cells are flagged and left out of the mean
accuracy target (tasks above chance, from 160M up). Accuracy: acc_norm where lm-eval reports it, else acc.
v1 labels (--nodes nodes): programs with cpt are left out; v2 keeps them.
"""
import argparse
import json
import math
import os
import statistics as st
from collections import defaultdict

from .metrics import kendall_tau_b

DATA = os.environ.get("LLMWM_DATA", "llmwm-data")
TASKS = ("arc_easy", "arc_challenge", "piqa", "hellaswag", "winogrande", "lambada_openai")
CHANCE = {"arc_easy": 0.25, "arc_challenge": 0.25, "piqa": 0.5, "hellaswag": 0.25, "winogrande": 0.5, "lambada_openai": 0.0}


def acc(ds, task):
    t = ds.get(task) or {}
    k = "acc_norm" if "acc_norm" in t else "acc"
    return t.get(k), t.get(k + "_stderr")


def size_of(pid):
    name = pid.split("@")[0]
    return name.split("-seed")[0] if "-seed" in name else name


def main(rows_path, out, nodes, split):
    v1 = nodes == "nodes"  # v1 cpt is ft r = 0.1 under another name; v2 cpt is its own action
    rows = [r for r in map(json.loads, open(rows_path)) if r["visible"] and not (v1 and any(a.get("kind") == "cpt" for a in r["program"]))]
    by_parent = defaultdict(list)
    for r in rows:
        f = os.path.join(DATA, nodes, r["parent"], r["node"], "labels.json")
        d = (r["d_root"].get(split) or {}).get("d")
        if d is None or not os.path.exists(f):
            continue
        ds = json.load(open(f)).get("downstream")
        if ds:
            by_parent[r["parent"]].append((d, ds))
    roots = {}
    for pid in by_parent:
        f = os.path.join(DATA, nodes, pid, "root", "labels.json")
        roots[pid] = json.load(open(f)).get("downstream") if os.path.exists(f) else None
    taus, root_acc, root_se = defaultdict(list), defaultdict(list), defaultdict(list)
    for pid, items in by_parent.items():
        if not roots.get(pid):
            continue
        for task in TASKS:
            a0, se0 = acc(roots[pid], task)
            if a0 is None:
                continue
            root_acc[(task, size_of(pid))].append(a0)
            root_se[(task, size_of(pid))].append(se0 or 0.0)
            pts = [(-d, acc(ds, task)[0] - a0) for d, ds in items if acc(ds, task)[0] is not None]
            if len(pts) >= 3:
                t = kendall_tau_b([x for x, _ in pts], [y for _, y in pts])
                if not math.isnan(t):
                    taus[(task, size_of(pid))].append(t)
    sizes = sorted({k[1] for k in root_acc})
    md = [f"# NLL change vs accuracy change (#27; {'v1 labels, without cpt' if v1 else 'v2 labels'}, {split}, visible endpoints)\n",
          "Kendall tau between -d(NLL) and the accuracy change over a parent's programs: mean +- SE over parents (n). "
          "Root accuracy +- its SE; **chance** = within 2 SE of chance (flagged, left out of the accuracy target).\n",
          "| task (chance) | " + " | ".join(sizes) + " |", "|---|" + "---|" * len(sizes)]
    above = defaultdict(list)
    for task in TASKS:
        cells = []
        for sz in sizes:
            ra, rs, ts = root_acc.get((task, sz)), root_se.get((task, sz)), taus.get((task, sz), [])
            if not ra:
                cells.append("-")
                continue
            ma, mse = st.mean(ra), st.mean(rs)
            at_chance = ma - CHANCE[task] < 2 * mse
            if not at_chance:
                above[sz].append(task)
            tau = (f"tau {st.mean(ts):+.2f} +- {st.stdev(ts) / math.sqrt(len(ts)):.2f} (n={len(ts)})" if len(ts) > 1
                   else f"tau {ts[0]:+.2f} (n=1)" if ts else "tau -")
            cells.append(f"{tau}; root {ma:.3f} +- {mse:.3f}" + (" **chance**" if at_chance else ""))
        md.append(f"| {task} ({CHANCE[task]}) | " + " | ".join(cells) + " |")
    md += ["", "Tasks above chance per size (the mean-accuracy target, from 160M up):", ""]
    md += [f"- {sz}: {', '.join(above[sz]) or 'none'}" for sz in sizes]
    open(out, "w").write("\n".join(md) + "\n")
    print(json.dumps({"parents": len(by_parent), "cells": len(taus), "out": out}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("out")
    ap.add_argument("--nodes", default="nodes")
    ap.add_argument("--split", default="heldout_c4")
    a = ap.parse_args()
    main(a.rows, a.out, a.nodes, a.split)
