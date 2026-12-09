"""Noise floor from the replicates: the same program on the same parent, measured twice (wm.sched
replicate_parents: the copy uses calib2 and slots k + 3).

  [LLMWM_NODES=nodes_v2] python -m wm.noise [--out OUT.json]   # light: reads labels.json only

For every target (11-23): the four held-out NLL sets and accloss (endpoints of parents >= 160M only):
  label noise   |d(original) - d(replicate)| per node, by the kind of the last action (median, p90, max, n); nodes
                whose whole path is RTN are reported apart (no calibration data and no training: they repeat bit
                for bit, so they say nothing about noise;) but stay in the metric floor
  metric floor  every predictor score of wm.metrics with mu = the replicate's d and d = the original's: what a
                predictor that knew the labels up to measurement noise would score (CIs over parents)
Visible nodes only (splits/nodes.jsonl); d = NLL(node) - NLL(root) on the split, or accloss(node) for accloss.
The label version and the replicate rule come from LLMWM_NODES (wm.sched).
"""
import argparse
import json
import os
import statistics as st
from collections import defaultdict

from .metrics import comp_target, summary
from .predictor import accloss
from .sched import NODES, REPO, Plan, data_free, replicate_parents


TARGETS = ("heldout_c4", "heldout_fwe", "wikitext_val", "heldout_wiki26", "accloss")


def labels(path):
    f = os.path.join(path, "labels.json")
    return json.load(open(f)) if os.path.exists(f) else None


def value(lab, root, target, parent):
    """d of one node on the target, or None (missing labels; accloss: no downstream or parent < 160M)."""
    if lab is None or root is None:
        return None
    if target == "accloss":
        return accloss({"downstream": lab.get("downstream"), "root_downstream": root.get("downstream")}, parent)
    return lab["nll"][target]["mean"] - root["nll"][target]["mean"] if target in lab["nll"] and target in root["nll"] else None


def replicate_pair(plan, n, target, rep):
    """(d of node n, d of its replicate) on a replicate parent, or None. from v3 a data-free path (RTN,
    magnitude, HQQ, NF4 only) has no copy and repeats bit for bit, so its replicate value is its own d. The one rule of
    the noise floor here and of the small views' floor (wm.small_v3.floor)."""
    d = plan.nodes[n]
    if d["parent"] not in rep or d.get("replicate"):
        return None
    free = n + "r" not in plan.nodes and all(map(data_free, d["path"]))
    if n + "r" not in plan.nodes and not free:
        return None
    root, p = labels(os.path.join(NODES, d["parent"], "root")), plan.parents[d["parent"]]
    a = value(labels(os.path.join(NODES, d["parent"], n)), root, target, p)
    b = a if free else value(labels(os.path.join(NODES, d["parent"], n + "r")), root, target, p)
    return None if a is None or b is None else (a, b)


def floor(plan, vis, target):
    noise, recs = defaultdict(list), []
    rep = replicate_parents(plan.parents)
    for pid in sorted(rep):
        for n, d in plan.nodes.items():
            if d["parent"] != pid or not vis.get(n):
                continue
            ab = replicate_pair(plan, n, target, rep)
            if ab is None:
                continue
            a, b = ab
            last = d["path"][-1]
            kind = last["op"] if last["op"] != "train" else "train-" + last["kind"]
            if all(map(data_free, d["path"])):  # RTN / magnitude / HQQ / NF4 only: in the floor, not the medians
                kind = "data-free (no calibration, no training: repeats bit for bit; not in the noise medians)"
            noise[kind].append(abs(a - b))
            if d["endpoint"]:
                recs.append({"parent": pid, "d": a, "mu": b, "target": comp_target(d["path"])})
    for n, d in plan.nodes.items():  # a node and its second run (rerun/: its training prefix trained again)
        rf = os.path.join(NODES, d["parent"], n, "rerun")
        if d.get("replicate") or not vis.get(n) or not os.path.exists(os.path.join(rf, "labels.json")):
            continue
        root, p = labels(os.path.join(NODES, d["parent"], "root")), plan.parents[d["parent"]]
        a, b = value(labels(os.path.join(NODES, d["parent"], n)), root, target, p), value(labels(rf), root, target, p)
        if a is not None and b is not None:
            last = d["path"][-1]
            noise[last["op"] if last["op"] != "train" else "train-" + last["kind"]].append(abs(a - b))
    return {"label_noise": {k: {"n": len(v), "median": st.median(v), "p90": sorted(v)[int(0.9 * (len(v) - 1))], "max": max(v)}
                            for k, v in sorted(noise.items())},
            "metric_floor": summary(recs, boot=1000) if recs else None}


def main(out):
    plan = Plan()
    vis = {r["node"]: r["visible"] for r in map(json.loads, open(os.path.join(REPO, "splits", "nodes.jsonl")))}
    res = {"nodes_dir": os.path.basename(NODES), "targets": {t: floor(plan, vis, t) for t in TARGETS}}
    print(json.dumps(res, indent=1))
    if out:
        with open(out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    main(ap.parse_args().out)
