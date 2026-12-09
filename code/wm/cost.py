"""The totals of cost_estimate.md, computed from its section-2 cost model on the real program trees.

  python -m wm.cost [--units splits/units.jsonl] [--parents ID...]   # light: reads plan/ and splits/ only
  python -m wm.cost --mirrors                                       # the quantize-then-prune mirrors (`mirrors`)
  python -m wm.cost --sealed-record OUT   # every sealed node's GPU-seconds from node.json (read by wm.decision)
  python -m wm.cost --selfcheck   # node_gpu_seconds, the measured cost of one node, on synthetic node dirs

Per parent, every node of the union of its units' paths, plus the root:
  training node   budget x 134,217,728 tokens x 6N / (PEAK_FLOPS x MFU(N)) / 3600 GPU-h; MFU of the nearest measured
                  size (< 1B 13.7%, 1-2.5B 24.2%, 2.5-5B 25.5%, >= 5B 34.5%); LoRA costed like full FT
  every node      load 2 s + probe 8.5 s + NLL 27 s at 0.6B, each linear in N (floors 2 / 5 / 10 s)
  compression     35 s at 0.6B, linear in N
  endpoint        downstream 140 s at 0.6B, linear in N (floor 60 s)
Rows: size tier x broad / dense tree. These are model numbers.
"""
import argparse
import json
import os
from collections import Counter, defaultdict

REPO = "."
PEAK_FLOPS = float(os.environ.get("LLMWM_PEAK_FLOPS", "1e15"))  # dense bf16 peak FLOP/s of the GPU in use
TOKENS_B = 256 * 256 * 2048  # 256 steps x 256 rows x 2048 tokens
DENSE_N = 200  # programs per dense-tier parent (wm/programs.py dense_set)


def mfu(n):
    return 0.137 if n < 1e9 else 0.242 if n < 2.5e9 else 0.255 if n < 5e9 else 0.345


def lin(sec_at_06b, n, floor=0.0):
    return max(floor, sec_at_06b * n / 6.0e8)


def tier(n):
    return "1. < 1B" if n < 1e9 else "2a. 1-5B" if n < 5e9 else "2b. 5-10B" if n < 1e10 else "3. >= 10B"


def node_gpu_seconds(d):
    """the measured GPU-seconds of one node dir, its training or compression and its labels, each once.
    Every part is already wall time x GPUs (wm.common.Timer(gpus=world)). A node labelled by the job that made it
    (one GPU) has the same parts in node.json and labels.json; a multi-GPU training is labelled by a job of its own,
    whose parts are in labels.json only. A root has labels.json only. Reads gpu_seconds, never a label value."""
    part = lambda f: (json.load(open(f)).get("gpu_seconds") or {}) if os.path.exists(f) else {}
    tot = lambda g: sum(v for v in g.values() if isinstance(v, (int, float))) if isinstance(g, dict) else float(g)
    nj, lj = part(os.path.join(d, "node.json")), part(os.path.join(d, "labels.json"))
    same_job = isinstance(nj, dict) and any(k.startswith("nll_") for k in nj)  # the labelling parts are in node.json
    return tot(nj) + (0.0 if same_job else tot(lj))


def selfcheck():
    import tempfile
    cases = {"compress": ({"load": 1, "action": 2, "nll_heldout_c4": 3}, {"load": 1, "action": 2, "nll_heldout_c4": 3}, 6),
             "train-1gpu": ({"train": 10, "nll_heldout_c4": 3}, {"train": 10, "nll_heldout_c4": 3}, 13),
             "train-2gpu": ({"load": 2, "train": 20, "save": 1}, {"load": 1, "probe": 1, "nll_heldout_c4": 3}, 28),
             "root": (None, {"load": 1, "nll_heldout_c4": 3}, 4), "not done": (None, None, 0)}
    with tempfile.TemporaryDirectory() as t:
        for name, (nj, lj, want) in cases.items():
            d = os.path.join(t, name)
            os.makedirs(d)
            for f, g in (("node.json", nj), ("labels.json", lj)):
                if g is not None:
                    json.dump({"gpu_seconds": g, "world_size": 2 if name == "train-2gpu" else 1}, open(os.path.join(d, f), "w"))
            assert node_gpu_seconds(d) == want, (name, node_gpu_seconds(d), want)
        # a sealed node's GPU-seconds from node.json only; its labels.json is never opened
        lab_model = lin(2, 6e8, 2) + lin(8.5, 6e8, 5) + lin(27, 6e8, 10)
        for name, (nj, want) in {"same job": ({"load": 1, "action": 2, "nll_heldout_c4": 3}, 6),
                                 "own label job": ({"load": 2, "train": 20}, 22 + lab_model), "not done": (None, None)}.items():
            d = os.path.join(t, "sealed", name)
            os.makedirs(d)
            if nj is not None:
                json.dump({"gpu_seconds": nj}, open(os.path.join(d, "node.json"), "w"))
            open(os.path.join(d, "labels.json"), "w").write("{}")
            os.chmod(os.path.join(d, "labels.json"), 0)  # an open would raise PermissionError
            assert sealed_gpu_seconds(d, 6e8, False) == want, (name, sealed_gpu_seconds(d, 6e8, False), want)
        assert sealed_gpu_seconds(os.path.join(t, "sealed", "own label job"), 6e8, True) == 22 + lab_model + lin(140, 6e8, 60)
    print("cost self-check passed")


def sealed_gpu_seconds(d, params, endpoint):
    """the GPU-seconds of a sealed node, its labels.json never opened.
    - Measured: the parts node.json records (the training or compression, and the labels when the job that made the
      node labelled it too).
    - A node labelled by a job of its own (a multi-GPU training) has no labelling parts in node.json. For those the
      section-2 model of the labels is added: load, probe and NLL, plus downstream at an endpoint.
    None when there is no node.json (the node is not computed)."""
    f = os.path.join(d, "node.json")
    if not os.path.exists(f):
        return None
    g = json.load(open(f)).get("gpu_seconds") or {}
    tot = sum(v for v in g.values() if isinstance(v, (int, float))) if isinstance(g, dict) else float(g)
    if not (isinstance(g, dict) and any(k.startswith("nll_") for k in g)):
        tot += lin(2, params, 2) + lin(8.5, params, 5) + lin(27, params, 10) + (lin(140, params, 60) if endpoint else 0.0)
    return tot


def sealed_record(out, nodes=None):
    """{"parent/node": GPU-seconds} for every sealed node on a registered path (both registry
    files; not visible in splits/nodes.jsonl), by sealed_gpu_seconds.
    wm.decision's break-even reads this record and not the nodes, so the dry run and the rehearsal open no file of a
    sealed node. It is written outside any stage run. It opens node.json
    only, never labels.json."""
    nodes = nodes or os.path.join(os.environ.get("LLMWM_DATA", "llmwm-data"), "nodes_v3")
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    vis = {x["node"]: x["visible"] for x in map(json.loads, open(os.path.join(REPO, "splits", "nodes.jsonl")))}
    units = [json.loads(l) for f in ("units.jsonl", "units_new_programs.jsonl") for l in open(os.path.join(REPO, "splits", f))]
    ends = {(u["parent"], u["unit"]) for u in units}
    rec, missing = {}, 0
    for p, n in sorted({(u["parent"], m) for u in units for m in u["path"]}):
        if vis.get(n):
            continue
        sec = sealed_gpu_seconds(os.path.join(nodes, p, n), reg[p]["params"], (p, n) in ends)
        if sec is None:
            missing += 1
        else:
            rec[f"{p}/{n}"] = round(sec, 3)
    with open(out, "w") as f:
        json.dump({"nodes": nodes, "sealed_nodes": len(rec), "not_computed": missing, "gpu_seconds": rec}, f)
    print(json.dumps({"sealed_nodes": len(rec), "not_computed": missing, "gpu_h": round(sum(rec.values()) / 3600, 1), "out": out}))


def parent_cost(p, last_actions, endpoints):
    n = p["params"]
    train = sum(a["budget"] * TOKENS_B * 6 * n / (PEAK_FLOPS * mfu(n)) / 3600 for a in last_actions if a["op"] == "train")
    per_node = lin(2, n, 2) + lin(8.5, n, 5) + lin(27, n, 10)
    label_s = (len(last_actions) + 1) * per_node + (endpoints + 1) * lin(140, n, 60) + \
        sum(lin(35, n) for a in last_actions if a["op"] in ("prune", "quant"))
    return train, label_s / 3600


def main(units_path, only=None):
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    nodes, ends, n_units = defaultdict(dict), defaultdict(int), defaultdict(int)
    for u in map(json.loads, open(units_path)):
        if only and u["parent"] not in only:
            continue
        for i, nid in enumerate(u["path"]):
            nodes[u["parent"]][nid] = u["program"][i]
        ends[u["parent"]] += 1
        n_units[u["parent"]] += 1
    rows = defaultdict(lambda: [0, 0, 0, 0.0, 0.0])  # parents, nodes, endpoints, training GPU-h, label + compress GPU-h
    for pid, nd in nodes.items():
        p = reg[pid]
        tr, lab = parent_cost(p, list(nd.values()), ends[pid])
        key = (tier(p["params"]), "dense" if n_units[pid] >= DENSE_N else ("compress-only" if p["compress_only"] else "broad"))
        r = rows[key]
        r[0] += 1
        r[1] += len(nd)
        r[2] += ends[pid]
        r[3] += tr
        r[4] += lab
    out = []
    for (t, kind), (np_, nn, ne, tr, lab) in sorted(rows.items()):
        out.append({"tier": t, "tree": kind, "parents": np_, "nodes": nn, "endpoints": ne, "training_gpu_h": round(tr, 1),
                    "labels_compress_gpu_h": round(lab, 1), "total_gpu_h": round(tr + lab, 1)})
    tot = {k: round(sum(o[k] for o in out), 1) for k in ("parents", "nodes", "endpoints", "training_gpu_h",
                                                          "labels_compress_gpu_h", "total_gpu_h")}
    print(json.dumps({"units": units_path, "rows": out, "total": tot}, indent=1))
    return out, tot


def test_g():
    """test_G (`splits/units_new_programs.jsonl`) by size class: a node new on its parent is trained or compressed
    and labelled (downstream at the endpoints); a prefix already registered there (labelled, checkpoint freed) is only
    rebuilt; a replicate parent costs twice. The model of `parent_cost`, which ran 34% high on training in. The v3
    replicate rule always (review of 28 Nov: without LLMWM_NODES=nodes_v3 wm.sched used the v2 rule)."""
    os.environ["LLMWM_NODES"] = "nodes_v3"
    import importlib
    from . import sched
    replicate_parents = importlib.reload(sched).replicate_parents
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    old = {(u["parent"], n) for u in map(json.loads, open(os.path.join(REPO, "splits", "units.jsonl"))) for n in u["path"]}
    g = [json.loads(l) for l in open(os.path.join(REPO, "splits", "units_new_programs.jsonl"))]
    rep, nodes, ends = replicate_parents(reg), defaultdict(dict), defaultdict(int)
    for u in g:
        nodes[u["parent"]].update(zip(u["path"], u["program"]))
        ends[u["parent"]] += 1
    size = lambda n: "< 0.2B" if n < 2e8 else "0.2-0.7B" if n < 7e8 else "0.7-1.3B" if n < 1.3e9 else ">= 1.3B"
    rows = defaultdict(lambda: [0, 0, 0, 0.0, 0.0])
    for pid, nd in nodes.items():
        n, k, tr, lab = reg[pid]["params"], 2 if pid in rep else 1, 0.0, 0.0
        for nid, a in nd.items():
            if a["op"] == "train":
                tr += a["budget"] * TOKENS_B * 6 * n / (PEAK_FLOPS * mfu(n)) / 3600
            else:
                lab += lin(35, n) / 3600
            lab += 0 if (pid, nid) in old else (lin(2, n, 2) + lin(8.5, n, 5) + lin(27, n, 10)) / 3600
        lab += ends[pid] * lin(140, n, 60) / 3600
        r = rows[size(n)]
        r[0], r[1], r[2], r[3], r[4] = r[0] + 1, r[1] + k * ends[pid], r[2] + k * len(nd), r[3] + k * tr, r[4] + k * lab
    out = {t: {"parents": a, "units_incl_replicates": b, "nodes_incl_replicates": c, "training_gpu_h": round(d, 1),
               "labels_compress_gpu_h": round(e, 1), "total_gpu_h": round(d + e, 1)} for t, (a, b, c, d, e) in sorted(rows.items())}
    tot = sum(x["total_gpu_h"] for x in out.values())
    out["total_gpu_h"], out["share_of_1.3B_and_more"] = round(tot, 1), round(out.get(">= 1.3B", {}).get("total_gpu_h", 0) / tot, 3)
    print(json.dumps(out, indent=1))
    return out


def mirrors():
    """the quantize-then-prune mirrors (splits/units_order.jsonl, the jobs of wm.mirror.jobs) by size class and scope
    (stage 1: plan/small_v3.txt minus plan/hold_v3.txt, the parents the v3 scheduler runs), compression only: a job loads
    the parent and quantizes once; a stored prefix is labelled again on the NLL sets (the bit-for-bit check), a new one
    completely (probe, NLL, downstream); every leaf is pruned and labelled as an endpoint; on the replicate parents the
    jobs again with calib2 as wm.mirror.jobs lists them. The model of `parent_cost`; the v3 replicate rule always, as
    `test_g`. Also: the replicated pairs per bit width (both orders measured twice; RTN with magnitude repeats bit for
    bit and is counted apart)."""
    os.environ["LLMWM_NODES"] = "nodes_v3"
    import importlib
    from . import sched
    replicate_parents, data_free = importlib.reload(sched).replicate_parents, sched.data_free
    from .mirror import SPLITS, jobs, registry
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    rows_, nodes_ = registry()
    rep = replicate_parents(reg)
    stage1 = set(open(os.path.join(SPLITS, "..", "plan", "small_v3.txt")).read().split()) - \
        set(open(os.path.join(SPLITS, "..", "plan", "hold_v3.txt")).read().split())
    size = lambda n: "< 0.2B" if n < 2e8 else "0.2-0.7B" if n < 7e8 else "0.7-1.3B" if n < 1.3e9 else ">= 1.3B"
    label = lambda n: lin(8.5, n, 5) + lin(27, n, 10) + lin(140, n, 60)
    out = defaultdict(lambda: {"parents": set(), "jobs": 0, "replicate_jobs": 0, "leaves": 0, "new_prefixes": 0, "gpu_h": 0.0})
    for j in jobs(rows_, nodes_, rep):
        n = reg[j["parent"]]["params"]
        sec = lin(2, n, 2) + lin(35, n) + (lin(27, n, 10) if j["prefix_kind"] == "stored" else label(n)) + \
            len(j["leaves"]) * (lin(35, n) + label(n))
        for k in (("stage 1" if j["parent"] in stage1 else "later", size(n)), ("all", size(n)), ("all", "total")):
            r = out[k]
            r["parents"].add(j["parent"])
            r["jobs"] += 1
            r["replicate_jobs"] += j["replicate"]
            r["leaves"] += len(j["leaves"])
            r["new_prefixes"] += j["prefix_kind"] == "new"
            r["gpu_h"] += sec / 3600
    table = {f"{a} / {b}": {**v, "parents": len(v["parents"]), "gpu_h": round(v["gpu_h"], 1)} for (a, b), v in sorted(out.items())}
    on = [r for r in rows_ if r["parent"] in rep and not all(map(data_free, r["program"]))]
    count = lambda rs: dict(sorted(Counter(r["program"][0]["bits"] for r in rs).items()))
    res = {"cost": table, "replicated_pairs_by_bits": count(on),
           "replicated_pairs_by_bits_visible": count([r for r in on if r["split"] != "order_test"]),
           "data_free_pairs_on_replicate_parents": sum(r["parent"] in rep and all(map(data_free, r["program"])) for r in rows_)}
    print(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(REPO, "splits", "units.jsonl"))
    ap.add_argument("--parents", nargs="*")
    ap.add_argument("--test-g", action="store_true")
    ap.add_argument("--mirrors", action="store_true", help="#52, the quantize-then-prune mirrors")
    ap.add_argument("--sealed-record", metavar="OUT", help="#54: the GPU-seconds of every sealed node, from node.json only")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.sealed_record:
        sealed_record(a.sealed_record)
    else:
        selfcheck() if a.selfcheck else test_g() if a.test_g else mirrors() if a.mirrors else main(a.units, set(a.parents) if a.parents else None)
