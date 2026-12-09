"""the quantize-then-prune mirrors, one job per (parent, quantization Q): quantize once, then every pruner of that
prefix from a copy of the quantized weights, each result labelled like a leaf in the same process and never stored.

  python -m wm.mirror PARENT_DIR PREFIX_DIR 'Q_JSON' --prefix stored|new --leaf LEAF_DIR 'P_JSON' [--leaf LEAF_DIR 'P_JSON' ...]
  LLMWM_NODES=nodes_v3 python -m wm.mirror plan [PARENT_ID ...]   # the jobs of splits/units_order.jsonl (light, no torch)

A stored checkpoint is in the root's dtype and a quantized model is a leaf, so one process does:
1. load the parent in fp32 and apply Q: the code path of wm.node for the single-action node (Q);
2. the prefix. stored (a registered single-action unit, or a node an earlier job labelled): the four NLL sets again,
   compared bit for bit with its stored ones (`wm.run_labels.nll_check`); the result goes to every leaf dir as
   prefix_check.json, and a mismatch or a missing set stops the job (exit 1, never retried). new: labelled completely
   (probe, downstream, NLL sets) into PREFIX_DIR like a quantized node of wm.node; if an earlier attempt of this job
   labelled it, it is checked like a stored one;
3. per leaf (a pruner of this prefix; a leaf whose labels.json exists is skipped): the decoder linears restored from the
   CPU copy of their quantized weights, P applied to these fp32 fake-quantized weights (never rounded to the root's
   dtype; magnitude with ties broken by position, `"ties": "position"`, also for 2:4), every non-zero weight asserted
   equal to its value after Q;
4. labelled like a leaf (probe, downstream, the four NLL sets); node.json records the share of exact zeros after Q and
   after P and, for magnitude, the share of weights whose score equals the threshold.
Q and P may name the calibration split as in wm.node ("calib" default, "calib2" for the replicates). No label value
is printed. Done: a node's labels.json (the prefix's for new, every leaf's for the job).
"""
import argparse
import json
import math
import os
import sys

SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")
NLL_SETS = ("heldout_fwe", "heldout_c4", "wikitext_val", "heldout_wiki26")  # wm.run_labels.NLL_SPLITS (asserted in run)


def registry(splits=SPLITS):
    """(rows of units_order.jsonl, rows of nodes_order.jsonl), written by `python -m wm.splits order`."""
    rd = lambda f: [json.loads(l) for l in open(os.path.join(splits, f))]
    return rd("units_order.jsonl"), rd("nodes_order.jsonl")


def jobs(order_units, order_nodes, rep=frozenset()):
    """One job per (parent, Q) of the mirror registry, in file order: {name, parent, quant, prefix (node id),
    prefix_kind, leaves [{node, prune}], replicate}. prefix_kind "stored": the prefix's labels exist (a registered unit)
    or come from another job, which must have finished; "new": this job labels it. On a replicate parent (rep:
    wm.sched.replicate_parents under the v3 rule) a second job with calib2, as wm.sched copies a tree: a GPTQ prefix
    has its copy (id + "r"; stored where the unit (Q) is registered, since wm.sched labels that copy, else new) and every
    leaf is copied; an RTN prefix is data-free, so it is its own copy (stored: from the unit or the first job) and only
    its Wanda leaves are copied (RTN with magnitude repeats bit for bit, reported apart as in wm.noise)."""
    from .sched import data_free
    registered = {n["node"]: n["registered"] for n in order_nodes}
    by = {}
    for u in order_units:
        q, p = u["program"]
        pre, leaf = u["path"]
        j = by.setdefault((u["parent"], pre), {"name": f"llmwm_m_{pre}", "parent": u["parent"], "quant": q, "prefix": pre,
                                                "prefix_kind": "stored" if registered[pre] else "new", "leaves": [],
                                                "replicate": False})
        j["leaves"].append({"node": leaf, "prune": p})
    out = list(by.values())
    for j in list(out):
        if j["parent"] not in rep:
            continue
        free = data_free(j["quant"])
        leaves = [{"node": x["node"] + "r", "prune": {**x["prune"], "calib": "calib2"}} for x in j["leaves"]
                  if not (free and data_free(x["prune"]))]
        if leaves:
            out.append({"name": j["name"] + "r", "parent": j["parent"], "quant": j["quant"] if free else {**j["quant"], "calib": "calib2"},
                        "prefix": j["prefix"] if free else j["prefix"] + "r", "prefix_kind": "stored" if free else j["prefix_kind"],
                        "leaves": leaves, "replicate": True})
    return out


def command(job, snapshot, nodes_dir):
    """The arguments after a batch job for one job (one GPU, as wm.sched's compression nodes)."""
    d = lambda n: os.path.join(nodes_dir, job["parent"], n)
    cmd = ["-m", "wm.mirror", snapshot, d(job["prefix"]), json.dumps(job["quant"]), "--prefix", job["prefix_kind"]]
    for x in job["leaves"]:
        cmd += ["--leaf", d(x["node"]), json.dumps(x["prune"])]
    return cmd


def state(job, nodes_dir):
    """done (every leaf has labels.json), failed (a prefix check did not repeat bit for bit: a hand is needed), waiting
    (a stored prefix without its labels on the four NLL sets yet) or ready."""
    d = lambda n: os.path.join(nodes_dir, job["parent"], n)
    if all(os.path.exists(os.path.join(d(x["node"]), "labels.json")) for x in job["leaves"]):
        return "done"
    for x in job["leaves"]:
        f = os.path.join(d(x["node"]), "prefix_check.json")
        if os.path.exists(f) and not json.load(open(f))["identical"]:
            return "failed"
    need = ["labels.json"] + [f"nll_{s}.npy" for s in NLL_SETS]
    if job["prefix_kind"] == "stored" and not all(os.path.exists(os.path.join(d(job["prefix"]), f)) for f in need):
        return "waiting"
    return "ready"


def est_minutes(job, params):
    """Expected minutes of one job: wm.sched's rule for a compression node (5 + 5 per B parameters) for every node the job
    labels completely (each leaf, a new prefix), plus 5 for the load, Q and the prefix check. Measured on AMD-Llama-135m
    (one GPU to itself): about 4 minutes per labelled node, 3.6 of them downstream."""
    return int(5 + (len(job["leaves"]) + (job["prefix_kind"] == "new")) * (5 + 5 * params / 1e9))


def magnitude_ties(ws, sparsity):
    """The share of weights whose magnitude score (|W|, an existing 0 lowest) equals the threshold of its matrix
    (unstructured: the int(numel x sparsity)-th smallest score) or of its group of four (2:4: the second smallest), finite
    thresholds only (at an existing 0 nothing new is pruned); divided: the share in a tie that the threshold splits, where
    position decided. 2:4 also: groups_topk_differs, groups whose mask under the forward rule (topk) differs from position
    on this device."""
    import torch
    from .compress import _nm_mask
    tied = divided = total = differ = 0
    for w in ws:
        s = w.abs()
        s[w == 0] = -math.inf
        total += w.numel()
        if sparsity == "2:4":
            g = s.reshape(s.shape[0], -1, 4)
            v = g.sort(dim=-1).values
            t = v[..., 1:2]
            eq = (g == t) & torch.isfinite(t)
            tied += int(eq.sum())
            divided += int((eq & (v[..., 2:3] == t)).sum())
            differ += int((_nm_mask(s) != _nm_mask(s, stable=True)).reshape(g.shape).any(-1).sum())
        else:
            k, v = int(w.numel() * sparsity), s.flatten().sort().values
            if k == 0 or not math.isfinite(v[k - 1].item()):
                continue
            n = int((v == v[k - 1]).sum())
            tied += n
            divided += n if k < v.numel() and v[k] == v[k - 1] else 0
    return {"at_threshold": tied / total, "divided": divided / total, **({"groups_topk_differs": differ} if sparsity == "2:4" else {})}


def run(parent_dir, prefix_dir, q, leaves, kind):
    import torch
    from .common import Timer, decoder_layers, load_model, rows, token_dir, write_json
    from .compress import FALLBACKS, _linears, apply, check
    from .run_labels import NLL_SPLITS, label, nll_check
    assert tuple(NLL_SPLITS) == NLL_SETS
    assert q["op"] == "quant" and q["method"] in ("rtn", "gptq"), q
    assert leaves and all(p["op"] == "prune" and p["method"] in ("wanda", "magnitude") for _, p in leaves), leaves
    done = lambda d: os.path.exists(os.path.join(d, "labels.json"))
    todo, labelled = [(d, p) for d, p in leaves if not done(d)], done(prefix_dir)
    if kind == "stored" and not (labelled and all(os.path.exists(os.path.join(prefix_dir, f"nll_{s}.npy")) for s in NLL_SPLITS)):
        raise SystemExit(f"stored prefix {prefix_dir} has no labels on the four NLL sets: the job waits for it")
    if not todo and labelled:
        print(json.dumps({"done": [d for d, _ in leaves]}), flush=True)
        return
    job = Timer()  # load, Q, the copy and the prefix's check or labels: shared by the leaves
    td = token_dir(parent_dir)
    with job("load"):
        model = load_model(parent_dir, torch.float32)
    with job("action"):
        apply(model, q, rows(td, q.get("calib", "calib")))
    qcheck, fallbacks = check(model, q), list(FALLBACKS)
    lins = [m for layer in decoder_layers(model) for m in _linears(layer).values()]  # every weight Q and P touch
    with job("copy"):
        saved = [m.weight.data.to("cpu", copy=True) for m in lins]
    if labelled:  # the four NLL sets again, compared bit for bit with the stored ones
        res = {"kind": "mirror prefix", "prefix": prefix_dir, **nll_check(model, td, prefix_dir, job)}
        for d, _ in todo:
            os.makedirs(d, exist_ok=True)
            write_json(os.path.join(d, "prefix_check.json"), res)
        ok = res["identical"] and len(res["sets"]) == len(NLL_SPLITS)
        print(json.dumps({"prefix": prefix_dir, "identical": ok, "sets": {s: v["identical"] for s, v in res["sets"].items()}}), flush=True)
        if not ok:
            sys.exit(1)
    else:  # a new single-action node (Q), labelled completely as wm.node labels a quantized node
        os.makedirs(prefix_dir, exist_ok=True)
        node = {"parent": parent_dir, "action": q, "check": qcheck, "stored_dtype": None, "source": "wm.mirror (#52)",
                **({"hinv_fallbacks": fallbacks} if fallbacks else {})}
        write_json(os.path.join(prefix_dir, "node.json"), node)
        node["gpu_seconds"] = label(model, parent_dir, td, prefix_dir, job, with_probe=True, with_downstream=True)["gpu_seconds"]
        write_json(os.path.join(prefix_dir, "node.json"), node)
        res = "labelled in this job"
        print(json.dumps({"prefix": prefix_dir, "labelled": True, "check": qcheck}), flush=True)
    shared = dict(job.parts)
    for d, p in todo:
        t = Timer()
        os.makedirs(d, exist_ok=True)
        with t("restore"):
            for m, w in zip(lins, saved):
                m.weight.data.copy_(w)
        p_run = {**p, "ties": "position"} if p["method"] == "magnitude" else p
        ties = magnitude_ties([m.weight.data for m in lins], p["sparsity"]) if p["method"] == "magnitude" else None
        with t("action"):
            apply(model, p_run, rows(td, p.get("calib", "calib")))
        for m, w in zip(lins, saved):  # the w-bit model under a mask: no kept weight moved, no zero came back
            assert torch.equal(m.weight.data, w.to(m.weight.device).masked_fill(m.weight.data == 0, 0)), "a kept weight left its value after Q"
        c = {**check(model, p), "max_levels_in_group": check(model, q)["max_levels_in_group"]}
        node = {"parent": parent_dir, "prefix": prefix_dir, "program": [q, p], "action": p_run, "check": c,
                "zeros": {"after_q": qcheck["sparsity"], "after_p": c["sparsity"], "target": 0.5 if p["sparsity"] == "2:4" else p["sparsity"]},
                **({"ties": ties} if ties else {}), "on_grid": True, "stored_dtype": None, "prefix_check": res,
                **({"prefix_hinv_fallbacks": fallbacks} if fallbacks else {}),
                "job_gpu_seconds": shared, "job_leaves": len(todo), "source": "wm.mirror (#52)"}
        write_json(os.path.join(d, "node.json"), node)
        node["gpu_seconds"] = label(model, parent_dir, td, d, t, with_probe=True, with_downstream=True)["gpu_seconds"]
        write_json(os.path.join(d, "node.json"), node)
        print(json.dumps({"leaf": d, "action": p_run, "check": c, "zeros": node["zeros"], "ties": ties, "gpu_seconds": t.parts}), flush=True)


def plan(pids):
    """The jobs (all, or of these parents) with their state and command lines; needs LLMWM_NODES=nodes_v3 (the v3
    replicate rule and node tree)."""
    from collections import Counter
    from .sched import NODES, V2, Plan, replicate_parents
    assert not V2, "set LLMWM_NODES=nodes_v3"
    p = Plan()
    js = jobs(*registry(), replicate_parents(p.parents))
    print(json.dumps({"jobs": len(js), "leaves": sum(len(j["leaves"]) for j in js), "replicate_jobs": sum(j["replicate"] for j in js),
                      "by_prefix_kind": dict(Counter(j["prefix_kind"] for j in js)), "nodes_dir": NODES}))
    for j in js:
        if j["parent"] in pids:
            snap = p.snapshot(j["parent"]) or "<snapshot missing>"
            print(json.dumps({**j, "state": state(j, NODES), "minutes": est_minutes(j, p.parents[j["parent"]]["params"]),
                              "sbatch": ["-J", j["name"], "jobs/gpu1.sbatch"] + command(j, snap, NODES)}))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("parent_dir", help="the parent's checkpoint (the released snapshot)")
    ap.add_argument("prefix_dir", help="node dir of the single-action node (Q)")
    ap.add_argument("quant", help="Q as JSON")
    ap.add_argument("--prefix", choices=("stored", "new"), required=True)
    ap.add_argument("--leaf", nargs=2, action="append", metavar=("LEAF_DIR", "P_JSON"), required=True)
    a = ap.parse_args(argv)
    run(a.parent_dir, a.prefix_dir, json.loads(a.quant), [(d, json.loads(p)) for d, p in a.leaf], a.prefix)


if __name__ == "__main__":
    plan(set(sys.argv[2:])) if sys.argv[1:2] == ["plan"] else main(sys.argv[1:])
