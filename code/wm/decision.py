"""Decision-level result of stage 1.

  python -m wm.decision ROWS METHOD OUT.md [--tabular NAME] [--baselines A,B,...] [--train-gpuh H] [--infer-gpuh-per-unit H]
      [--sealed-gpu-seconds FILE]   # default DATA/analysis/v3/sealed_gpu_seconds.json (wm.cost --sealed-record)
  python -m wm.decision --registry    # the groups per test split from the registry alone (no label)
  python -m wm.decision --selfcheck

ROWS: the row file the test views came from (unsealed; with LLMWM_STAGE1=dry the visible one). METHOD / --tabular as in
wm.stage1; the predictions are read the same way (wm.stage1.model). For every scored parent and compression target with
a default recipe (4-bit: GPTQ 4-bit alone; 50%: SparseGPT 50% alone; 2:4: SparseGPT 2:4 alone; 50% + 4-bit: SparseGPT
50% then GPTQ 4-bit) and at least 2 of the entry's scored units (section 7): the candidates are the entry's
scored units, the reference is the d of the parent's default-recipe unit, whichever split it is in, when that label may
be read (visible, an anchor on a training parent; or a unit of a split this stage opens, e.g. the parent's own test_B /
test_C split; exposed units never); a group whose default is not registered on the parent, or not readable, is counted
and left out. Every list is in node order before it is scored, resampled or drawn from.
  pick      d of the program the model ranks first (lowest mu) minus d of the default (negative = less damage), for the
            method, every baseline (wm.stage1.STAGE1_BASE; one without predictions stops the run) and the best program
            in hindsight; programs tied at the lowest mu are a random pick among them, so the mean over the tied (twenty-third pass); C4 and accloss (where defined); mean over the parent's targets, then over parents,
            95% CI over clusters (runs; lineages on test_C; 2,000 resamples)
  budget    at the GPU-h (wm.cost model: the program's steps and one evaluation) of the default, of the group's cheapest
            program with one recovery step, of its median program, and without limit: the best d among the longest prefix
            of the model's ranking that fits, against the default plus programs in random order (200 orders) that fit,
            and the best candidate in hindsight; a tie in a ranking is broken every way and the mean taken (200 drawn
            orders when there are more); groups where no prefix fits, or without a program with one recovery step, are
            counted
  break-even (with --train-gpuh, the predictor's training, and --infer-gpuh-per-unit) GPU-h of the data the predictor was
            built from (the measured cost of every node on the path of a training, val or calib row of the
            val view and of their roots, each once; a visible node by wm.cost.node_gpu_seconds, a sealed one from the
            record of wm.cost --sealed-record, --sealed-gpu-seconds) plus training, against the GPU-h saved per new
            parent (running every candidate of each target group minus running the pick and the predictor's inference)
"""
import itertools
import json
import math
import os
import random
import statistics as st
import sys
from collections import Counter, defaultdict

from .clusters import load as clusters
from .cost import PEAK_FLOPS, TOKENS_B, lin, mfu, node_gpu_seconds
from .dataset import DATA, STAGE1, registry, views
from .metrics import comp_target
from .predictor import accloss
from .stage1 import REG, REPO, STAGE1_BASE, entries, model

SEALED_GPUS = os.path.join(DATA, "analysis", "v3", "sealed_gpu_seconds.json")  # wm.cost --sealed-record (23rd pass)

DEFAULT = {"4 bit": [{"op": "quant", "method": "gptq", "bits": 4}],
           "50%": [{"op": "prune", "method": "sparsegpt", "sparsity": 0.5}],
           "2:4": [{"op": "prune", "method": "sparsegpt", "sparsity": "2:4"}],
           "50% + 4 bit": [{"op": "prune", "method": "sparsegpt", "sparsity": 0.5}, {"op": "quant", "method": "gptq", "bits": 4}]}
BUDGETS = ("default", "one recovery", "median", "unlimited")  # comment (eighteenth pass): the cost of the default
# recipe, of the group's cheapest program with one recovery step, of its median program, and no limit


def cap(b, ns, rows, dflt, n_):
    """GPU-h budget b of a target group (candidates ns, default dflt) on a parent of n_ parameters, or None (no such
    program)."""
    c = {n: cost(rows[n]["program"], n_) for n in ns}
    if b == "default":
        return cost(rows[dflt]["program"], n_)
    if b == "one recovery":
        one = [c[n] for n in ns if sum(a["op"] == "train" for a in rows[n]["program"]) == 1]
        return min(one) if one else None
    return st.median(c.values()) if b == "median" else float("inf")


def tied_mean(ns, key, f):
    """f of the pick of argmin key over ns when ties at the lowest key are a random pick among
    them: the mean of f over the tied set."""
    m = min(map(key, ns))
    return st.mean(f(n) for n in ns if key(n) == m)


def tie_orders(ns, key, rng, k=200):
    """the ranking of ns by key with every tie broken every way, so that a tie counts as a
    random order among the tied (the budget walk then takes the mean over these orders). All orders when there are at
    most k, else k drawn with rng. ns in node order within a tied block."""
    blocks = [list(g) for _, g in itertools.groupby(sorted(ns, key=key), key=key)]
    if math.prod(math.factorial(len(b)) for b in blocks) <= k:
        return [[n for blk in combo for n in blk] for combo in itertools.product(*(itertools.permutations(b) for b in blocks))]
    return [[n for b in blocks for n in rng.sample(b, len(b))] for _ in range(k)]


def step_gpuh(a, n):
    if a["op"] == "train":
        return a["budget"] * TOKENS_B * 6 * n / (PEAK_FLOPS * mfu(n)) / 3600
    return lin(35, n) / 3600  # prune / quant (wm.cost)


def cost(program, n):
    """GPU-h of running a program and evaluating its endpoint once (load + NLL; wm.cost)."""
    return sum(step_gpuh(a, n) for a in program) + (lin(2, n, 2) + lin(27, n, 10)) / 3600


def same(p, q):
    norm = lambda prog: [{k: v for k, v in a.items() if k in ("op", "method", "bits", "sparsity")} for a in prog]
    return norm(p) == norm(q)


def cluster_mean_ci(vals, cl, boot=2000, seed=0):
    """vals: {parent: value}. Mean over parents, 95% bootstrap CI resampling clusters (each with all its parents)."""
    by = defaultdict(list)
    for p, v in vals.items():
        by[cl[p]].append(v)
    keys, rng = sorted(by), random.Random(seed)  # resampled in a fixed order
    if not keys:
        return None
    draws = []
    for _ in range(boot):
        xs = [v for k in rng.choices(keys, k=len(keys)) for v in by[k]]
        draws.append(st.mean(xs))
    draws.sort()
    return {"mean": st.mean(vals.values()), "ci": [draws[int(0.025 * (boot - 1))], draws[int(0.975 * (boot - 1))]],
            "parents": len(vals), "clusters": len(keys)}


def default_units(units):
    """{(parent, target): unit} of the registered default-recipe units (registry records, both files)."""
    return {(u["parent"], t): u["unit"] for u in sorted(units, key=lambda u: u["unit"]) for t, prog in DEFAULT.items()
            if same(u["program"], prog)}


def groups(units, rows, dflt, readable):
    """{(parent, target): (candidates, reference)} for every target of DEFAULT with at least 2 of the
    entry's scored units (units: node -> record with parent; the candidates in node order); the reference is the
    parent's default-recipe unit (dflt) if readable(node), else None. Also the groups without one, by reason."""
    g = defaultdict(list)
    for n in sorted(units):
        t = comp_target(rows[n]["program"])
        if t in DEFAULT:
            g[(units[n]["parent"], t)].append(n)
    out, left = {}, Counter()
    for k in sorted(g):
        if len(g[k]) >= 2:
            d = dflt.get(k)
            why = "default not registered on the parent" if d is None else None if readable(d) else "default label not readable"
            out[k] = (g[k], None if why else d)
            left.update([why] if why else [])
    return out, dict(left)


def registry_table(scope=None):
    """from the registry alone (no label): per test split, the groups of at least 2 scored units (the
    stage's parents, plan/small_v3.txt, exposed units out) with a default-recipe target, those whose default is among
    the scored units (the rule before), those with a readable reference now, and those left out, by reason."""
    units = registry(REPO)
    stage = set(open(scope or os.path.join(REPO, "plan", "small_v3.txt")).read().split())
    exposed = {json.loads(l)["unit"] for l in open(os.path.join(REPO, "splits", "exposed.jsonl"))}
    vis = {x["node"]: x["visible"] for x in map(json.loads, open(os.path.join(REPO, "splits", "nodes.jsonl")))}
    opened = {u["unit"] for u in units if u["split"].startswith("test") and u["parent"] in stage and u["unit"] not in exposed}
    rows, dflt, out = {u["unit"]: u for u in units}, default_units(units), {}
    for s in sorted({u["split"] for u in units if u["unit"] in opened}):
        G, left = groups({n: rows[n] for n in opened if rows[n]["split"] == s}, rows, dflt, lambda n: vis.get(n) or n in opened)
        out[s] = {"groups": len(G), "default among the scored units (before #54)": sum(dflt.get(k) in ns for k, (ns, _) in G.items()),
                  "with a readable default (now)": sum(d is not None for _, d in G.values()), **left}
    return out


def main(rows_path, method, out, tabular=None, baselines=None, train_gpuh=None, infer=None, sealed_gpus=SEALED_GPUS):
    rows = {r["node"]: r for r in map(json.loads, open(rows_path))}
    acc = {n: accloss(r, REG[r["parent"]]) for n, r in rows.items()}
    names = [method] + list(baselines or [b for b in STAGE1_BASE if not b.startswith("law")])
    res, md = {"method": method, "tabular": tabular, "entries": {}}, [f"# Stage 1, decision level: {method} (eval_plan.md section 7)\n"]
    CL = {"run": clusters("run"), "lineage": clusters("lineage")}
    exposed = {json.loads(l)["unit"] for l in open(os.path.join(REPO, "splits", "exposed.jsonl"))}
    defaults = default_units(registry(REPO))
    readable = lambda n: n in rows and n not in exposed  # the row file: visible rows and the units this stage opens
    for e, view, claims, ck, keep in entries():
        P = {nm: model(nm, view, tabular) for nm in names}
        if any(not P[nm] for nm in names):  # a registered model without predictions fails, never a shorter table
            raise SystemExit(f"decision: entry {e} (view {view}) has no predictions of {[nm for nm in names if not P[nm]]}")
        units = {n: u for n, u in sorted(P[method].items()) if keep is None or keep(u)}
        G, left = groups(units, rows, defaults, readable)
        G = {k: v for k, v in G.items() if v[1] is not None}
        if not G:
            res["entries"][e] = {"groups": 0, "left_out": left}
            continue
        x = {"groups": len(G), "left_out": left, "pick": {}, "budget": {}}
        for target in ("c4", "accloss"):
            lab = (lambda n: rows[n]["d_root"]["heldout_c4"]["d"]) if target == "c4" else (lambda n: acc.get(n))
            for nm in names + ["hindsight"]:
                per = defaultdict(list)
                for (p, t), (ns, ref) in G.items():
                    ns = [n for n in ns if lab(n) is not None and (nm == "hindsight" or n in P[nm])]  # node order
                    if len(ns) < 2 or lab(ref) is None:
                        continue
                    # programs tied at the lowest mu are a random pick among them (the mean over the tied)
                    picked = min(map(lab, ns)) if nm == "hindsight" else tied_mean(ns, lambda n: P[nm][n]["mu"], lab)
                    per[p].append(picked - lab(ref))
                vals = {p: st.mean(v) for p, v in per.items()}
                if vals:
                    x["pick"][f"{target}/{nm}"] = cluster_mean_ci(vals, CL[ck])
        rng, trng = random.Random(7), random.Random(11)  # trng: the tie orders, apart from the random strategy's draws
        for b in BUDGETS:
            for nm in names + ["random", "hindsight"]:
                per, none = defaultdict(list), 0
                for (p, t), (ns, dflt) in G.items():
                    n_ = REG[p]["params"]
                    d = lambda n: rows[n]["d_root"]["heldout_c4"]["d"]
                    cp = cap(b, ns, rows, dflt, n_)
                    if cp is None:  # no program with one recovery step in the group
                        none += 1
                        continue
                    cp += 1e-12
                    if nm == "hindsight":
                        # the best program that fits, the default among them (it is not always a candidate)
                        fit = [n for n in sorted(set(ns) | {dflt}) if cost(rows[n]["program"], n_) <= cp]
                        if fit:
                            per[p].append(min(map(d, fit)) - d(dflt))
                        else:
                            none += 1
                        continue
                    rest = [n for n in ns if n != dflt]  # node order; the default is not always a candidate
                    orders = ([[dflt] + rng.sample(rest, len(rest)) for _ in range(200)] if nm == "random"
                              else tie_orders([n for n in ns if n in P[nm]], lambda n: P[nm][n]["mu"], trng))  # ties: every order
                    got = []
                    for order in orders:
                        s, run = 0.0, []
                        for n in order:
                            s += cost(rows[n]["program"], n_)
                            if s > cp:
                                break
                            run.append(n)
                        if run:
                            got.append(min(map(d, run)) - d(dflt))
                    if got:
                        per[p].append(st.mean(got))
                    else:
                        none += 1
                vals = {p: st.mean(v) for p, v in per.items()}
                if vals:
                    x["budget"][f"{b}/{nm}"] = {**cluster_mean_ci(vals, CL[ck]), "groups_without_a_fit": none}
        if train_gpuh is not None and infer is not None:  # break-even (section 7)
            saved = defaultdict(float)
            for (p, t), (ns, _) in G.items():
                n_ = REG[p]["params"]
                pick_cost = tied_mean([n for n in ns if n in P[method]], lambda n: P[method][n]["mu"],
                                      lambda n: cost(rows[n]["program"], n_))  # a tie: the mean cost of the tied picks
                saved[p] += sum(cost(rows[n]["program"], n_) for n in ns) - pick_cost - infer * len(ns)
            x["saved_gpuh_per_parent"] = st.mean(saved.values())
        res["entries"][e] = x
    if train_gpuh is not None:
        tr, sc, ca = views(list(rows.values()), "v3")["val"]  # the rows the predictor was built from
        vis = {x["node"]: x["visible"] for x in map(json.loads, open(os.path.join(REPO, "splits", "nodes.jsonl")))}
        # a sealed node is costed from the record of wm.cost --sealed-record (its node.json, written
        # outside any stage run), in every mode; no file of a sealed node is opened here (the dry run and the rehearsal
        # have the audit hook of wm.dataset.rehearsal_guard)
        sealed = json.load(open(sealed_gpus))["gpu_seconds"]
        data = built_gpuh(tr + sc + ca, registry(REPO), os.path.join(DATA, "nodes_v3"), vis, sealed)
        res["break_even"] = {"training_data_gpuh": data, "predictor_training_gpuh": train_gpuh, "sealed_record": sealed_gpus,
                             "parents": {e: (data + train_gpuh) / x["saved_gpuh_per_parent"] for e, x in res["entries"].items()
                                         if x.get("saved_gpuh_per_parent", 0) > 0}}
    fmt = lambda c: "-" if not c else f"{c['mean']:+.4f} [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}] ({c['parents']} parents / {c['clusters']} clusters)"
    for e, x in res["entries"].items():
        md += [f"## {e} ({x['groups']} target groups with a default recipe; left out: {json.dumps(x['left_out'])})\n"]
        if not x["groups"]:  # a stated reason for an empty entry
            md += ["No group: " + ("every group's default is left out, as counted above.\n" if x["left_out"] else
                                   "no parent has 2 scored units of a compression target with a default recipe.\n")]
            continue
        md += ["Pick minus default (lower is better):", "",
               "| model | C4 (nats) | accloss |", "|---|---|---|"]
        for nm in names + ["hindsight"]:
            md.append(f"| {nm} | {fmt(x['pick'].get(f'c4/{nm}'))} | {fmt(x['pick'].get(f'accloss/{nm}'))} |")
        md += ["", "Under a GPU-h budget (best d minus default, C4):", "", "| model | " + " | ".join(BUDGETS) + " |",
               "|---|" + "---|" * len(BUDGETS)]
        for nm in names + ["random", "hindsight"]:
            md.append(f"| {nm} | " + " | ".join(fmt(x["budget"].get(f"{b}/{nm}")) for b in BUDGETS) + " |")
        md.append("")
    if "break_even" in res:
        md.append(f"Break-even: {json.dumps(res['break_even'])}")
    open(out, "w").write("\n".join(md) + "\n")
    json.dump(res, open(out.rsplit(".", 1)[0] + ".json", "w"), indent=1, default=str)
    print(f"wrote {out}")


def built_gpuh(rs, units, nodes, vis, sealed):
    """the measured GPU-h of the data the rows rs were built from. That is every node on a row's path
    (prefixes that are calib or val units or sealed endpoints included) and the root of each of their parents, each
    once.
    - A visible node or a root: wm.cost.node_gpu_seconds on its own files (training or compression plus labels; it
      reads gpu_seconds only).
    - A sealed node: the record of wm.cost --sealed-record (sealed: {"parent/node": seconds}, from its node.json). Its
      own files are never opened (twenty-third pass). A sealed node missing from the record stops the run."""
    path = {n: (u["parent"], u["path"][:i + 1]) for u in units for i, n in enumerate(u["path"])}
    todo = {(path[r["node"]][0], m) for r in rs for m in path[r["node"]][1]} | {(r["parent"], "root") for r in rs}
    tot = 0.0
    for p, n in sorted(todo):
        if n == "root" or vis.get(n):
            tot += node_gpu_seconds(os.path.join(nodes, p, n))
        elif f"{p}/{n}" in sealed:
            tot += sealed[f"{p}/{n}"]
        else:
            raise SystemExit(f"break-even: sealed node {p}/{n} is not in the sealed record (python -m wm.cost --sealed-record)")
    return tot / 3600


def selfcheck():
    """items 16, 1 and 19 on synthetic records: a default outside the scored units is the reference; a group with
    no default unit, or an unreadable one, is counted and has none; candidates in node order; every node on a row's
    path and each root costed once."""
    import tempfile
    q, a, h = ({"op": "quant", "method": m, "bits": 4} for m in ("gptq", "awq", "hqq"))
    rows = {"d": {"program": [q]}, "x": {"program": [a]}, "w": {"program": [h]}, "y": {"program": [a]}, "z": {"program": [h]},
            "v": {"program": [a]}}
    units = {n: {"parent": p} for n, p in (("x", "P"), ("w", "P"), ("z", "Q"), ("y", "Q"), ("v", "R"))}
    dflt = default_units([{"parent": "P", "unit": "d", "program": [q]}, {"parent": "S", "unit": "e", "program": [q]}])
    G, left = groups(units, rows, dflt, lambda n: True)
    assert G == {("P", "4 bit"): (["w", "x"], "d"), ("Q", "4 bit"): (["y", "z"], None)}, G  # R: one unit, no group
    assert left == {"default not registered on the parent": 1}, left
    assert groups(units, rows, dflt, lambda n: False)[1] == {"default not registered on the parent": 1, "default label not readable": 1}
    cl = {"p1": "b", "p2": "a", "p3": "b"}
    assert cluster_mean_ci({"p1": 1.0, "p2": 2.0, "p3": 4.0}, cl, 200) == cluster_mean_ci({"p3": 4.0, "p2": 2.0, "p1": 1.0}, cl, 200)
    with tempfile.TemporaryDirectory() as t:
        us = [{"parent": "P", "path": ["n1", "n2"], "unit": "n2"}, {"parent": "P", "path": ["n1", "n3"], "unit": "n3"}]
        for n, g in (("root", 1), ("n1", 10), ("n2", 100), ("n3", 1000)):
            os.makedirs(os.path.join(t, "P", n))
            json.dump({"gpu_seconds": {"nll_heldout_c4": g * 3600}}, open(os.path.join(t, "P", n, "labels.json"), "w"))
        vis = {"n1": True, "n2": True, "n3": True}
        assert built_gpuh([{"node": "n2", "parent": "P"}, {"node": "n3", "parent": "P"}], us, t, vis, {}) == 1111  # n1 once
        assert built_gpuh([{"node": "n2", "parent": "P"}], us, t, vis, {}) == 111  # n2's prefix n1 (e.g. a calib unit) included
        # a sealed prefix comes from the record; its labels.json is never opened
        os.chmod(os.path.join(t, "P", "n1", "labels.json"), 0)
        assert built_gpuh([{"node": "n2", "parent": "P"}], us, t, {"n2": True}, {"P/n1": 7 * 3600}) == 108
        try:
            built_gpuh([{"node": "n2", "parent": "P"}], us, t, {"n2": True}, {})
            raise AssertionError("a sealed node outside the record must stop the run")
        except SystemExit:
            pass
    # ties at the lowest mu are a random pick (mean over the tied), in the pick and in the budget orders
    mu = {"a": 0.1, "b": 0.1, "c": 0.5}.get
    assert tied_mean(["a", "b", "c"], mu, {"a": 1.0, "b": 3.0, "c": 9.0}.get) == 2.0
    od = tie_orders(["a", "b", "c"], mu, random.Random(0))
    assert sorted(map(tuple, od)) == [("a", "b", "c"), ("b", "a", "c")], od
    assert tie_orders(["c", "a"], mu, random.Random(0)) == [["a", "c"]]  # no tie: one order
    big = tie_orders([f"n{i}" for i in range(8)], lambda n: 0.0, random.Random(0))  # 8! > 200 orders: 200 drawn
    assert len(big) == 200 and all(sorted(o) == sorted(big[0]) for o in big)
    print("decision self-check passed")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] in ("--registry", "--selfcheck"):
        sys.exit(print(json.dumps(registry_table(), indent=1)) if a[0] == "--registry" else selfcheck())
    kw = {}
    for flag, key, f in (("--tabular", "tabular", str), ("--baselines", "baselines", lambda s: s.split(",")),
                         ("--train-gpuh", "train_gpuh", float), ("--infer-gpuh-per-unit", "infer", float),
                         ("--sealed-gpu-seconds", "sealed_gpus", str)):
        if flag in a:
            kw[key] = f(a[a.index(flag) + 1])
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    assert STAGE1, "set LLMWM_STAGE1 (1 or dry) as for wm.stage1"
    main(*pos[:3], **kw)
