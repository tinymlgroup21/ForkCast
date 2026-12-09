"""Composition: scores by program length, the additive reference, interactions and order. Secondary and descriptive,
no claim, the Holm families unchanged; light: reads the row file, the per-unit
predictions and the replicates' labels.

  LLMWM_NODES=nodes_v3 python -m wm.composition dev ROWS.jsonl results/composition_v3.md               # + .json
  LLMWM_NODES=nodes_v3 python -m wm.composition small ROWS.jsonl OUTDIR results/composition_small_v3.md  # item 6
  python -m wm.composition --selftest

C4 effect d of visible units. Every score is computed per parent, averaged over the parents of a fold, then over the
folds of a split; 95% CI from 1,000 resamples of clusters (runs; lineages on family;), a drawn cluster bringing
its parents in every fold. An action is measured alone on a parent when the node of that one-action program is visible
and labelled (a single-action unit, or the first step of another program).
  1. by length    units, parents, Kendall tau and effect MAE within programs of 1 / 2 / 3 / 4 actions (headline method,
                  headline baseline, lookup, the replicate ceiling of the same units); regret on the compression-target
                  groups (they mix lengths) and the share of groups whose best program has 1 / 2 / 3 / 4 actions
  2. additive     A = the sum of d over the program's actions measured alone on its parent, I = d - A; per program kind
                  (operation types in order) n, mean and spread of I, the share with |I| > 2 sigma sqrt(k + 1) (k + 1
                  labels), sigma the replicate SD of one label on the split: SD of d - d(replicate) over the split's
                  replicated units (data-free paths, which have no copy, left out) / sqrt 2
  3. A scored     A as a predictor on the multi-action units where it exists (tau, effect MAE, regret, top-1), every model
                  on the same units and its paired difference to A; with and without a training action; the strategy
                  of section 7 (measure the single actions of a target group, pick by A) in GPU-h (wm.decision.cost)
  4. interaction  I_m = mu_m(program) - the sum of mu_m over its single actions, all score units of the same fold, scored
                  against I: MAE, tau, sign agreement where |I| is above the threshold of item 2; the zero predictor
                  (additivity) and the replicate ceiling on the same units, the paired MAE difference model - zero
  5. order        pairs of units on one parent with the same actions in another order: O = d(pruning earlier) - d(other
                  order) (equal prune positions: by program text, listed), threshold 2 sigma sqrt 2; per model O_m, MAE
                  and sign agreement above it, the zero predictor (order-blind) and the ceiling; no better / worse below
                  6 clusters
The replicate ceiling uses the replicate's d as the prediction. A reads labels of the scored parent: a reference outside the claim rule.
"""
import itertools
import json
import math
import os
import statistics as st
import sys
from collections import Counter, defaultdict

import numpy as np

from .metrics import DEV_V3, MIN_CLUSTERS, comp_target, dev_split, per_parent

REPO = "."
T = "heldout_c4"
KEYS = ("kendall_tau", "effect_mae", "regret", "top1")
ACT = lambda a: json.dumps(a, sort_keys=True)
KIND = lambda prog: " > ".join(a["op"] for a in prog)
TRAIN = lambda prog: any(a["op"] == "train" for a in prog)
PRUNE_AT = lambda prog: next((i for i, a in enumerate(prog) if a["op"] == "prune"), len(prog))


def entry(folds, cl, boot=1000, seed=0):
    """Mean over folds of the mean over a fold's parents of each per-parent score, with a 95% CI from `boot` resamples of the clusters (cl: parent -> cluster),
    each drawn cluster bringing all its parents in every fold; the resamples are shared by every call.
    (twenty-third pass): every score has the parents and clusters it rests on (`<score>_parents`, `<score>_clusters`;
    "parents" / "clusters" count those with any score), and each resample computes the fold means again from its
    drawn parents, then their mean over the folds that keep a parent."""
    cs = sorted({cl[p] for f in folds for p in f})
    if not cs:
        return {"parents": 0, "clusters": 0}
    ix = {c: i for i, c in enumerate(cs)}
    W = np.random.default_rng(seed).multinomial(len(cs), [1 / len(cs)] * len(cs), size=boot) if boot else None
    out = {"parents": len({p for f in folds for p in f}), "clusters": len(cs)}
    for k in sorted({k for f in folds for s in f.values() for k in s}):
        xs, cs_, ps = [], [], set()
        for f in folds:
            v = [(p, s[k]) for p, s in sorted(f.items(), key=lambda t: str(t[0])) if k in s and s[k] == s[k]]
            if v:
                xs.append(np.array([y for _, y in v]))
                cs_.append(np.array([ix[cl[p]] for p, _ in v]))
                ps.update(p for p, _ in v)
        if not xs:
            continue
        out[k] = float(np.mean([x.mean() for x in xs]))
        out[k + "_parents"], out[k + "_clusters"] = len(ps), len({cl[p] for p in ps})
        if W is not None:
            num = np.stack([W[:, c] @ x for x, c in zip(xs, cs_)], 1)  # draws x folds
            den = np.stack([W[:, c].sum(1) for c in cs_], 1)
            fm = np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0)
            n = (den > 0).sum(1)
            m = np.sort(fm.sum(1)[n > 0] / n[n > 0])
            out[k + "_ci"] = [float(m[int(0.025 * (len(m) - 1))]), float(m[int(0.975 * (len(m) - 1))])]
    return out


def pp(rs, keys=KEYS):
    """{parent: scores} of wm.metrics.per_parent, these keys only."""
    return {p: {k: s[k] for k in keys if k in s} for p, s in per_parent(rs).items()}


def rec(r, mu, **kw):
    return {"node": r["node"], "parent": r["parent"], "mu": mu, "d": r["y"], "target": comp_target(r["program"]), **kw}


def singles(r, single):
    """The nodes of a row's actions measured alone on its parent (None where one is not)."""
    return [single.get((r["parent"], ACT(a))) for a in r["program"]]


def additive(R, single):
    """{node: A} for the multi-action rows whose every action is measured alone (visible, labelled) on the parent."""
    out = {}
    for n, r in R.items():
        s = singles(r, single)
        if len(s) > 1 and all(x in R for x in s):
            out[n] = sum(R[x]["y"] for x in s)
    return out


def replicates(R):
    """{node: d of its replicate} for the visible nodes of R on the replicate parents (wm.noise: the copy <node>r, with
    calib2 and other training slots), and the data-free nodes among them: no copy, they repeat bit for bit and enter with
    their own d. Labels of R's nodes (visible rows) and of their copies only."""
    from .noise import labels, value
    from .sched import NODES, Plan, data_free, replicate_parents
    assert os.path.basename(NODES) == "nodes_v3", "set LLMWM_NODES=nodes_v3"
    plan = Plan()
    rp, rep, free, roots = replicate_parents(plan.parents), {}, set(), {}
    for n, r in sorted(R.items()):
        p = r["parent"]
        if p not in rp or not r["visible"]:
            continue
        if n + "r" in plan.nodes:
            root = roots[p] if p in roots else roots.setdefault(p, labels(os.path.join(NODES, p, "root")))
            b = value(labels(os.path.join(NODES, p, n + "r")), root, T, plan.parents[p])
            if b is not None:
                rep[n] = b
        elif all(map(data_free, r["program"])):
            rep[n] = r["y"]
            free.add(n)
    return rep, free


def sigma(nodes, R, rep, free):
    """(replicate SD of one label, pairs): SD of d - d(replicate) over these nodes' copies / sqrt 2 (data-free left out)."""
    x = [R[n]["y"] - rep[n] for n in sorted(nodes) if n in rep and n not in free]
    return (st.stdev(x) / math.sqrt(2) if len(x) > 1 else None), len(x), (st.median(map(abs, x)) if x else None)


def pairs(R, units):
    """Item 5: pairs of units (visible, labelled) on one parent with the same actions in another order, the order with
    pruning earlier first; (a, b, same prune position)."""
    by = defaultdict(list)
    for n in sorted(units):
        if n in R and len(R[n]["program"]) > 1:
            by[(R[n]["parent"], tuple(sorted(map(ACT, R[n]["program"]))))].append(n)
    out = []
    for g in by.values():
        for a, b in itertools.combinations(g, 2):
            a, b = sorted((a, b), key=lambda n: (PRUNE_AT(R[n]["program"]), json.dumps(R[n]["program"], sort_keys=True)))
            out.append((a, b, PRUNE_AT(R[a]["program"]) == PRUNE_AT(R[b]["program"])))
    return out


def spread(v, thr):
    """n, mean, SD, p10 / median / p90 of v ([(value, threshold)]) and the share with |value| above its threshold."""
    x = sorted(y for y, _ in v)
    q = lambda f: x[int(f * (len(x) - 1))]
    out = {"n": len(x), "mean": st.mean(x), "sd": st.stdev(x) if len(x) > 1 else None, "p10": q(0.1), "median": st.median(x), "p90": q(0.9)}
    if thr:
        out["above"] = sum(abs(y) > t for y, t in v)
        out["share_above"] = out["above"] / len(v)
    return out


def interactions(nodes, R, A, sig):
    """Item 2 on these units: per program kind (and all) the spread of I = d - A, the share with |I| > 2 sigma sqrt(k + 1)."""
    by = defaultdict(list)
    for n in sorted(nodes):
        if n in A:
            k = len(R[n]["program"])
            by[KIND(R[n]["program"])].append((R[n]["y"] - A[n], 2 * sig * math.sqrt(k + 1) if sig else None))
    by["all"] = [x for v in by.values() for x in v]
    return {k: spread(v, sig) for k, v in sorted(by.items()) if v}


def order_measured(prs, R, sig):
    """Item 5, measured: per kind of pair (and all) the spread of O and the share with |O| > 2 sigma sqrt 2."""
    by = defaultdict(list)
    for a, b, same in prs:
        k = f"{KIND(R[a]['program'])} vs {KIND(R[b]['program'])}" + (" (same prune position)" if same else "")
        by[k].append((R[a]["y"] - R[b]["y"], 2 * sig * math.sqrt(2) if sig else None))
    by["all"] = [x for v in by.values() for x in v]
    return {k: spread(v, sig) for k, v in sorted(by.items()) if v}


def sign_pp(rs):
    """Per parent: the share of records above their threshold (|d| > thr) whose mu has the sign of d."""
    by = defaultdict(list)
    for r in rs:
        if r["thr"] is not None and abs(r["d"]) > r["thr"]:
            by[r["parent"]].append(r["mu"] != 0 and (r["mu"] > 0) == (r["d"] > 0))
    return {p: sum(v) / len(v) for p, v in by.items()}


def skill(folds, cl, boot):
    """Items 4 and 5: per fold records (mu = predicted I or O, d = measured, thr): MAE, tau and sign agreement above the
    threshold per parent; the zero predictor on the same records and the paired MAE difference model - zero."""
    F, Z, D = [], [], []
    for rs in folds:
        a, z = pp(rs, ("effect_mae", "kendall_tau")), pp([{**r, "mu": 0.0} for r in rs], ("effect_mae",))
        for p, s in sign_pp(rs).items():
            a[p]["sign"] = s
        F.append(a)
        Z.append(z)
        D.append({p: {"effect_mae": a[p]["effect_mae"] - z[p]["effect_mae"]} for p in a})
    above = sum(r["thr"] is not None and abs(r["d"]) > r["thr"] for rs in folds for r in rs)
    return {**entry(F, cl, boot), "units": len({r["node"] for rs in folds for r in rs}), "above": above,
            "zero": entry(Z, cl, boot), "minus_zero": entry(D, cl, boot)}


def analyse(split, names, cl, sig, single, R, boot=1000, cost=None, top=3):
    """Items 1 and 3 to 5 on one split: split = [(score rows {node: row}, {model: {node: mu}})] per fold, the models
    "A" and "ceiling" included; names: the models to score, the first `top` (headline method, headline baseline,
    lookup, ...) by length."""
    U = lambda rows, keep: sorted(n for n, r in rows.items() if keep(r))
    out = {"units": len({n for rows, *_ in split for n in rows}), "top": names[:top], "by_length": {}, "sum": {}, "interaction": {}, "order": {}}
    for L in (1, 2, 3, 4, "all"):  # item 1
        for m in names[:top] + ["ceiling"]:
            fs = [[rec(rows[n], P[m][n]) for n in U(rows, lambda r: L == "all" or len(r["program"]) == L) if n in P.get(m, {})] for rows, P, *_ in split]
            out["by_length"][f"{L}/{m}"] = {**entry([pp(f) for f in fs], cl, boot), "units": len({r["node"] for f in fs for r in f})}
    c = Counter()
    for rows, *_ in split:
        g = defaultdict(list)
        for n, r in sorted(rows.items()):
            g[(r["parent"], comp_target(r["program"]))].append(r)
        c.update(len(min(rs, key=lambda r: r["y"])["program"]) for rs in g.values() if len(rs) >= 2)
    out["best_length"] = {"groups": sum(c.values()), **{str(k): c[k] / max(1, sum(c.values())) for k in (1, 2, 3, 4)}}
    for sub, keep in (("all", lambda p: True), ("training", TRAIN), ("compression only", lambda p: not TRAIN(p))):  # item 3
        for m in ["A"] + names + ["ceiling"]:
            F, FA, D, n_ = [], [], [], set()
            for rows, P, *_ in split:
                us = [n for n in U(rows, lambda r: len(r["program"]) > 1 and keep(r["program"])) if n in P["A"] and n in P.get(m, {})]
                a, b = pp([rec(rows[n], P[m][n]) for n in us]), pp([rec(rows[n], P["A"][n]) for n in us])
                F.append(a)
                FA.append(b)
                D.append({p: {k: a[p][k] - b[p][k] for k in a[p] if k in b[p]} for p in a})
                n_.update(us)
            out["sum"][f"{sub}/{m}"] = {**entry(F, cl, boot), "units": len(n_), "A": entry(FA, cl, boot), "minus_A": entry(D, cl, boot)}
    for m in names + ["ceiling"]:  # item 4
        fs = []
        for item in split:
            fs.append([])
            for rows, P in (item[2] if len(item) > 2 else [item[:2]]):  # a pooled split (programs) by its folds
                for n in U(rows, lambda r: len(r["program"]) > 1):
                    s = singles(rows[n], single)
                    if all(x in rows for x in s) and all(x in P.get(m, {}) for x in [n] + s):
                        k = len(s)
                        fs[-1].append({"node": n, "parent": rows[n]["parent"], "mu": P[m][n] - sum(P[m][x] for x in s),
                                       "d": rows[n]["y"] - sum(rows[x]["y"] for x in s), "thr": 2 * sig * math.sqrt(k + 1) if sig else None})
        out["interaction"][m] = skill(fs, cl, boot)
    prs = [(rows, a, b) for rows, *_ in split for a, b, _ in pairs(rows, rows)]
    for m in names + ["ceiling"]:  # item 5
        fs = [[{"node": a, "parent": rows[a]["parent"], "mu": P[m][a] - P[m][b], "d": rows[a]["y"] - rows[b]["y"],
                "thr": 2 * sig * math.sqrt(2) if sig else None} for a, b, _ in pairs(rows, rows) if a in P.get(m, {}) and b in P.get(m, {})]
              for rows, P, *_ in split]
        out["order"][m] = skill(fs, cl, boot)
    out["order_pairs"] = {"pairs": len({(a, b) for _, a, b in prs}), "parents": len({rows[a]["parent"] for rows, a, _ in prs}),
                          "clusters": len({cl[rows[a]["parent"]] for rows, a, _ in prs})}
    if cost:
        out["strategy"] = strategy(split, names[0], cl, boot, cost)
    return out


def strategy(split, m, cl, boot, cost):
    """Item 3 in section 7 terms: per target group of a fold (>= 2 programs) whose every program has A (a one-action
    program: its own d, measured by the strategy): the regret of picking by A and of picking by model m, and the GPU-h
    (cost(program, parent) of wm.decision: the program's steps and one evaluation) of measuring the group's distinct single
    actions then running the pick (none if it is a single action), of running m's pick, of running every program.
    Programs tied at the lowest score are a random pick among them: their mean regret and GPU-h."""
    F, n_ = [], 0
    for rows, P, *_ in split:
        g = defaultdict(list)
        for n, r in sorted(rows.items()):
            if (len(r["program"]) == 1 or n in P["A"]) and n in P.get(m, {}):
                g[(r["parent"], comp_target(r["program"]))].append(r)
        per = defaultdict(list)
        for (p, _), rs in g.items():
            if len(rs) < 2:
                continue
            a = lambda r: r["y"] if len(r["program"]) == 1 else P["A"][r["node"]]
            tied = lambda f: [r for r in rs if f(r) == min(map(f, rs))]
            best, pa, pm = min(r["y"] for r in rs), tied(a), tied(lambda r: P[m][r["node"]])
            acts = {ACT(x): x for r in rs for x in r["program"]}
            per[p].append({"regret_A": st.mean(r["y"] - best for r in pa), "regret_m": st.mean(r["y"] - best for r in pm),
                           "gpuh_A": sum(cost([x], p) for x in acts.values()) + st.mean(cost(r["program"], p) if len(r["program"]) > 1 else 0.0 for r in pa),
                           "gpuh_m": st.mean(cost(r["program"], p) for r in pm), "gpuh_all": sum(cost(r["program"], p) for r in rs)})
        F.append({p: {k: st.mean(x[k] for x in v) for k in v[0]} for p, v in per.items()})
        n_ += sum(map(len, per.values()))
    return {**entry(F, cl, boot), "groups": n_, "model": m}


# ----------------------------------------------------------------------------------------------------------- reports
f3 = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"
s3 = lambda x: "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:+.3f}"


def ci(e, k, sign=False):
    """A score with its CI and (twenty-third pass) the parents / clusters it rests on."""
    f = s3 if sign else f3
    return "-" if k not in e else f(e[k]) + (f" [{f(e[k + '_ci'][0])}, {f(e[k + '_ci'][1])}]" if e.get(k + "_ci") else "") + (
        f" ({e[k + '_parents']} / {e[k + '_clusters']})" if k + "_parents" in e else "")


def md_split(name, x, names, sig, n_sig):
    """The markdown of one split (items 1, 3, 4, 5)."""
    top = x["top"] + ["ceiling"]
    md = [f"### {name} ({x['units']} units; sigma {f3(sig)} from {n_sig} replicated units)\n",
          "Item 1, by length (95% CI over clusters):\n",
          "| actions | model | units | Kendall tau (parents / clusters) | effect MAE (parents / clusters) |", "|---|---|---|---|---|"]
    for L in (1, 2, 3, 4, "all"):
        md += [f"| {L} | {m} | {e['units']} | {ci(e, 'kendall_tau')} | {ci(e, 'effect_mae')} |"
               for m in top if (e := x["by_length"][f"{L}/{m}"])["units"]]
    bl = x["best_length"]
    md += ["", "Regret (top-1) on the compression-target groups, all lengths: " + "; ".join(
        f"{m} {ci(x['by_length'][f'all/{m}'], 'regret')} ({f3(x['by_length'][f'all/{m}'].get('top1'))})" for m in top)
        + f". The best program of a group ({bl['groups']} groups) has 1 / 2 / 3 / 4 actions in a share of "
        + " / ".join(f3(bl[str(k)]) for k in (1, 2, 3, 4)) + ".", ""]
    md += ["Item 3, A (sum of the single actions) as a predictor on the multi-action units where it exists; every model on the "
           "same units; minus A = model - A per parent (CI over clusters; parents / clusters per score):\n",
           "| subset | model | units | tau | effect MAE | regret | top-1 | tau minus A | effect MAE minus A | regret minus A |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for sub in ("all", "training", "compression only"):
        for m in ["A"] + (names if sub == "all" else names[:2]) + ["ceiling"]:
            e = x["sum"][f"{sub}/{m}"]
            if not e["units"]:
                continue
            md.append(f"| {sub} | {m} | {e['units']} | {ci(e, 'kendall_tau')} | {ci(e, 'effect_mae')} | {ci(e, 'regret')} | "
                      f"{f3(e.get('top1'))} | " + (" | ".join(ci(e["minus_A"], k, True) for k in ("kendall_tau", "effect_mae", "regret"))
                                                    if m != "A" else "- | - | -") + " |")
    if "strategy" in x and x["strategy"].get("groups"):
        s = x["strategy"]
        md += ["", f"Section 7 strategy on {s['groups']} target groups whose programs all have A (one-action programs at their "
               f"measured d): regret picking by A {ci(s, 'regret_A')}, by {s['model']} {ci(s, 'regret_m')}; GPU-h per group: "
               f"measure the single actions and run the pick {ci(s, 'gpuh_A')}, run {s['model']}'s pick {ci(s, 'gpuh_m')}, "
               f"run every program {ci(s, 'gpuh_all')}.", ""]
    op = x["order_pairs"]
    ni = max((x["interaction"][m]["units"] for m in names), default=0)
    for item, title in (("interaction", "Item 4, interaction skill: I_m against I = d - A on the multi-action units whose single "
                         "actions are score units of the same fold, every prediction from that fold's model (threshold 2 sigma "
                         f"sqrt(k + 1)); {ni} units remain" + (": too few for an interaction skill on this split, the other splits carry it"
                                                              if ni < 50 else "")),  # ponytail: 50 units, a fixed line
                        ("order", f"Item 5, order: O_m against O = d(pruning earlier) - d(other order) (threshold 2 sigma sqrt 2); "
                         f"{op['pairs']} pairs on {op['parents']} parents / {op['clusters']} clusters"
                         + (": fewer than 6 clusters, no better / worse" if op["clusters"] < MIN_CLUSTERS else ""))):
        if not any(x[item][m]["units"] for m in names):
            md += ["", f"{title}: no unit in this split.", ""]
            continue
        tau = item == "interaction"  # one or two pairs per parent: no tau for order
        md += ["", f"{title}:\n", f"| model | {'units' if tau else 'pairs'} | above threshold | MAE | zero predictor MAE | "
               "MAE minus zero | " + ("tau | " if tau else "") + "sign agreement above threshold |", "|---|---|---|---|---|---|---|" + ("---|" if tau else "")]
        for m in names + ["ceiling"]:
            e = x[item][m]
            if e["units"]:
                md.append(f"| {m} | {e['units']} | {e['above']} | {ci(e, 'effect_mae')} | {ci(e['zero'], 'effect_mae')} | "
                          f"{ci(e['minus_zero'], 'effect_mae', True)} | " + (f"{ci(e, 'kendall_tau')} | " if tau else "") + f"{ci(e, 'sign')} |")
    return md + [""]


def md_summary(res, names):
    """One line per split: the numbers the items' sentences rest on (point estimates; CIs in the sections below)."""
    h, b = names[0], names[1]
    md = ["## Summary (point estimates; CIs below)\n",
          f"| split | tau by length 1 / 2 / 3 / 4: {h} | {b} | lookup | A units: tau A / {h} | effect MAE A / {h} | compression only: "
          f"effect MAE A / {h} | I: units, MAE {h} / zero, sign agreement | order: pairs (clusters), MAE {h} / zero, sign agreement |",
          "|---|---|---|---|---|---|---|---|---|"]
    for g, x in res["splits"].items():
        bl = lambda m: " / ".join(f3(x["by_length"][f"{L}/{m}"].get("kendall_tau")) for L in (1, 2, 3, 4))
        sa, sh = x["sum"]["all/A"], x["sum"][f"all/{h}"]
        ca, chh, i, o = x["sum"]["compression only/A"], x["sum"][f"compression only/{h}"], x["interaction"][h], x["order"][h]
        md.append(f"| {g} | {bl(h)} | {bl(b)} | {bl('lookup')} | {sa['units']}: {f3(sa.get('kendall_tau'))} / {f3(sh.get('kendall_tau'))} | "
                  f"{f3(sa.get('effect_mae'))} / {f3(sh.get('effect_mae'))} | {ca['units']}: {f3(ca.get('effect_mae'))} / {f3(chh.get('effect_mae'))} | "
                  f"{i['units']}, {f3(i.get('effect_mae'))} / {f3(i['zero'].get('effect_mae'))}, {f3(i.get('sign'))} | "
                  f"{o['units']} ({o.get('clusters', 0)}), {f3(o.get('effect_mae'))} / {f3(o['zero'].get('effect_mae'))}, {f3(o.get('sign'))} |")
    return md + [""]


def md_measured(title, d):
    md = [title, "| kind | n | mean | SD | p10 | median | p90 | above threshold (share) |", "|---|---|---|---|---|---|---|---|"]
    return md + [f"| {k} | {v['n']} | {s3(v['mean'])} | {f3(v['sd'])} | {s3(v['p10'])} | {s3(v['median'])} | {s3(v['p90'])} | "
                 f"{v.get('above', '-')} ({f3(v.get('share_above'))}) |" for k, v in d.items()] + [""]


def run(splits, names, cl, R, single, A, rep, free, units, boot, cost=None, top=3):
    """Every item on every split (splits: {name: [(score rows, {model: {node: mu}})]}); items 2 and 5 measured on the
    visible units `units` too."""
    sig_all, n_all, mad_all = sigma(units, R, rep, free)
    res = {"splits": {}, "visible": {"units": len(units), "sigma": sig_all, "replicated_units": n_all, "median_abs_replicate_diff": mad_all,
                                     "interaction": interactions(units, R, A, sig_all), "order": order_measured(pairs(R, units), R, sig_all)}}
    for g, split in splits.items():
        for rows, P, *sub in split:
            for rows_, P_ in [(rows, P)] + (sub[0] if sub else []):
                P_["A"] = {n: A[n] for n in rows_ if n in A}
                P_["ceiling"] = {n: rep[n] for n in rows_ if n in rep}
        sun = {n for rows, *_ in split for n in rows}
        sig, n_sig, mad = sigma(sun, R, rep, free)
        x = analyse(split, names, cl[g], sig, single, R, boot, cost, top)
        x.update({"sigma": sig, "replicated_units": n_sig, "median_abs_replicate_diff": mad, "measured_interaction": interactions(sun, R, A, sig),
                  "measured_order": order_measured([p for rows, *_ in split for p in pairs(rows, rows)], R, sig)})
        res["splits"][g] = x
        print(g, x["units"], f3(sig), flush=True)
    return res


def write(res, names, out, head, scope):
    v = res["visible"]
    md = head + md_summary(res, names) + [
        f"## Item 2: the additive reference on {scope} ({v['units']} units; measured, no model)\n",
        f"Replicate SD of one label (sigma) on these units: {f3(v['sigma'])} ({v['replicated_units']} replicated units; the median "
        f"|d - d(replicate)| is {f3(v['median_abs_replicate_diff'])}, the SD comes from a heavy tail); the threshold of a program of "
        "k actions is 2 sigma sqrt(k + 1), of an order pair 2 sigma sqrt 2.\n"]
    md += md_measured("I = d - A per program kind (operation types in order); A = the sum of the actions measured alone on the parent:\n",
                      v["interaction"])
    md += md_measured("Item 5, measured: O = d(pruning earlier) - d(other order) per kind of pair:\n", v["order"])
    md += ["## Item 2 per split: I on the split's units\n", "| split | sigma (replicated units) | units with A | mean I | share above 2 sigma sqrt(k + 1) | "
           "order pairs | mean O | share above 2 sigma sqrt 2 |", "|---|---|---|---|---|---|---|---|"]
    for g, x in res["splits"].items():
        i, o = x["measured_interaction"].get("all", {}), x["measured_order"].get("all", {})
        md.append(f"| {g} | {f3(x['sigma'])} ({x['replicated_units']}) | {i.get('n', 0)} | {s3(i.get('mean'))} | {f3(i.get('share_above'))} | "
                  f"{o.get('n', 0)} | {s3(o.get('mean'))} | {f3(o.get('share_above'))} |")
    md += ["", "## Items 1, 3, 4, 5 per split\n"]
    for g, x in res["splits"].items():
        md += md_split(g, x, names, x["sigma"], x["replicated_units"])
    open(out, "w").write("\n".join(md) + "\n")
    json.dump(res, open(out.rsplit(".", 1)[0] + ".json", "w"), indent=1, default=float)
    print("wrote", out)


def load(rows_path, version):
    """Visible rows with a C4 label (r["y"] = d), their views, the one-action node per (parent, action), the units."""
    from .dataset import usable, views
    rows = [json.loads(l) for l in open(rows_path)]
    rows = [r for r in rows if usable(r) and r["visible"] and (r["d_root"].get(T) or {}).get("d") is not None]
    for r in rows:
        r["y"] = r["d_root"][T]["d"]
    R = {r["node"]: r for r in rows}
    single = {(r["parent"], ACT(r["program"][0])): n for n, r in R.items() if len(r["program"]) == 1}
    units = {u["unit"] for u in map(json.loads, open(os.path.join(REPO, "splits", "units.jsonl")))} & set(R)
    return R, single, units, views(rows, version)


def dev(rows_path, out, boot=1000):
    """Items 1 to 5 on the v3 dev splits (models: the 9b candidates of results/report_v3_dev.json, else the interim)."""
    from . import report_v3 as rv
    from .clusters import load as clusters
    from .decision import cost as gpuh
    rf = next(f for f in (os.path.join(REPO, "results", f"report_v3_{k}.json") for k in ("dev", "interim")) if os.path.exists(f))
    nb = json.load(open(rf))["9b"]
    rv.MASKED = nb["arm_of"]["masked"]
    arm = lambda a: (lambda v: rv.pred(v, nb["arm_of"].get(a, a)))
    get = {"ensemble": lambda v: rv.mix(v, nb["strongest_tabular_model"]), **{a: arm(a) for a in ("masked", "resid", "lawprompt", "stack", "resid-tab", "head", "head-resid-tab", "icl")},
           **{b: (lambda b: lambda v: rv.baseline(v, b))(b) for b in ("tabpfn35", "gbdt-quantile", "tuned:gbdt-tuned", "catboost", "lookup",
                                                                     "nearest", "nearest-median32", "program-mean", "program-median")}}
    if nb.get("best_tabular_only"):
        tab = nb["best_tabular_only"].split(": ", 1)[1].split(" + ")
        get[nb["best_tabular_only"]] = lambda v: rv.tab_mix(v, tab)
    hm = nb["best_method"] if nb["best_method"] in get else "ensemble"
    names = [hm, nb["headline_baseline"], "lookup"] + [m for m in get if m not in (hm, nb["headline_baseline"], "lookup")]
    R, single, units, V = load(rows_path, "v3")
    rep, free = replicates(R)
    splits, bad = defaultdict(list), Counter()
    for v in sorted(V):
        g = dev_split(v, "v3")
        if g is None:
            continue
        rows = {r["node"]: r for r in V[v][1]}
        P = {}
        for m, f in get.items():
            x = f(v)
            P[m] = {n: x[n]["mu"] for n in rows if n in x}
            bad[m] += sum(abs(x[n]["d"] - rows[n]["y"]) > 1e-5 for n in P[m] if "d" in x[n])  # the files' labels against the rows'
        if g == "programs":  # the five programs folds pooled (wm.metrics.dev_entries); item 4 by fold (twenty-third pass)
            if not splits[g]:
                splits[g].append(({}, {}, []))
            splits[g][0][0].update(rows)
            for m in P:
                splits[g][0][1].setdefault(m, {}).update(P[m])
            splits[g][0][2].append((rows, {m: dict(x) for m, x in P.items()}))
        else:
            splits[g].append((rows, P))
    print("prediction records whose label differs from the row's (the row's is used):", dict(bad), flush=True)
    names = [m for m in names if any(P.get(m) for s in splits.values() for _, P, *_ in s)]
    run_, lin = clusters("run"), clusters("lineage")
    cl = {g: lin if g == "family" else run_ for g in DEV_V3}
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    res = run({g: splits[g] for g in DEV_V3 if g in splits}, names, cl, R, single, additive(R, single), rep, free, units, boot,
              cost=lambda prog, p: gpuh(prog, reg[p]["params"]))
    res.update({"report": os.path.basename(rf), "9b": nb, "models": names, "rows": rows_path, "data_free_in_ceiling": len(free),
                "label_mismatches": dict(bad)})
    head = ["# #51 Composition on the v3 dev splits (C4 effect, nats; secondary and descriptive, no claim)\n",
            f"Models: headline method `{hm}` (`{rv.MASKED}` with the median of `{nb['strongest_tabular_model']}`), headline baseline "
            f"`{nb['headline_baseline']}`, lookup, then every other model (section 9b candidates of `results/{os.path.basename(rf)}`; the "
            "predictor arms at the selected setting, 3 seeds merged where run). Splits as in eval_plan.md section 2: family the mean over its "
            "lineage folds (CIs over lineages), method over its five folds, the programs folds pooled; CIs over runs elsewhere, 1,000 "
            "resamples. Ceiling: the replicate's d as the prediction, on the units with a replicate (data-free paths with their own d). "
            "A (the sum of the program's actions measured alone on the parent) reads labels of the scored parent: a reference outside "
            "the claim rule. Item 4 takes a unit only where its program and all its single actions are score units of one fold, "
            "every prediction from that fold's model (the pooled programs split by its five folds); item 5 in the pooled programs "
            "split can pair two folds' models (scored together, as the split is). Method and settings-interp hold out one method "
            "or setting, so a program's other actions alone are training rows and item 4 has no unit there. Every score carries "
            "the parents / clusters it rests on. Fewer than 6 clusters: numbers only. `wm/composition.py`.", ""]
    write(res, names, out, head, "all visible units (train and val)")


def small(rows_path, out_dir, out, boot=1000):
    """Item 6: items 1 to 5 on the five small-model views at every length, one view one split (CIs over runs)."""
    from . import small_v3 as sv
    from .clusters import load as clusters
    R, single, units, V = load(rows_path, "small")
    rep, free = replicates(R)
    one, step = "one-shot (masked, lr 5e-6, 5 ep)", "stepwise (LoRA 16, lr 2e-4, epoch chosen on calib)"
    splits = {}
    for v in sorted(V):
        rows = {r["node"]: r for r in V[v][1]}
        M, *_ = sv.models(v, rows, out_dir)
        if one in M and "tabpfn35" in M:  # the ensemble as on the dev splits: the one-shot mean and TabPFN-3.5's median
            M["ensemble"] = {n: {"mu": (M[one][n]["mu"] + M["tabpfn35"][n]["mu"]) / 2} for n in M[one] if n in M["tabpfn35"]}
        splits[v] = [(rows, {m: {n: x["mu"] for n, x in M[m].items() if n in rows} for m in M})]
    names = ["ensemble", "tabpfn35", "lookup", one, step, "gbdt-quantile", "program-mean", "parent-copy"]
    names = [m for m in names if any(m in s[0][1] for s in splits.values())]
    sun = {n for s in splits.values() for n in s[0][0]}
    res = run(splits, names, {v: clusters("run") for v in splits}, R, single, additive(R, single), rep, free, sun, boot,
              top=5 if step in names else 4)
    res.update({"models": names, "rows": rows_path, "data_free_in_ceiling": len(free)})
    head = ["# #51 item 6: composition on the small-model views (#50; C4 effect, nats; descriptive, no claim)\n",
            "Each view is one split, CIs over runs (1,000 resamples). The one-shot arm and the baselines were evaluated on every "
            "score unit, so items 1 to 5 hold every length; the ensemble is the one-shot mean with TabPFN-3.5's median, as on the dev "
            "splits. The stepwise arm (#50) was evaluated on single-action units only, so it appears at length 1 and nowhere else. "
            "Its two columns on longer programs are not computed here: (a) the steps summed with the measured state before each step "
            "needs one GPU evaluation per view on every edge of the longer score units (the stepwise checkpoints were deleted after "
            "their single-action evaluation, so the chosen epoch is trained again first); (b) the rollout is item 7. The ceiling follows "
            "eval_plan.md section 5 (data-free paths with their own d), so at length 1 it can differ from the floor of "
            "`results/small_v3.md`, which keeps only the copies. `wm/composition.py`.", ""]
    write(res, names, out, head, "the score units of the five views")


def selftest():
    """Synthetic parents: d additive in single-action effects plus an interaction for prune > train and an order
    effect; a model that knows d exactly, a model that knows only the singles (additive), and the checks of each item."""
    import random
    rng = random.Random(0)
    P_, Q_, R1 = {"op": "prune", "method": "wanda", "sparsity": 0.5}, {"op": "quant", "method": "gptq", "bits": 4}, {"op": "train", "kind": "ft", "budget": 1}
    rows, cl = {}, {}
    for p in range(12):
        e = {ACT(P_): 1.0 + rng.random(), ACT(Q_): 0.1 * rng.random(), ACT(R1): -0.01 * rng.random()}
        progs = [[P_], [Q_], [R1], [P_, Q_], [P_, R1], [R1, P_], [P_, R1, Q_], [R1, P_, Q_]]
        for i, prog in enumerate(progs):
            inter = -0.5 if prog[:2] == [P_, R1] else 0.0
            rows[f"{p}-{i}"] = {"node": f"{p}-{i}", "parent": p, "program": prog, "visible": True,
                                "y": sum(e[ACT(a)] for a in prog) + inter}
        cl[p] = p % 6
    R = rows
    single = {(r["parent"], ACT(r["program"][0])): n for n, r in R.items() if len(r["program"]) == 1}
    A = additive(R, single)
    assert len(A) == 12 * 5 and abs(A["0-3"] - (R["0-0"]["y"] + R["0-1"]["y"])) < 1e-12
    rep = {n: r["y"] + (0.01 if int(n.split("-")[1]) % 2 else -0.01) for n, r in R.items() if r["parent"] < 6}
    sig, k, _ = sigma(R, R, rep, set())
    assert k == 48 and abs(sig - st.stdev([R[n]["y"] - rep[n] for n in sorted(rep)]) / math.sqrt(2)) < 1e-12
    it = interactions(set(R), R, A, 0.05)
    assert it["prune > train"]["n"] == 12 and abs(it["prune > train"]["mean"] + 0.5) < 1e-12 and it["prune > train"]["share_above"] == 1
    assert abs(it["prune > quant"]["mean"]) < 1e-12 and it["prune > quant"]["share_above"] == 0
    prs = pairs(R, set(R))
    assert len(prs) == 24 and all(R[a]["program"][0] == P_ for a, b, _ in prs)
    om = order_measured(prs, R, 0.05)
    assert abs(om["all"]["mean"] + 0.5) < 1e-12 and om["all"]["share_above"] == 1
    exact = {n: r["y"] for n, r in R.items()}
    addm = {n: (A[n] if n in A else r["y"]) for n, r in R.items()}
    split = [({n: r for n, r in R.items() if r["parent"] < 6}, {"exact": exact, "additive": addm, "A": A, "ceiling": rep}),
             ({n: r for n, r in R.items() if r["parent"] >= 6}, {"exact": exact, "additive": addm, "A": A, "ceiling": {}})]
    x = analyse(split, ["exact", "additive", "exact"], cl, 0.05, single, R, boot=200,
                cost=lambda prog, p: sum(100.0 if a["op"] == "train" else 1.0 for a in prog))
    e = x["interaction"]["exact"]
    assert e["effect_mae"] < 1e-12 and e["sign"] == 1 and e["minus_zero"]["effect_mae"] < 0 and e["above"] == 24, e
    a = x["interaction"]["additive"]
    assert abs(a["effect_mae"] - a["zero"]["effect_mae"]) < 1e-12 and abs(a["minus_zero"]["effect_mae"]) < 1e-12, a
    assert x["order"]["exact"]["sign"] == 1 and x["order"]["additive"].get("sign", 0) == 0, x["order"]["additive"]
    assert x["sum"]["all/A"]["effect_mae"] == x["sum"]["all/additive"]["effect_mae"] and x["sum"]["all/exact"]["effect_mae"] < 1e-12
    assert x["sum"]["all/exact"]["minus_A"]["effect_mae"] < 0 and x["by_length"]["2/exact"]["units"] == 12 * 3
    assert x["order_pairs"] == {"pairs": 24, "parents": 12, "clusters": 6}, x["order_pairs"]
    s = x["strategy"]
    assert s["regret_m"] == 0 and s["gpuh_all"] > s["gpuh_m"], s
    f1 = [{0: {"x": 1.0}, 1: {"x": 3.0}}, {2: {"x": 10.0}}]  # entry: the mean over folds of the fold means
    assert entry(f1, {0: "a", 1: "a", 2: "b"}, boot=0)["x"] == 6.0
    e2 = entry(f1, {0: "a", 1: "b", 2: "c"}, boot=500)
    assert e2["x_ci"][0] <= 6.0 <= e2["x_ci"][1] and e2["clusters"] == 3
    # parents and clusters per score; the fold means computed again in every resample
    f3_ = [{0: {"x": 1.0, "y": 2.0}, 1: {"x": 3.0}}, {2: {"x": 10.0}, 3: {"x": 4.0}}]
    c3 = {0: "a", 1: "b", 2: "c", 3: "c"}
    e3 = entry(f3_, c3, boot=300, seed=1)
    assert (e3["x_parents"], e3["x_clusters"], e3["y_parents"], e3["y_clusters"], e3["parents"]) == (4, 3, 1, 1, 4), e3
    W = np.random.default_rng(1).multinomial(3, [1 / 3] * 3, size=300)
    ref = []
    for w in W:  # by hand: each fold's weighted mean over its drawn parents, then the mean over the folds that keep one
        wa, wb, wc = w
        fm = [v for v in ((wa * 1.0 + wb * 3.0) / (wa + wb) if wa + wb else None, (wc * 10.0 + wc * 4.0) / (2 * wc) if wc else None) if v is not None]
        if fm:
            ref.append(sum(fm) / len(fm))
    ref = sorted(ref)
    assert abs(e3["x_ci"][0] - ref[int(0.025 * (len(ref) - 1))]) < 1e-12 and abs(e3["x_ci"][1] - ref[int(0.975 * (len(ref) - 1))]) < 1e-12, (e3, ref[:3])
    # item 4 within one fold: a pooled split whose second fold holds a unit's single actions gives that unit no record
    r1 = {n: r for n, r in R.items() if r["parent"] == 0}
    f_a = {n: r for n, r in r1.items() if len(r["program"]) > 1}
    f_b = {n: r for n, r in r1.items() if len(r["program"]) == 1}
    Pm = lambda: {"exact": exact, "A": A, "ceiling": {}}
    pooled = [(r1, Pm(), [(f_a, Pm()), (f_b, Pm())])]
    assert analyse(pooled, ["exact"], cl, 0.05, single, R, boot=0)["interaction"]["exact"]["units"] == 0
    one = [(r1, Pm(), [(r1, Pm())])]
    assert analyse(one, ["exact"], cl, 0.05, single, R, boot=0)["interaction"]["exact"]["units"] == 5
    print("composition self-check passed", {k: round(v, 4) for k, v in x["by_length"]["all/additive"].items() if isinstance(v, float)})


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        selftest()
    elif sys.argv[1] == "dev":
        dev(sys.argv[2], sys.argv[3])
    else:
        small(sys.argv[2], sys.argv[3], sys.argv[4])
