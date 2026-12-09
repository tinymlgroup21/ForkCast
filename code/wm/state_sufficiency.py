"""does the path still matter once the state is known? Nested tree models on the step effects of the stage-1
training runs. Planned, descriptive, visible dev data only, no claim; CPU.

  LLMWM_NODES=nodes_v3 python -m wm.state_sufficiency fit ROWS.jsonl SCRATCH [SETTING]     # resumable: one file per fit
  LLMWM_NODES=nodes_v3 python -m wm.state_sufficiency report ROWS.jsonl SCRATCH results/state_sufficiency_v3.md   # + .json
  python -m wm.state_sufficiency --selftest

Edges: every visible node of a training parent of the stage-1 scope (plan/small_v3.txt: 190 parents of 46 runs with a
train unit) with its C4 step effect (NLL after the step minus before it, d_step) and the previous node's state record.
Scored: the edges with a history (second to fourth action); every edge is used for fitting. Six folds of runs (dealt in
the order of a hash of the run); a fold's edges are predicted by the models fitted on the other five; cluster = run.
The models differ only in what they read ( table; the last three nested):
  action only            card (size, shape, vocabulary), stage fraction of the root, the step
  history only           + the earlier actions, the root's state record and NLLs
  state                  card, stage fraction, the step, the previous node's state record and the tokens / LR integral
                         trained since the root (tokens from the budgets; each earlier training action's LR integral
                         from node.json of its visible nodes on the parent)
  + previous NLLs        + the previous node's NLLs (four sets)
  + root                 + the root's state record and NLLs
  + earlier actions      + the earlier actions
and the zero predictor. sklearn HistGradientBoostingRegressor (LightGBM is not installed in the project venv) with the
issue's fixed settings: L1 loss, 1,000 iterations, 15 leaves, learning rate 0.03, no early stopping; it draws no random
numbers here (no subsampling, under 200,000 rows), so one fit stands for the issue's mean of three seeds. Robustness:
2,000 iterations and 31 leaves; squared error.
Scores: MAE over the scored edges (pooled, as in the issue), by kind of the step, by number of earlier actions and by
whether an earlier action prunes; next to each the replicate noise of the step effect on the same edges, the mean of
|(NLL(<node>r) - NLL(the node <node>r was computed)) - (NLL(<node>) - NLL(its previous node))| (the corrected
definition), and apart the replicates that start from the same node. The six differences (MAE of a minus b): state -
history only, + previous NLLs, + root, + earlier actions, all three together, everything - history only (the control of
reading 4: a model whose columns contain another's and does worse shows a cost of the fit, not less information); 95% CI
over runs (2,000 resamples), two-sided sign-flip p on run sums (wm.metrics.signflip), Holm over the six on all scored
edges in the main settings, and the folds (of 6) in which the error goes down.
"""
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from .cost import TOKENS_B
from .metrics import holm, signflip

REPO = "."
T = "heldout_c4"
SETS = ("heldout_c4", "heldout_fwe", "wikitext_val", "heldout_wiki26")
NFOLD = 6
SETTINGS = {"main": {"loss": "absolute_error", "max_iter": 1000, "max_leaf_nodes": 15, "learning_rate": 0.03},
            "larger trees": {"loss": "absolute_error", "max_iter": 2000, "max_leaf_nodes": 31, "learning_rate": 0.03},
            "squared error": {"loss": "squared_error", "max_iter": 1000, "max_leaf_nodes": 15, "learning_rate": 0.03}}
MODELS = {"action only": ("card", "step"), "history only": ("card", "step", "earlier", "root"),
          "state": ("card", "step", "prev_state", "tokens"), "+ previous NLLs": ("card", "step", "prev_state", "tokens", "prev_nll"),
          "+ root": ("card", "step", "prev_state", "tokens", "prev_nll", "root"),
          "+ earlier actions": ("card", "step", "prev_state", "tokens", "prev_nll", "root", "earlier")}
DIFFS = (("state", "history only"), ("+ previous NLLs", "state"), ("+ root", "+ previous NLLs"), ("+ earlier actions", "+ root"),
         ("+ earlier actions", "state"), ("+ earlier actions", "history only"))
DIFF_NAMES = ("state minus history only", "+ previous node's NLLs", "+ root", "+ earlier actions (the path)",
              "all three together", "everything minus history only (control)")
KIND = {"prune": "prune", "train": "recover", "quant": "quantize"}
GROUPS = {"all": lambda e: True, "prune": lambda e: e["kind"] == "prune", "recover": lambda e: e["kind"] == "recover",
          "quantize": lambda e: e["kind"] == "quantize", "1 earlier action": lambda e: e["depth"] == 2,
          "2 earlier actions": lambda e: e["depth"] == 3, "3 earlier actions": lambda e: e["depth"] == 4,
          "after a pruning": lambda e: e["after_prune"], "before any pruning": lambda e: not e["after_prune"]}
slug = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
ACT = lambda a: json.dumps(a, sort_keys=True)


def edges(rows_path):
    """(edges sorted by node id, counts of the nodes left out by reason). An edge: node, parent, run, depth, step effect
    y, kind of the step, whether an earlier action prunes, and its feature blocks (x). Visible rows and their own
    files only (labels.json of the root, node.json of visible training nodes)."""
    from .baselines import action_vec, features
    from .clusters import load as clusters
    from .sched import NODES
    assert os.path.basename(NODES) == "nodes_v3", "set LLMWM_NODES=nodes_v3"
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    units = [json.loads(l) for l in open(os.path.join(REPO, "splits", "units.jsonl"))]
    vis = {r["node"]: r["visible"] for r in map(json.loads, open(os.path.join(REPO, "splits", "nodes.jsonl")))}
    scope = set(open(os.path.join(REPO, "plan", "small_v3.txt")).read().split())
    parents = scope & {u["parent"] for u in units if u["split"] == "train"}
    path = {n: u["path"][:i + 1] for u in units for i, n in enumerate(u["path"])}
    run = clusters("run")
    R = {r["node"]: r for r in map(json.loads, open(rows_path)) if r["visible"] and r["parent"] in parents}
    keys = sorted({k for r in R.values() for k, v in (r.get("root_state") or {}).items() if isinstance(v, (int, float))})
    nan = float("nan")
    masked = lambda p, s: s in set(reg[p].get("masked_sets") or ())
    roots = {p: json.load(open(os.path.join(NODES, p, "root", "labels.json")))["nll"] for p in sorted({r["parent"] for r in R.values()})}
    root_nll = lambda p: [nan if masked(p, s) or s not in roots[p] else roots[p][s]["mean"] for s in SETS]
    # tokens since the root from the program (budget x TOKENS_B); the LR integral of a training action on a parent from
    # node.json of its visible nodes (one schedule per parent and action, wherever it is applied): an earlier node of a
    # visible path can be a sealed test endpoint, whose files are never read
    lri = defaultdict(set)
    for n, r in R.items():
        f = os.path.join(NODES, r["parent"], n, "node.json")
        if r["program"][-1]["op"] == "train" and vis.get(n) and os.path.exists(f):
            lri[(r["parent"], ACT(r["program"][-1]))].add(round(float(json.load(open(f)).get("lr_integral", nan)), 6))
    E, drop = [], Counter()
    for n, r in sorted(R.items()):
        prog, pth, p, ds = r["program"], path[n], r["parent"], (r.get("d_step") or {}).get(T)
        prev = pth[-2] if len(pth) > 1 else None
        why = ("no C4 step effect (previous node not visible or not labelled)" if ds is None else "no state record of the previous node"
               if not r.get("prev_state") else "previous node not in the row file" if prev and prev not in R else None)
        if why:
            drop[why] += 1
            continue
        tr = [a for a in prog[:-1] if a["op"] == "train"]
        tok = [sum(a["budget"] for a in tr) * TOKENS_B / 1e9,
               sum(sum(lri[(p, ACT(a))]) / len(lri[(p, ACT(a))]) if lri.get((p, ACT(a))) else nan for a in tr)]
        z = [0.0] * len(action_vec(prog[0]))
        E.append({"node": n, "parent": p, "run": run[p], "depth": len(prog), "y": ds["d"], "kind": KIND[prog[-1]["op"]],
                  "after_prune": any(a["op"] == "prune" for a in prog[:-1]),
                  "x": {"card": features(r, [], reg)[:7], "step": action_vec(prog[-1]),
                        "earlier": sum((action_vec(prog[i]) if i < len(prog) - 1 else z for i in range(3)), []),
                        "prev_state": [float(r["prev_state"].get(k, nan)) for k in keys], "tokens": tok,
                        "prev_nll": root_nll(p) if prev is None else [R[prev]["nll"].get(s, nan) for s in SETS],
                        "root": [float((r.get("root_state") or {}).get(k, nan)) for k in keys] + root_nll(p)}})
    return E, drop, {"state_fields": len(keys), "training actions with more than one LR integral": sum(len(v) > 1 for v in lri.values())}


def folds(runs):
    """Run -> fold: the runs in the order of a hash of their name, dealt in turn to six folds."""
    order = sorted(runs, key=lambda c: hashlib.sha1(f"57|{c}".encode()).hexdigest())
    return {c: i % NFOLD for i, c in enumerate(order)}


def fold_sets(E, fo, f):
    """(the fitting edges of fold f: every edge of the other folds' runs; its scored edges: its own runs' edges with a
    history), each sorted by node id."""
    return [e for e in E if fo[e["run"]] != f], [e for e in E if fo[e["run"]] == f and e["depth"] > 1]


def fit_predict(train, score, blocks, params):
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    X = lambda es: np.array([sum((e["x"][b] for b in blocks), []) for e in es])
    return H(early_stopping=False, random_state=0, **params).fit(X(train), np.array([e["y"] for e in train])).predict(X(score))


def fit(rows_path, out, only=None):
    """Every (setting, model, fold) whose prediction file is missing (a CPU job can be preempted: resumable)."""
    E, drop, info = edges(rows_path)
    fo = folds({e["run"] for e in E})
    print(json.dumps({"edges": len(E), "scored": sum(e["depth"] > 1 for e in E), "left_out": drop, **info}), flush=True)
    os.makedirs(out, exist_ok=True)
    for s, params in SETTINGS.items():
        for m, blocks in MODELS.items():
            for f in range(NFOLD):
                fn = os.path.join(out, f"{slug(s)}_{slug(m)}_f{f}.npy")
                if (only and s != only) or os.path.exists(fn):
                    continue
                tr, sc = fold_sets(E, fo, f)
                with open(fn + ".tmp", "wb") as fh:
                    np.save(fh, fit_predict(tr, sc, blocks, params))
                os.replace(fn + ".tmp", fn)
                print(s, m, f, len(tr), len(sc), flush=True)


def step_noise(E):
    """{node: (|step effect - the replicate's step effect|, the replicate starts from the same node)} for the scored
    edges with a copy <node>r (wm.sched.Plan: the copy is computed from <previous node>r, or from the previous node
    itself when that has no copy); every NLL from labels.json of the visible node, its copy and their previous nodes."""
    from .noise import labels
    from .sched import NODES, Plan
    plan = Plan()
    nll = lambda p, n: ((labels(os.path.join(NODES, p, n)) or {}).get("nll", {}).get(T) or {}).get("mean")
    out = {}
    for e in E:
        n, p = e["node"], e["parent"]
        if e["depth"] < 2 or n + "r" not in plan.nodes:
            continue
        prev, prev_r = plan.nodes[n]["prev"], plan.nodes[n + "r"]["prev"]
        v = [nll(p, n), nll(p, prev), nll(p, n + "r"), nll(p, prev_r)]
        if None not in v:
            out[n] = (abs((v[0] - v[1]) - (v[2] - v[3])), prev_r == prev)
    return out


def diff(S, pa, pb, fo, boot=2000):
    """MAE of a minus b on the edges S: mean of |a - y| - |b - y|, 95% CI over runs, sign-flip p on run sums, and the
    folds (of those holding edges) in which it is below 0 and in which it has the sign of the mean."""
    d = [abs(pa[e["node"]] - e["y"]) - abs(pb[e["node"]] - e["y"]) for e in S]
    by, byf = defaultdict(list), defaultdict(list)
    for e, x in zip(S, d):
        by[e["run"]].append(x)
        byf[fo[e["run"]]].append(x)
    runs = sorted(by)
    s, n = np.array([sum(by[c]) for c in runs]), np.array([len(by[c]) for c in runs])
    W = np.random.default_rng(0).multinomial(len(runs), [1 / len(runs)] * len(runs), size=boot)
    m = np.sort((W @ s) / (W @ n))
    return {"diff": float(np.mean(d)), "ci": [float(m[int(0.025 * (boot - 1))]), float(m[int(0.975 * (boot - 1))])],
            "p_signflip": signflip(list(s)), "folds_down": int(sum(np.mean(v) < 0 for v in byf.values())), "folds": len(byf),
            "folds_agree": int(sum(np.sign(np.mean(v)) == np.sign(np.mean(d)) for v in byf.values())),
            "edges": len(S), "runs": len(runs)}


def score(E, P, fo, noise):
    """P: {setting: {model: {node: prediction}}}. Per group: edges, MAE of every model and the zero predictor (main
    settings), the replicate noise of the step effect on the same edges, the six differences; on all edges the six
    differences in every setting and Holm over the main ones."""
    S = [e for e in E if e["depth"] > 1]
    res = {"groups": {}, "settings": {}}
    for g, keep in GROUPS.items():
        G = [e for e in S if keep(e)]
        if not G:
            continue
        nz = [noise[e["node"]] for e in G if e["node"] in noise]
        mae = lambda pr: float(np.mean([abs(pr[e["node"]] - e["y"]) for e in G]))
        res["groups"][g] = {"edges": len(G), "mae": {m: mae(P["main"][m]) for m in MODELS} | {"zero": mae(defaultdict(float))},
                            "noise": {"edges": len(nz), "mean": float(np.mean([x for x, _ in nz])) if nz else None,
                                      "same_node_edges": sum(s for _, s in nz),
                                      "same_node_mean": float(np.mean([x for x, s in nz if s])) if any(s for _, s in nz) else None},
                            "diffs": {k: diff(G, P["main"][a], P["main"][b], fo) for k, (a, b) in zip(DIFF_NAMES, DIFFS)}}
    for s in P:
        res["settings"][s] = {k: diff(S, P[s][a], P[s][b], fo) for k, (a, b) in zip(DIFF_NAMES, DIFFS)}
        res["settings"][s]["mae"] = {m: float(np.mean([abs(P[s][m][e["node"]] - e["y"]) for e in S])) for m in MODELS}
    h = holm({k: res["settings"]["main"][k]["p_signflip"] for k in DIFF_NAMES})
    for k in DIFF_NAMES:
        res["settings"]["main"][k]["p_holm"] = h[k]
    return res


f3 = lambda x: "-" if x is None or x != x else f"{x:.3f}"
cell = lambda d: f"{d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}], p {d['p_signflip']:.3f}" + (
    f" (Holm {d['p_holm']:.3f})" if "p_holm" in d else "") + f", {d['folds_down']}/{d['folds']}"


def rule(res):
    """The pre-stated rule of "the path matters" applied to these numbers."""
    d, g = res["settings"]["main"]["+ earlier actions (the path)"], res["groups"]["all"]
    y = g["noise"]["mean"]
    holds = d["ci"][1] < 0 and d["p_holm"] < 0.05 and d["folds_down"] >= 5 and y is not None and -d["diff"] > y
    return holds, d, y


def report(rows_path, out, md_path):
    E, drop, info = edges(rows_path)
    nk = info["state_fields"]
    fo = folds({e["run"] for e in E})
    P = {s: {m: {} for m in MODELS} for s in SETTINGS}
    for s in SETTINGS:
        for m in MODELS:
            for f in range(NFOLD):
                fn = os.path.join(out, f"{slug(s)}_{slug(m)}_f{f}.npy")
                assert os.path.exists(fn), f"missing fit {fn}: run `fit` first"
                P[s][m].update(zip((e["node"] for e in fold_sets(E, fo, f)[1]), np.load(fn).tolist()))
    noise = step_noise(E)
    res = score(E, P, fo, noise)
    res.update({"edges": len(E), "scored": sum(e["depth"] > 1 for e in E), "runs": len(fo), "parents": len({e["parent"] for e in E}),
                **info, "left_out": dict(drop), "folds": {c: f for c, f in sorted(fo.items())},
                "settings_params": SETTINGS, "model_class": "sklearn HistGradientBoostingRegressor (LightGBM not installed)"})
    holds, d, y = rule(res)
    res["rule"] = {"path_matters": holds, "earlier_actions_diff": d, "noise": y}
    gs = list(res["groups"])
    md = ["# #57 item 1: state sufficiency on the stage-1 training runs (C4 step effect, nats; descriptive, no claim)\n",
          f"{res['edges']} visible edges of {res['parents']} training parents of the stage-1 scope ({res['runs']} runs), "
          f"{res['scored']} of them scored (second to fourth action); left out: " + (", ".join(f"{v} {k}" for k, v in sorted(drop.items())) or "none")
          + f". The state record has {nk} fields. Six folds of runs (by hash), each predicted by the models fitted on the other five; "
          "cluster = run. sklearn HistGradientBoostingRegressor, because LightGBM is not installed in the project venv: L1 loss, "
          "1,000 iterations, 15 leaves, learning rate 0.03, no early stopping (the issue's fixed settings; no random numbers are "
          "drawn, so one fit stands for the mean of three seeds). The tuned quantile GBDT and TabPFN-3.5 are not in the table: "
          "their prediction files hold d_root per score unit of a dev view, not the step effect of an edge, and fitting them on "
          "the edges is a new run. The rows are those of `rows_v3.jsonl` (26 Nov). `wm/state_sufficiency.py`.", "",
          "## MAE by group (main settings)\n", "| model | " + " | ".join(f"{g} ({res['groups'][g]['edges']})" for g in gs) + " |",
          "|---|" + "---|" * len(gs)]
    for m in list(MODELS) + ["zero"]:
        md.append(f"| {m} | " + " | ".join(f3(res["groups"][g]["mae"][m]) for g in gs) + " |")
    md.append("| replicate noise of the step effect (mean absolute; edges) | " + " | ".join(
        f"{f3(res['groups'][g]['noise']['mean'])} ({res['groups'][g]['noise']['edges']})" for g in gs) + " |")
    md.append("| of these, the replicate starts from the same node (edges) | " + " | ".join(
        f"{f3(res['groups'][g]['noise']['same_node_mean'])} ({res['groups'][g]['noise']['same_node_edges']})" for g in gs) + " |")
    md += ["", "## The six differences on all scored edges (MAE a - b; negative = lower error; 95% CI over runs, sign-flip p, "
           "Holm over the six in the main settings, folds of 6 in which the error goes down; the JSON also counts the folds that agree in sign with the mean)\n",
           "| difference | " + " | ".join(SETTINGS) + " |", "|---|" + "---|" * len(SETTINGS)]
    for k in DIFF_NAMES:
        md.append(f"| {k} | " + " | ".join(cell(res["settings"][s][k]) for s in SETTINGS) + " |")
    md += ["", "MAE on all scored edges per setting: " + "; ".join(
        f"{s}: " + ", ".join(f"{m} {f3(v)}" for m, v in res["settings"][s]["mae"].items()) for s in SETTINGS) + ".", "",
           "## The six differences by group (main settings)\n", "| group | " + " | ".join(DIFF_NAMES) + " |", "|---|" + "---|" * len(DIFF_NAMES)]
    for g in gs:
        md.append(f"| {g} ({res['groups'][g]['edges']}) | " + " | ".join(cell(res["groups"][g]["diffs"][k]) for k in DIFF_NAMES) + " |")
    md += ["", "## The pre-stated rule\n",
           "The path matters if adding the earlier actions to the model that reads the state, the previous node's NLLs and the "
           "root lowers the MAE on the scored edges by more than the replicate noise of the step effect on the same edges, with "
           "the 95% CI over runs below zero, the Holm-adjusted sign-flip p (over the six differences) below 0.05 and the error "
           "lower in at least 5 of the 6 folds. A model whose columns contain another's and does worse (everything minus history "
           "only) shows a cost of the fit, never less information.", "",
           f"Here: + earlier actions {cell(d)} against a replicate noise of {f3(y)}: the rule {'holds' if holds else 'does not hold'}.", ""]
    open(md_path, "w").write("\n".join(md) + "\n")
    json.dump(res, open(md_path.rsplit(".", 1)[0] + ".json", "w"), indent=1, default=float)
    print("wrote", md_path, json.dumps(res["rule"], default=float))


def selftest():
    """Synthetic edges whose effect is a function of the previous state: the state model beats the history model in every
    fold, the folds are whole runs, the differences and the rule are computed as stated."""
    rng = np.random.default_rng(0)
    E = []
    for c in range(12):  # 12 runs: exact sign-flip, fast
        for i in range(24):
            st_, depth = rng.normal(size=3).tolist(), 1 + i % 4
            E.append({"node": f"{c:02d}-{i:02d}", "parent": f"p{c}", "run": f"r{c}", "depth": depth, "kind": ("prune", "recover", "quantize")[i % 3],
                      "after_prune": i % 2 == 0, "y": 2 * st_[0] + 0.05 * rng.normal(),
                      "x": {"card": [float(c % 3)], "step": [float(i % 3)], "earlier": [float(depth)], "prev_state": st_, "tokens": [0.0, 0.0],
                            "prev_nll": [st_[0] + 0.01 * rng.normal()], "root": [0.0]}})
    fo = folds({e["run"] for e in E})
    assert sorted(Counter(fo.values()).values()) == [2] * 6
    small = {"loss": "absolute_error", "max_iter": 10, "max_leaf_nodes": 7, "learning_rate": 0.3}
    P = {"main": {m: {} for m in MODELS}}
    for f in range(NFOLD):
        tr, sc = fold_sets(E, fo, f)
        assert not {e["run"] for e in tr} & {e["run"] for e in sc} and all(e["depth"] > 1 for e in sc)
        for m, blocks in MODELS.items():
            P["main"][m].update(zip((e["node"] for e in sc), fit_predict(tr, sc, blocks, small).tolist()))
    res = score(E, P, fo, {e["node"]: (0.01, e["depth"] == 2) for e in E if e["depth"] > 1})
    d = res["settings"]["main"]["state minus history only"]
    assert d["diff"] < 0 and d["ci"][1] < 0 and d["folds_down"] == 6 and d["p_holm"] <= 6 * d["p_signflip"] + 1e-12, d
    g = res["groups"]["all"]
    assert g["edges"] == 12 * 18 and g["noise"]["edges"] == 12 * 18 and g["noise"]["same_node_edges"] == 12 * 6
    assert g["mae"]["state"] < min(g["mae"]["history only"], g["mae"]["zero"]), g["mae"]
    holds, dd, y = rule(res)
    assert abs(y - 0.01) < 1e-12 and holds == (dd["ci"][1] < 0 and dd["p_holm"] < 0.05 and dd["folds_down"] >= 5 and -dd["diff"] > 0.01)
    print("state_sufficiency self-check passed", {m: round(v, 3) for m, v in g["mae"].items()})


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        selftest()
    elif sys.argv[1] == "fit":
        fit(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        report(sys.argv[2], sys.argv[3], sys.argv[4])
