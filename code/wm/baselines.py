"""Baseline predictors on the visible data, scored on val (a check) and on every dev split (settings are
selected on the dev mean). The sealed test splits are never read here.

  python -m wm.baselines ROWS.jsonl [--target heldout_c4] [--version v1] [--boot 1000] [--out OUT.json] [--tune]

  program-mean   mean effect of the same program over the training rows (falls back to the global mean)
  lookup         mean effect of the same program on training parents of the same size and stage, falling back
                 to the same size, then to program-mean
  last-op-mean   mean effect of programs ending with the same kind of action
  gbdt           HistGradientBoostingRegressor on model fields + root probe state + program encoding;
                 gbdt-none / gbdt-probe: without the state / with the probe quality only ( state ablation)
Scores: wm.metrics with compression-target groups and 95% bootstrap CIs over parents; val also per
stratum; gbdt vs lookup as a paired difference. Views and exclusions (calib, v1 cpt): wm.dataset.views.
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

from .dataset import usable, views
from .metrics import DEV, comp_target, dev_entries, dev_mean, dev_split, paired, summary

REPO = "."
OPS = ("prune", "quant", "train")
METHODS = ("wanda", "sparsegpt", "rtn", "gptq", "lora", "ft", "cpt", "magnitude", "awq")  # magnitude, awq: v3
# a method outside METHODS (HQQ, NF4, RIA: test_F only) has an all-zero method code, i.e. unknown; with
# LLMWM_METHOD_ATTR=1 every step also gets the method's numeric attributes, what its sentence in METHOD_TEXT says:
# uses calibration data, compensates the error in the remaining weights, activation-aware, group size, non-uniform levels
ATTR = os.environ.get("LLMWM_METHOD_ATTR") == "1"
METHOD_ATTR = {"wanda": (1, 0, 1, 0, 0), "sparsegpt": (1, 1, 0, 0, 0), "magnitude": (0, 0, 0, 0, 0), "ria": (1, 0, 1, 0, 0),
               "rtn": (0, 0, 0, 128, 0), "gptq": (1, 1, 0, 128, 0), "awq": (1, 0, 1, 128, 0), "hqq": (0, 0, 0, 128, 0),
               "nf4": (0, 0, 0, 64, 1)}
N_ATTR = 5 if ATTR else 0
NEAR = os.environ.get("LLMWM_NEAR") == "1"  # the nearest training row's effect and its distance as columns


def near_axis(view):
    """the fold axis of a view, whose group a training row's near columns leave out: run (seed,
    val), size (size, size-pythia), stage, family (its lineage), programs (the program), method (every method of the
    row), settings (every pruning sparsity and bit width of the row; settings-interp / -extrap)."""
    g = view.split("-")[0] if view else None
    return g if g in ("size", "stage", "family", "programs", "method", "settings") else "run"


_LIN = {}


def near_groups(r, axis, reg):
    """The row's groups on the axis, as a set (a row with two methods or settings has two)."""
    p = reg[r["parent"]]
    if axis == "run":
        return {run_of(r["parent"])}
    if axis == "family":
        if not _LIN:
            from .clusters import load
            _LIN.update(load("lineage"))
        return {_LIN.get(r["parent"], p["family"])}
    if axis in ("size", "stage"):
        return {p["params"] if axis == "size" else p.get("stage")}
    if axis == "programs":
        return {pkey(r["program"])}
    if axis == "method":
        return {(a["op"], a["method"]) for a in r["program"] if a.get("method")}
    return {(a["op"], a.get("sparsity") if a["op"] == "prune" else a.get("bits")) for a in r["program"] if a["op"] in ("prune", "quant")}


def near_sources(train, reg, view):
    """Per distinct group set of the training rows: (the training rows outside it, the indices of the rows it covers)."""
    ax = near_axis(view)
    gs = [frozenset(near_groups(r, ax, reg)) for r in train]
    by = defaultdict(list)
    for i, g in enumerate(gs):
        by[g].append(i)
    return [([train[j] for j in range(len(train)) if not (gs[j] & g)], idx) for g, idx in by.items()]


def with_near(train, others, reg, view):
    """copies of the rows with "_near" = the nearest-lookup effect (wm.predictor.nearest_effect,
    the mean over the nearest training rows of the same program, all ties) and the log10 size and schedule-fraction
    distance to them. The rows of each list in `others` (score, calib, the early-stopping runs) get them from `train`.
    (twenty-third pass): a training row gets them from the training rows outside its own group on the view's fold axis
    (near_groups), the way the fold builds them for its score rows; before, only the row itself was left out, so a
    training row with a sibling run at its size and stage copied its own program at distance 0, which no score row can.
    Returns (train with columns, [each list of others with columns])."""
    from .predictor import nearest_effect
    col = lambda src, near, r: ([float(np.mean([src[i]["y"] for i in near[r["node"]][0]])), *near[r["node"]][1]]
                                if r["node"] in near else [float(np.mean([x["y"] for x in train])), math.nan, math.nan])
    tr = [None] * len(train)
    for src, idx in near_sources(train, reg, view):
        near = nearest_effect(src, [train[i] for i in idx], reg) if src else {}
        for i in idx:
            tr[i] = {**train[i], "_near": col(src, near, train[i])}
    out = []
    for rs in others:
        near = nearest_effect(train, rs, reg)
        out.append([{**r, "_near": col(train, near, r)} for r in rs])
    return tr, out


_NEAR_MEMO = {}


def near_cached(train, others, reg, view):
    """with_near, memoised on (view, the node ids of every list): a quantile fit calls it with the same rows 57 times."""
    key = (view, tuple(r["node"] for r in train), tuple(tuple(r["node"] for r in rs) for rs in others))
    if key not in _NEAR_MEMO:
        if len(_NEAR_MEMO) >= 4:  # ponytail: the last four row sets; a view's fits reuse at most two
            _NEAR_MEMO.pop(next(iter(_NEAR_MEMO)))
        _NEAR_MEMO[key] = with_near(train, others, reg, view)
    return _NEAR_MEMO[key]


def action_vec(a):
    v = [float(a["op"] == o) for o in OPS]
    m = a.get("method") or a.get("kind")
    v += [float(m == x) for x in METHODS]
    s = a.get("sparsity")
    v += [0.5 if s == "2:4" else float(s or 0), float(s == "2:4"), float(a.get("bits", 0)), float(a.get("budget", 0)),
          float(a.get("rank", 0)), float(a.get("r", 0))]
    return v + (list(map(float, METHOD_ATTR.get(m, (0,) * 5))) if ATTR else [])


def features(r, state_keys, reg):
    p = reg[r["parent"]]
    m = r.get("root_model") or {}
    x = [math.log10(p["params"]), float(p.get("stage_frac") or 1.0), float(m.get("layers") or 0), float(m.get("width") or 0),
         float(m.get("heads") or 0), float(m.get("kv_heads") or 0), math.log10(float(m.get("vocab") or 1))]
    st = r.get("root_state") or {}
    x += [float(st.get(k, float("nan"))) for k in state_keys]
    prog = r["program"]
    for i in range(4):
        x += action_vec(prog[i]) if i < len(prog) else [0.0] * (len(OPS) + len(METHODS) + 6 + N_ATTR)
    x += [len(prog), float(any(a["op"] == "prune" for a in prog)), float(any(a["op"] == "quant" for a in prog))]
    return x + (r["_near"] if NEAR else [])


def pkey(prog):
    return json.dumps(prog, sort_keys=True)


def predict(train, score, reg):
    """name -> predictions for the score rows, every baseline fitted on the training rows only."""
    state_keys = sorted({k for r in train for k, v in (r.get("root_state") or {}).items() if isinstance(v, (int, float))})
    gmean = float(np.mean([r["y"] for r in train]))
    by_prog, by_size, by_stage, by_last = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for r in train:
        pk, p, last = pkey(r["program"]), reg[r["parent"]], r["program"][-1]
        by_prog[pk].append(r["y"])
        by_size[(pk, p["params"])].append(r["y"])
        by_stage[(pk, p["params"], p["stage"])].append(r["y"])
        by_last[(last["op"], last.get("method") or last.get("kind"))].append(r["y"])
    m = lambda xs: float(np.mean(xs))
    gmed = float(np.median([r["y"] for r in train]))
    from .predictor import nearest_effect, nearest_rows  # the retrieval of the in-context baseline, k and order not tuned
    near, near32 = nearest_effect(train, score, reg), nearest_rows(train, score, reg, k=32)
    preds = {"program-mean": [], "lookup": [], "last-op-mean": [],
             "program-median": [float(np.median(by_prog[pkey(r["program"])])) if pkey(r["program"]) in by_prog else gmed for r in score],
             # the mean over the training rows of the same program at the smallest distance (all ties)
             "nearest": [float(np.mean([train[i]["y"] for i in near[r["node"]][0]])) for r in score],
             "nearest-median32": [float(np.median([train[i]["y"] for i in near32[r["node"]]])) for r in score]}
    for r in score:
        pk, p, last = pkey(r["program"]), reg[r["parent"]], r["program"][-1]
        pm = m(by_prog[pk]) if pk in by_prog else gmean
        k3, k2, lk = (pk, p["params"], p["stage"]), (pk, p["params"]), (last["op"], last.get("method") or last.get("kind"))
        preds["program-mean"].append(pm)
        preds["lookup"].append(m(by_stage[k3]) if k3 in by_stage else m(by_size[k2]) if k2 in by_size else pm)
        preds["last-op-mean"].append(m(by_last[lk]) if lk in by_last else gmean)
    from sklearn.ensemble import HistGradientBoostingRegressor
    from .predictor import STATE_KEYS
    # state ablation: model fields only / + probe quality / + per-block statistics (= gbdt)
    for name, keys in (("gbdt-none", []), ("gbdt-probe", [k for k in state_keys if k in STATE_KEYS]), ("gbdt", state_keys)):
        X = np.array([features(r, keys, reg) for r in train])
        gb = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=0).fit(X, [r["y"] for r in train])
        preds[name] = gb.predict(np.array([features(r, keys, reg) for r in score])).tolist()
    return preds


VARIANTS = tuple(os.environ.get("LLMWM_VARIANTS", "none,probe,full").split(","))  # state ablation (the attribute runs: full)


def keys_for(variant, state_keys):
    from .predictor import STATE_KEYS
    return {"none": [], "probe": [k for k in state_keys if k in STATE_KEYS], "full": state_keys}[variant]


_RUN = {}


def run_of(parent):
    """the training run of a parent (splits/clusters.json); folds, subsets and early stopping go by run."""
    if not _RUN:
        from .clusters import load
        _RUN.update(load("run"))
    return _RUN[parent]


def cl(view):
    """the cluster map of a view's CIs: lineages for the v2 family view (several lineages), else runs
    (a v3 family fold is one lineage, so its runs)."""
    from .clusters import load
    return load("lineage" if view == "family" else "run")


def sample_space(rng):
    """the GBDT search space (max_iter by early stopping on held-out runs, fit_predict)."""
    return {"learning_rate": round(10 ** rng.uniform(-2, -0.5), 5), "max_leaf_nodes": rng.choice([7, 15, 31, 63, 127]),
            "min_samples_leaf": rng.choice([5, 10, 20, 50, 100]), "l2_regularization": rng.choice([0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0]),
            "max_features": round(rng.uniform(0.3, 1.0), 3)}


def fit_predict(train, score, reg, variant, params, seed, view=None):
    """the number of boosting iterations is found by early stopping on whole held-out runs (every 10th run
    in hash order, at least one), never on other programs of the training checkpoints; then the model is refitted on
    every training row with that number. With LLMWM_NEAR=1 (twenty-third pass) the early-stopping runs are set apart
    first: the fitted part's near columns come from the fitted part only (the held runs' from the fitted part, as score
    rows), and the refit's columns are built again from every training row (`view`: the fold axis, near_axis)."""
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    runs = sorted({run_of(r["parent"]) for r in train}, key=lambda c: hashlib.sha1(f"es|{c}".encode()).hexdigest())
    held = set(runs[:max(1, len(runs) // 10)]) if len(runs) > 1 else set()
    fit_rows, held_rows = [r for r in train if run_of(r["parent"]) not in held], [r for r in train if run_of(r["parent"]) in held]
    if NEAR:
        if view is None:
            raise SystemExit("LLMWM_NEAR=1 needs the view of the fit (its fold axis): fit_predict(..., view=name)")
        if held:
            fit_rows, (held_rows,) = near_cached(fit_rows, [held_rows], reg, view)
        train, (score,) = near_cached(train, [score], reg, view)
    sk = sorted({k for r in train for k, v in (r.get("root_state") or {}).items() if isinstance(v, (int, float))})
    keys = keys_for(variant, sk)
    X, y = np.array([features(r, keys, reg) for r in train]), np.array([r["y"] for r in train])
    n = 2000
    if held:
        Xf, yf = np.array([features(r, keys, reg) for r in fit_rows]), np.array([r["y"] for r in fit_rows])
        Xh, yh = np.array([features(r, keys, reg) for r in held_rows]), np.array([r["y"] for r in held_rows])
        es = H(max_iter=2000, early_stopping=True, n_iter_no_change=30, random_state=seed, **params)
        es.fit(Xf, yf, X_val=Xh, y_val=yh)
        n = max(1, int(np.argmax(es.validation_score_)))  # the best iteration (index 0: before the first tree), not
        # n_iter_, which counts the 30 patience iterations after it (review 11-25)
    gb = H(max_iter=n, early_stopping=False, random_state=seed, **params).fit(X, y)
    return gb.predict(np.array([features(r, keys, reg) for r in score])).tolist()


SHARD = tuple(map(int, os.environ["LLMWM_SHARD"].split("/"))) if os.environ.get("LLMWM_SHARD") else None


def mine(i):
    """LLMWM_SHARD=k/n (v3: the / runs spread over CPU jobs): this job takes the items (settings, views, blocks)
    with index % n == k and writes its own log (own); a run without it reads every shard's log (logs), computes what is
    left and writes the results."""
    return SHARD is None or i % SHARD[1] == SHARD[0]


def own(path):
    return f"{path}.shard{SHARD[0]}of{SHARD[1]}" if SHARD else path


def logs(path):
    return [x for x in [path] + sorted(glob.glob(glob.escape(path) + ".shard*")) if os.path.exists(x) and not x.endswith(".done")]


def tune(V, reg, log_path, n_settings=64, variants=VARIANTS, extra=None, version="v2"):
    """random search over n_settings per variant, each fitted on every dev split's training rows and scored on
    its score rows; selected on the dev-mean Kendall tau (lower dev-mean regret breaks ties). Progress is appended to
    log_path, so a preempted CPU job resumes where it stopped. extra: fixed parameters of every setting (the quantile GBDT tuned with its own loss, {"loss": "quantile", "quantile": 0.5})."""
    import random
    done = {}
    for lp in logs(log_path):
        for l in open(lp):
            x = json.loads(l)
            done[(x["variant"], x["i"])] = x
    rng = random.Random(29)
    space = [sample_space(rng) for _ in range(n_settings)]
    best = {}
    for variant in variants:
        for i, params in enumerate(space):
            params = dict(params, **(extra or {}))
            if (variant, i) not in done and mine(i):
                sc, rc = {}, {}
                for v in (v for v in V if dev_split(v, version)):
                    train, score, _ = V[v]
                    if not train or not score:
                        continue
                    mu = fit_predict(train, score, reg, variant, params, 0, view=v)
                    rc[v] = [{"parent": r["parent"], "mu": m, "d": r["y"], "target": comp_target(r["program"])}
                             for r, m in zip(score, mu)]
                    sc[v] = summary(rc[v])
                sc = dev_entries(sc, rc, version)
                rec = {"variant": variant, "i": i, "params": params,
                       "tau": float(np.mean([x["kendall_tau"] for x in sc.values()])),
                       "regret": float(np.mean([x.get("regret", np.nan) for x in sc.values()]))}
                with open(own(log_path), "a") as f:
                    f.write(json.dumps(rec) + "\n")
                done[(variant, i)] = rec
        left = [i for i in range(n_settings) if (variant, i) not in done]
        if left:  # only with LLMWM_SHARD: the other shards' settings
            sys.exit(print(f"tune shard {SHARD}: own settings done, {len(left)} left to the other shards"))
        cands = [done[(variant, i)] for i in range(n_settings)]
        best[variant] = max(cands, key=lambda x: (x["tau"], -x["regret"]))
    return best


def rnd(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: rnd(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rnd(v) for v in x]
    return x




def main_tuned(a, rows, reg):
    """the tuned GBDTs (3 seeds, mean prediction) on every view, with CIs and per-unit predictions."""
    V = views(rows, a.version)
    best = tune(V, reg, a.out.rsplit(".", 1)[0] + "_search.jsonl", version=a.version)
    res = {"target": a.target, "labels": a.version, "selection": "dev-mean Kendall tau over 64 random settings (#29)",
           "best": best, "views": {}}
    recs, base = {}, a.out.rsplit(".", 1)[0]
    tags = ["gbdt-tuned" + ("" if v == "full" else f"-{v}") for v in best]  # the variants tuned (LLMWM_VARIANTS: attr runs full only)
    for idx, (name, (train, score, _)) in enumerate(V.items()):
        if not train or not score:
            continue
        vf = f"{base}_{name}_tuned.json"  # per view, so the views can run in shards (LLMWM_SHARD)
        if os.path.exists(vf):
            res["views"][name] = json.load(open(vf))
            for tag in tags:
                recs.setdefault(tag, {})[name] = [json.loads(l) for l in open(f"{base}_{name}_{tag}.jsonl")]
            continue
        if not mine(idx):
            continue
        v = {"train_rows": len(train), "score_units": len(score)}
        for variant, b in best.items():
            mu = np.mean([fit_predict(train, score, reg, variant, b["params"], seed, view=name) for seed in (0, 1, 2)], axis=0)
            rs = [{"node": r["node"], "parent": r["parent"], "mu": float(m), "d": r["y"], "target": comp_target(r["program"]),
                   "stratum": r.get("stratum"), "split": a.target} for r, m in zip(score, mu)]
            tag = "gbdt-tuned" + ("" if variant == "full" else f"-{variant}")
            v[tag] = summary(rs, boot=a.boot, cluster=cl(name))
            recs.setdefault(tag, {})[name] = rs
            with open(f"{base}_{name}_{tag}.jsonl", "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in rs)
        res["views"][name] = v
        json.dump(v, open(vf + ".tmp", "w"))
        os.replace(vf + ".tmp", vf)
    if SHARD:
        sys.exit(print(f"tuned shard {SHARD}: own views done"))
    res["dev_mean"] = {t: dev_mean(dev_entries({n: x[t] for n, x in res["views"].items()}, recs[t], a.version),
                                   ("kendall_tau", "top1", "regret", "effect_mae", "sibling_mae"))
                       for t in tags}
    res = rnd(res)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"best": res["best"], "dev_mean": res["dev_mean"]}, indent=1))


FRACTIONS = (0.1, 0.25, 0.5, 1.0)  # / the learning curve's nested subsets of the training parents


def subset(train, f, salt="lc"):
    """The rows of the first ceil(f x N) training runs in hash order (nested: a smaller f is a prefix; by run, so
    a subset never holds a few checkpoints of most runs)."""
    rs = sorted({run_of(r["parent"]) for r in train}, key=lambda c: int(hashlib.sha1(f"{salt}|{c}".encode()).hexdigest()[:12], 16))
    keep = set(rs[:max(1, math.ceil(f * len(rs)))])
    return [r for r in train if run_of(r["parent"]) in keep]


def curve(a, V, reg, params):
    """the tuned GBDT (full state, the setting chose) on the nested 10 / 25 / 50 / 100% subsets of every
    view's training parents, 3 seeds, scored on the view's score rows."""
    res = {"target": a.target, "labels": a.version, "params": params, "fractions": FRACTIONS, "views": {}}
    part = a.out + ".partial.jsonl"  # resumable: a CPU job can be preempted
    done, recs = {}, {}
    for x in (json.loads(l) for lp in logs(part) for l in open(lp)):
        done[(x["view"], x["f"])], recs[(x["view"], x["f"])] = x["res"], x.get("recs", [])
    for idx, (name, (train, score, _)) in enumerate(V.items()):
        if not train or not score or not (mine(idx) or all((name, str(f)) in done for f in FRACTIONS)):
            continue
        res["views"][name] = {}
        for f in FRACTIONS:
            if (name, str(f)) not in done:
                tr = subset(train, f)
                mu = np.mean([fit_predict(tr, score, reg, "full", params, seed, view=name) for seed in (0, 1, 2)], axis=0)
                rs = [{"parent": r["parent"], "mu": float(m), "d": r["y"], "target": comp_target(r["program"])} for r, m in zip(score, mu)]
                done[(name, str(f))] = {"train_parents": len({r["parent"] for r in tr}), "train_rows": len(tr), **summary(rs, boot=a.boot, cluster=cl(name))}
                recs[(name, str(f))] = rs
                with open(own(part), "a") as fh:
                    fh.write(json.dumps({"view": name, "f": str(f), "res": done[(name, str(f))], "recs": rs}, default=float) + "\n")
            res["views"][name][str(f)] = done[(name, str(f))]
            print(name, f, res["views"][name][str(f)]["train_parents"], round(res["views"][name][str(f)].get("kendall_tau", float("nan")), 3), flush=True)
    if SHARD:
        sys.exit(print(f"curve shard {SHARD}: own views done"))
    res["dev_mean"] = {str(f): dev_mean(dev_entries({n: x[str(f)] for n, x in res["views"].items()},
                                                    {n: recs[(n, str(f))] for n in res["views"]}, a.version),
                                        ("kendall_tau", "top1", "regret", "effect_mae")) for f in FRACTIONS}
    json.dump(rnd(res), open(a.out, "w"), indent=1)
    print(json.dumps(res["dev_mean"], indent=1))


OOF_Q = (0.1, 0.5, 0.9)  # the evaluation protocol (docs/evaluation_spec.md) thirteenth pass: the stacking prompt carries the 10 / 50 / 90% estimates


def oof(a, rows, reg, params, targets=("heldout_c4", "heldout_fwe", "wikitext_val", "heldout_wiki26")):
    """the stacking arm: per view and NLL target, the strongest tabular model's 10 / 50 / 90% estimates
    (the quantile GBDT, the setting with the quantile loss) for every row the predictor sees, never fitted on that
    row: training rows get out-of-fold estimates (5 folds by run hash), score and calib rows those of the model
    fitted on all training rows. One JSON line per (view, target, node) with "gbdt" = [q10, q50, q90]."""
    done_f = own(a.out) + ".done"  # resumable: blocks (target, view) already written are skipped after a preemption
    done = {b for x in glob.glob(glob.escape(a.out) + "*.done") for b in open(x).read().split()}  # every shard's blocks
    blk = -1  # block index for LLMWM_SHARD (not k: the fold loop below uses k)
    with open(own(a.out), "a") as f:
        for t in targets:
            rs = [dict(r, y=r["d_root"][t]["d"]) for r in rows if (r["d_root"].get(t) or {}).get("d") is not None]
            for name, (train, score, calib) in views(rs, a.version).items():
                blk += 1
                if f"{t}/{name}" in done or not mine(blk):
                    continue
                fold = {r["node"]: int(hashlib.sha1(f"oof|{run_of(r['parent'])}".encode()).hexdigest()[:12], 16) % 5 for r in train}
                pred = {}
                qfit = lambda tr, te: np.sort(np.stack([fit_predict(tr, te, reg, "full", dict(params, loss="quantile", quantile=q), 0, view=name)
                                                        for q in OOF_Q], axis=1), axis=1).tolist()
                for k in range(5):
                    fit = [r for r in train if fold[r["node"]] != k]
                    held = [r for r in train if fold[r["node"]] == k]
                    if fit and held:
                        pred.update(zip((r["node"] for r in held), qfit(fit, held)))
                rest = score + calib
                pred.update(zip((r["node"] for r in rest), qfit(train, rest)))
                f.writelines(json.dumps({"view": name, "target": t, "node": n, "gbdt": v}) + "\n" for n, v in pred.items())
                f.flush()
                with open(done_f, "a") as d:
                    d.write(f"{t}/{name}\n")
                print(t, name, len(train), len(rest), flush=True)


def quantile_gbdt(a, V, reg, params):
    """CRPS baseline and a headline-baseline candidate: the tuned GBDT ( setting,
    full state) with the quantile loss at the 19 QUANTILES of wm.metrics, one fit each, averaged over 3 seeds and sorted
    per unit; the 0.5 quantile is its point prediction. Per-unit files next to OUT. Resumable per view."""
    from .metrics import QUANTILES, crps_summary
    part = a.out + ".partial.jsonl"
    done = {x["view"]: x["res"] for x in (json.loads(l) for lp in logs(part) for l in open(lp))}
    for idx, (name, (train, score, _)) in enumerate(V.items()):
        if not train or not score or name in done or not mine(idx):
            continue
        q = np.sort(np.mean([np.stack([fit_predict(train, score, reg, "full", dict(params, loss="quantile", quantile=t), seed, view=name)
                                       for t in QUANTILES], axis=1) for seed in (0, 1, 2)], axis=0), axis=1)  # 3 seeds
        recs = [{"node": r["node"], "parent": r["parent"], "d": r["y"], "q": list(map(float, qq)), "mu": float(qq[QUANTILES.index(0.5)]),
                 "lo": float(qq[QUANTILES.index(0.1)]), "hi": float(qq[QUANTILES.index(0.9)]), "target": comp_target(r["program"]),
                 "stratum": r.get("stratum"), "split": a.target} for r, qq in zip(score, q)]
        with open(f"{a.out.rsplit('.', 1)[0]}_{name}_gbdt-quantile.jsonl", "w") as f:  # per unit: wm.compare, the ensemble arm
            f.writelines(json.dumps(x) + "\n" for x in recs)
        done[name] = {"crps": crps_summary(recs), **summary(recs, boot=a.boot, cluster=cl(name))}  # coverage80 / width80 per parent
        with open(own(part), "a") as f:
            f.write(json.dumps({"view": name, "res": done[name]}, default=float) + "\n")
        print(name, round(done[name]["crps"], 4), round(done[name].get("kendall_tau", float("nan")), 3), flush=True)
    if SHARD:
        sys.exit(print(f"quantile shard {SHARD}: own views done"))
    score = lambda recs: {"crps": crps_summary(recs), **summary(recs, boot=a.boot, cluster=cl("programs"))}
    recs = lambda n: [json.loads(l) for l in open(f"{a.out.rsplit('.', 1)[0]}_{n}_gbdt-quantile.jsonl")]
    ent = dev_entries(done, {n: recs(n) for n in done if dev_split(n, a.version) == "programs"}, a.version, score)
    res = {"target": a.target, "labels": a.version, "params": params, "quantiles": QUANTILES, "views": done,
           "dev": ent, "dev_mean": dev_mean(ent, ("crps", "coverage80", "width80", "kendall_tau", "effect_mae"))}
    json.dump(rnd(res), open(a.out, "w"), indent=1)
    print(json.dumps(res["dev_mean"], indent=1))


TIERS = ("same program", "same family and step kinds", "same family and last step", "same step kinds", "same last step", "any")


def near_tier(r, n, reg):
    """The tier of wm.predictor.nearest_effect a row's column comes from, given one of its nearest rows n: the first tier
    whose key the two share (a row is matched in the first tier that has a candidate)."""
    kinds = lambda x: tuple((a["op"], a.get("method") or a.get("kind")) for a in x["program"])
    fam = lambda x: reg[x["parent"]]["family"]
    keys = (lambda x: json.dumps(x["program"], sort_keys=True), lambda x: (fam(x), kinds(x)), lambda x: (fam(x), kinds(x)[-1]),
            kinds, lambda x: kinds(x)[-1])
    return next((t for t, f in enumerate(keys) if f(r) == f(n)), len(keys))


def near_stats(rs, near, src, reg):
    """For rows rs with their nearest rows (near: node -> (indices into src(node), (dsize, dstage))): the share at
    distance 0, the median log10 size and schedule-fraction distance of the others, and the share per tier."""
    d = [near[r["node"]][1] for r in rs if r["node"] in near]
    far = [x for x in d if x != (0.0, 0.0)]
    tiers = [near_tier(r, src(r["node"])[near[r["node"]][0][0]], reg) for r in rs if r["node"] in near]
    med = lambda v: float(np.median(v)) if v else None
    return {"rows": len(rs), "with_column": len(d), "share_distance_0": sum(x == (0.0, 0.0) for x in d) / max(1, len(d)),
            "median_dsize_others": med([x[0] for x in far]), "median_dstage_others": med([x[1] for x in far]),
            "tiers": {TIERS[t]: tiers.count(t) / max(1, len(tiers)) for t in range(len(TIERS)) if t in tiers}}


def near_table(a, V, reg):
    """per dev view, the near columns of the training rows as built before (only the
    row itself left out), as built now (the row's group on the fold axis left out, near_sources) and of the score rows:
    share at distance 0, median distance of the others, tier. Resumable per view (LLMWM_SHARD); the run without a shard
    writes OUT.md / .json."""
    from .predictor import nearest_effect
    part = a.near_table.rsplit(".", 1)[0] + ".partial.jsonl"
    done = {x["view"]: x["res"] for x in (json.loads(l) for lp in logs(part) for l in open(lp))}
    names = [n for n in V if dev_split(n, a.version)]
    for idx, name in enumerate(names):
        train, score, _ = V[name]
        if name in done or not mine(idx) or not train or not score:
            continue
        new, src_of = {}, {}
        for src, ix in near_sources(train, reg, name):
            nr = nearest_effect(src, [train[i] for i in ix], reg) if src else {}
            for i in ix:
                if train[i]["node"] in nr:
                    new[train[i]["node"]] = nr[train[i]["node"]]
                    src_of[train[i]["node"]] = src
        res = {"axis": near_axis(name), "train_before": near_stats(train, nearest_effect(train, train, reg), lambda n: train, reg),
               "train_now": near_stats(train, new, lambda n: src_of[n], reg),
               "score": near_stats(score, nearest_effect(train, score, reg), lambda n: train, reg)}
        done[name] = res
        with open(own(part), "a") as f:
            f.write(json.dumps({"view": name, "res": res}) + "\n")
        print(name, {k: round(res[k]["share_distance_0"], 3) for k in ("train_before", "train_now", "score")}, flush=True)
    if SHARD:
        sys.exit(print(f"near table shard {SHARD}: own views done"))
    f3 = lambda x: "-" if x is None else f"{x:.3f}"
    md = ["# #58: the near columns of training and score rows per dev view (twenty-third pass, item 1)\n",
          "Per dev view, for the training rows and the score rows: the share whose nearest rows (`wm.predictor.nearest_effect`: "
          "the training rows of the same program at the smallest distance, all ties) are at distance 0, the median distance of "
          "the others (|log10 size| and |schedule fraction|), and the share whose column comes from the first tier (the same "
          "program). *before*: a training row leaves out only itself (the columns of the pushed runs); *now*: it leaves out its "
          "own group on the view's fold axis (`wm.baselines.near_groups`), the way the fold builds the columns of its score rows. "
          "`python -m wm.baselines ROWS --version v3 --near-table OUT.md`.\n",
          "| view | axis | rows: train / score | distance 0: train before / now / score | median distance of the others (size, stage): "
          "train before / now / score | same program: train before / now / score | most frequent tier of the score rows |",
          "|---|---|---|---|---|---|---|"]
    ms = lambda x: f"{f3(x['median_dsize_others'])}, {f3(x['median_dstage_others'])}"
    top = lambda x: max(x["tiers"], key=lambda t: x["tiers"][t]) if x["tiers"] else "-"
    for name in sorted(done):
        x = done[name]
        tb, tn, sc = x["train_before"], x["train_now"], x["score"]
        md.append(f"| {name} | {x['axis']} | {tb['rows']} / {sc['rows']} | {f3(tb['share_distance_0'])} / {f3(tn['share_distance_0'])} / "
                  f"{f3(sc['share_distance_0'])} | {ms(tb)} / {ms(tn)} / {ms(sc)} | {f3(tb['tiers'].get(TIERS[0], 0))} / "
                  f"{f3(tn['tiers'].get(TIERS[0], 0))} / {f3(sc['tiers'].get(TIERS[0], 0))} | {top(sc)} |")
    mean = lambda k, s_: float(np.mean([done[n][s_][k] for n in done]))
    m0 = lambda s_: float(np.mean([done[n][s_]["tiers"].get(TIERS[0], 0) for n in done]))
    md.append(f"| **mean over the {len(done)} views** | | | {f3(mean('share_distance_0', 'train_before'))} / {f3(mean('share_distance_0', 'train_now'))} / "
              f"{f3(mean('share_distance_0', 'score'))} | | {f3(m0('train_before'))} / {f3(m0('train_now'))} / {f3(m0('score'))} | |")
    open(a.near_table, "w").write("\n".join(md) + "\n")
    json.dump(rnd({"views": done}), open(a.near_table.rsplit(".", 1)[0] + ".json", "w"), indent=1)
    print("wrote", a.near_table)


def selfcheck():
    """on synthetic rows, a training row's near column no longer sees its own group on the fold
    axis (size: no row of its size; run: a sibling run's row at distance 0 stays, as a score row of a seed fold has it;
    family: the other family), score rows take theirs from the training rows as given, and the axis of each view."""
    reg = {f"f{f}-{s}-{r}": {"family": f"f{f}", "params": 1e8 * (1 + s), "stage": "end", "stage_frac": 1.0}
           for f in (0, 1) for s in (0, 1) for r in (0, 1)}
    _RUN.update({p: p.rsplit("-", 1)[0] + "-run" + p[-1] for p in reg})
    _LIN.update({p: reg[p]["family"] for p in reg})
    prog = [{"op": "prune", "method": "wanda", "sparsity": 0.5}]
    train = [{"node": p, "parent": p, "program": prog, "y": float(i)} for i, p in enumerate(sorted(reg))]
    tr, _ = with_near(train, [], reg, "size")
    assert all(x["_near"][1] > 0 for x in tr), [x["_near"] for x in tr]  # no row of its own size: a distance
    tr, _ = with_near(train, [], reg, "seed")
    assert all(x["_near"][1:] == [0.0, 0.0] for x in tr)  # its sibling run at the same size and stage stays
    tr, _ = with_near(train, [], reg, "family")
    fam = [x for x in tr if x["node"] == "f0-0-0"][0]
    assert fam["_near"][0] == float(np.mean([r["y"] for r in train if r["parent"].startswith("f1-0")])), fam  # the other family
    _, (sc,) = with_near(train[:4], [train[4:]], reg, "programs")
    s0 = [x for x in sc if x["node"] == "f1-0-0"][0]
    assert len(sc) == 4 and s0["_near"] == [0.5, 0.0, 0.0], s0  # score rows: from the training rows as given (f0 at its size)
    assert [near_axis(v) for v in ("seed", "size-pythia", "family-olmo", "programs-3", "method-rtn", "settings-interp", "val", "stage")] == \
        ["run", "size", "family", "programs", "method", "settings", "run", "stage"]
    q = {"op": "quant", "method": "gptq", "bits": 4}
    assert near_groups({"parent": "f0-0-0", "program": prog + [q]}, "settings", reg) == {("prune", 0.5), ("quant", 4)}
    assert near_groups({"parent": "f0-0-0", "program": prog + [q]}, "method", reg) == {("prune", "wanda"), ("quant", "gptq")}
    assert near_tier({"parent": "f0-0-0", "program": prog}, {"parent": "f1-0-0", "program": prog}, reg) == 0
    assert near_tier({"parent": "f0-0-0", "program": prog}, {"parent": "f0-0-1", "program": [dict(prog[0], sparsity=0.6)]}, reg) == 1
    print("wm.baselines selfcheck ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--target", default="heldout_c4")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out")
    ap.add_argument("--tune", action="store_true", help="#29: tuned GBDTs (random search, 3 seeds) instead of the defaults")
    ap.add_argument("--curve", help="#39: learning curve of the tuned GBDT; BEST.json = the --tune output")
    ap.add_argument("--oof", help="#39: out-of-fold tuned-GBDT predictions for the stacking arm; BEST.json = the --tune output")
    ap.add_argument("--quantile", help="#39: the quantile GBDT for CRPS; BEST.json = the --tune-quantile output")
    ap.add_argument("--tune-quantile", action="store_true", help="#39 item 2: the 64 settings with the loss at quantile 0.5")
    ap.add_argument("--near-table", help="#58 (twenty-third pass): OUT.md, the near columns of training and score rows per dev view")
    a = ap.parse_args()
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    rows = [json.loads(l) for l in open(a.rows)]
    rows = [r for r in rows if usable(r) and (r["d_root"].get(a.target) or {}).get("d") is not None]
    for r in rows:
        r["y"] = r["d_root"][a.target]["d"]
    if a.near_table:
        return near_table(a, views(rows, a.version), reg)
    if a.tune:
        return main_tuned(a, rows, reg)
    if a.tune_quantile:
        q = {"loss": "quantile", "quantile": 0.5}
        best = tune(views(rows, a.version), reg, a.out.rsplit(".", 1)[0] + "_search.jsonl", variants=("full",), extra=q,
                    version=a.version)
        json.dump(rnd({"target": a.target, "labels": a.version, "selection": "dev-mean Kendall tau of the median, 64 settings (#39)",
                       "best": best}), open(a.out, "w"), indent=1)
        return print(json.dumps(best, indent=1))
    if a.curve or a.oof or a.quantile:  # with the setting chose (full state)
        params = json.load(open(a.curve or a.oof or a.quantile))["best"]["full"]["params"]
        if a.quantile:
            return quantile_gbdt(a, views(rows, a.version), reg, params)
        return curve(a, views(rows, a.version), reg, params) if a.curve else oof(a, rows, reg, params)
    res = {"target": a.target, "labels": a.version, "views": {}}
    allrecs = {}
    for name, (train, score, _) in views(rows, a.version).items():
        v = {"train_rows": len(train), "score_units": len(score), "score_parents": len({r["parent"] for r in score})}
        if train and score:
            recs = {b: [{"node": r["node"], "parent": r["parent"], "mu": x, "d": r["y"], "target": comp_target(r["program"]),
                         "stratum": r.get("stratum"), "split": a.target}
                        for r, x in zip(score, mu)] for b, mu in predict(train, score, reg).items()}
            if a.out:  # per unit, for wm.compare
                for b, rs in recs.items():
                    with open(f"{a.out.rsplit('.', 1)[0]}_{name}_{b}.jsonl", "w") as f:
                        f.writelines(json.dumps(x) + "\n" for x in rs)
            for b, rs in recs.items():
                v[b] = summary(rs, boot=a.boot, cluster=cl(name))
                if name == "val":
                    for st in ("seen", "new"):
                        v[f"{b}@{st}"] = summary([x for x, r in zip(rs, score) if r["stratum"] == st], boot=a.boot, cluster=cl(name))
            v["gbdt_vs_lookup"] = paired(recs["gbdt"], recs["lookup"])
            allrecs[name] = recs
        res["views"][name] = v
    scored = [n for n in res["views"] if dev_split(n, a.version) and "gbdt" in res["views"][n]]
    res["dev_mean"] = {"splits": scored}
    for b in ("program-mean", "program-median", "lookup", "nearest", "nearest-median32", "last-op-mean", "gbdt-none", "gbdt-probe", "gbdt"):  # +
        ent = dev_entries({n: res["views"][n][b] for n in scored}, {n: allrecs[n][b] for n in scored}, a.version)
        keys = sorted({k for x in ent.values() for k in x if not k.endswith("_ci") and k not in ("parents", "clusters")})
        res["dev_mean"][b] = dev_mean(ent, keys)
    res = rnd(res)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print(json.dumps({"dev_mean": res["dev_mean"], "views": {n: {k: v.get(k) for k in ("train_rows", "score_units", "score_parents")}
                                                                for n, v in res["views"].items()}}, indent=1))


if __name__ == "__main__":
    selfcheck() if sys.argv[1:2] == ["--selfcheck"] else main()
