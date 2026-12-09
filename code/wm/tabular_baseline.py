"""CatBoost and TabPFN-3.5, next to the GBDT and TabPFN v2 baselines. Both live in
the tabular environment (env/tabular.lock.txt), so each runs in three steps, like wm.tabpfn_baseline:

  TabPFN-3.5, untuned, on the exports of TabPFN v2 (gbdt-probe features), in a directory of its own:
    python -m wm.tabpfn_baseline export ROWS.jsonl DIR [--version v2] [--target heldout_c4]      # project venv, CPU
    the tabular environment/bin/python -I wm/tabpfn_fit.py --v3.5 DIR                                # tabular venv, 1 GPU
    python -m wm.tabular_baseline score DIR OUT.json --tag tabpfn35 [--version v2] [--boot 1000]  # project venv, CPU
  CatBoost, tuned on the dev mean (wm/catboost_fit.py):
    python -m wm.tabular_baseline export ROWS.jsonl DIR [--version v2] [--target heldout_c4]     # project venv, CPU
    the tabular environment/bin/python -I wm/catboost_fit.py DIR                                     # tabular venv, CPU
    python -m wm.tabular_baseline score DIR OUT.json --tag catboost [--version v2] [--boot 1000]  # project venv, CPU

export (CatBoost): per view of wm.dataset.views, the information of wm.baselines.features with the full state (model
fields, every numeric root-state value, the six numbers of each of the 4 steps: sparsity, 2:4, bits, budget, rank, r;
program length, any prune, any quant), but the operation and the method (training kind) of each step as categorical
columns, "none" for an absent step, instead of their one-hot codes. Also the early-stopping rows (the training rows of
whole held-out runs, the rule of wm.baselines.fit_predict) and meta.json with the views of the dev splits (wm.metrics.dev_split).
score: per view, the per-unit predictions in PREFIX_{view}_{tag}.jsonl (node, parent, mu, d, target, stratum, split,
and q / lo / hi where the model gives quantiles; PREFIX defaults to DATA/analysis/<name of OUT>), wm.metrics.summary
with 95% bootstrap CIs over clusters (runs; lineages on family), CRPS from the 19 quantiles, the dev mean.
"""
import argparse
import hashlib
import json
import os

import numpy as np

from .baselines import ATTR, FRACTIONS, METHODS, OPS, features, keys_for, run_of
from .clusters import load as clusters
from .metrics import QUANTILES, comp_target, crps_summary, dev_entries, dev_mean, dev_split, summary
from .tabpfn_baseline import load

DATA = os.environ.get("LLMWM_DATA", "llmwm-data")
MODEL = ("log10_params", "stage_frac", "layers", "width", "heads", "kv_heads", "log10_vocab")  # wm.baselines.features
PARAMS = ("sparsity", "is_2:4", "bits", "budget", "rank", "r") + (("calib", "compensates", "act_aware", "group", "nonuniform")
                                                                   if ATTR else ())  # the numbers of wm.baselines.action_vec ( attributes)
STEP = len(OPS) + len(METHODS) + len(PARAMS)  # one step of wm.baselines.features: op and method one-hots, then PARAMS
TAIL = ("steps", "any_prune", "any_quant")


def cat_row(r, keys, reg):
    """wm.baselines.features(r, keys, reg) with the one-hot op and method codes of each step replaced by the op and the
    method itself: (numeric values, categorical values)."""
    x, n0 = features(r, keys, reg), len(MODEL) + len(keys)
    assert len(x) == n0 + 4 * STEP + len(TAIL), "wm.baselines.features changed its layout"
    num = x[:n0] + [v for i in range(4) for v in x[n0 + (i + 1) * STEP - len(PARAMS):n0 + (i + 1) * STEP]] + x[n0 + 4 * STEP:]
    prog = r["program"]
    cat = [str(v) for i in range(4)
           for v in ((prog[i]["op"], prog[i].get("method") or prog[i].get("kind")) if i < len(prog) else ("none", "none"))]
    return num, cat


def es_held(train):
    """The early-stopping rows of wm.baselines.fit_predict: the training rows of the first max(1, N // 10) of the N
    training runs in hash order (none if there is a single run)."""
    runs = sorted({run_of(r["parent"]) for r in train}, key=lambda c: hashlib.sha1(f"es|{c}".encode()).hexdigest())
    held = set(runs[:max(1, len(runs) // 10)]) if len(runs) > 1 else set()
    return np.array([run_of(r["parent"]) in held for r in train], bool), sorted(held)


def export(a):
    reg, vs = load(a.rows, a.target, a.version)
    os.makedirs(a.dir, exist_ok=True)
    meta = {"target": a.target, "labels": a.version, "dev": [n for n in vs if dev_split(n, a.version)], "views": {}}
    for name, (train, score, _) in vs.items():
        if not (train and score):
            continue
        sk = sorted({k for r in train for k, v in (r.get("root_state") or {}).items() if isinstance(v, (int, float))})
        keys = keys_for("full", sk)
        tr, sc = [cat_row(r, keys, reg) for r in train], [cat_row(r, keys, reg) for r in score]
        held, runs = es_held(train)
        np.savez(os.path.join(a.dir, f"{name}.npz"), y_train=np.array([r["y"] for r in train], np.float64), held=held,
                 Xn_train=np.array([n for n, _ in tr], np.float64), Xc_train=np.array([c for _, c in tr], str),
                 Xn_score=np.array([n for n, _ in sc], np.float64), Xc_score=np.array([c for _, c in sc], str))
        with open(os.path.join(a.dir, f"{name}_units.jsonl"), "w") as f:  # as wm.tabpfn_baseline export
            f.writelines(json.dumps({"node": r["node"], "parent": r["parent"], "d": r["y"], "target": comp_target(r["program"]),
                                     "stratum": r.get("stratum")}) + "\n" for r in score)
        meta["views"][name] = {"train_rows": len(train), "score_units": len(score), "held_rows": int(held.sum()), "held_runs": runs,
                               "numeric": list(MODEL) + keys + [f"s{i}_{p}" for i in range(4) for p in PARAMS] + list(TAIL),
                               "categorical": [f"s{i}_{c}" for i in range(4) for c in ("op", "method")]}
        print(name, len(train), len(score), len(meta["views"][name]["numeric"]), int(held.sum()), flush=True)
    json.dump(meta, open(os.path.join(a.dir, "meta.json"), "w"), indent=1)


def score(a):
    base = a.prefix or os.path.join(DATA, "analysis", os.path.basename(a.out).rsplit(".", 1)[0])
    cl = {"run": clusters("run"), "lineage": clusters("lineage")}
    res = {"target": a.target, "labels": a.version, "model": None, "views": {}}
    allrecs = {}
    for name in sorted(f[:-len("_units.jsonl")] for f in os.listdir(a.dir) if f.endswith("_units.jsonl")):
        units = [json.loads(l) for l in open(os.path.join(a.dir, f"{name}_units.jsonl"))]
        mu, fit = np.load(os.path.join(a.dir, f"{name}_pred.npy")), json.load(open(os.path.join(a.dir, f"{name}_fit.json")))
        assert len(mu) == len(units), name
        recs = [{**u, "mu": float(m), "split": a.target} for u, m in zip(units, mu)]
        qf = os.path.join(a.dir, f"{name}_q.npy")
        if os.path.exists(qf):  # predictive quantiles at wm.metrics.QUANTILES (TabPFN): CRPS and the raw 80% interval
            q = np.load(qf)
            assert q.shape == (len(units), len(QUANTILES)), (name, q.shape)
            for r, qq in zip(recs, q):
                r.update(q=list(map(float, qq)), lo=float(qq[QUANTILES.index(0.1)]), hi=float(qq[QUANTILES.index(0.9)]))
        with open(f"{base}_{name}_{a.tag}.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in recs)
        s = summary(recs, boot=a.boot, cluster=cl["lineage" if name.split("@")[0] == "family" else "run"])
        if "q" in recs[0]:
            s.update(crps=crps_summary(recs))  # coverage80 / width80: per parent in summary
        res["views"][name] = {"score_units": len(recs), a.tag: s, "fit": fit}
        allrecs[name] = recs
        res["model"] = res["model"] or fit.get("model")
    sf = os.path.join(a.dir, "search.json")
    if os.path.exists(sf):  # CatBoost: the dev-mean search (wm/catboost_fit.py)
        res["search"] = {k: v for k, v in json.load(open(sf)).items() if k != "settings"}
    keys = ("kendall_tau", "top1", "regret", "effect_mae", "sibling_mae", "crps", "coverage80", "width80")
    sc = lambda rs: {**summary(rs, boot=a.boot, cluster=cl["run"]), **({"crps": crps_summary(rs)} if "q" in rs[0] else {})}  # the pooled v3 programs folds; coverage and width per parent in summary
    mean = lambda ns, sfx="": dev_mean(dev_entries({n[:len(n) - len(sfx)]: res["views"][n][a.tag] for n in ns},
                                                   {n[:len(n) - len(sfx)]: allrecs[n] for n in ns}, a.version, sc), keys)
    scored = [n for n in res["views"] if "@" not in n and dev_split(n, a.version)]  # the evaluation protocol (docs/evaluation_spec.md)
    res["dev_mean"] = {"splits": scored, a.tag: mean(scored)}
    for f in FRACTIONS[:-1]:  # learning curve, when exported with --curve (wm.tabpfn_baseline)
        fs = [n for n in res["views"] if n.endswith(f"@{f}") and dev_split(n.split("@")[0], a.version)]
        if fs:
            res["dev_mean"][f"{a.tag}@{f}"] = mean(fs, f"@{f}")
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"dev_mean": res["dev_mean"], **{n: {k: v[a.tag].get(k) for k in keys} for n, v in res["views"].items()}}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("export", "score"))
    ap.add_argument("paths", nargs=2, help="export: ROWS.jsonl DIR; score: DIR OUT.json")
    ap.add_argument("--version", default="v2")
    ap.add_argument("--target", default="heldout_c4")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--tag", choices=("tabpfn35", "catboost"), help="score: the model, in file names and keys")
    ap.add_argument("--prefix", help="score: per-unit files PREFIX_<view>_<tag>.jsonl (default DATA/analysis/<OUT name>)")
    a = ap.parse_args()
    if a.cmd == "export":
        a.rows, a.dir = a.paths
        export(a)
    else:
        a.dir, a.out = a.paths
        assert a.tag, "score needs --tag"
        score(a)
