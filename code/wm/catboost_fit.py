"""step 2 of wm/tabular_baseline.py: CatBoost on every view of `wm.tabular_baseline export`, tuned like the
GBDT. Runs in the tabular environment (catboost 1.2.10) with -I; from the project it imports wm.metrics only (pure Python),
through an explicit sys.path entry.

  the tabular environment/bin/python -I wm/catboost_fit.py DIR

Features: the operation and the method of each of the 4 steps are categorical (CatBoost's ordered target statistics,
or one-hot up to one_hot_max_size values); model fields, the full root state and the step parameters are numeric.
Search (as wm.baselines.tune): N_SETTINGS random settings (random.Random(39), `sample`) of depth, learning rate,
l2_leaf_reg, random_strength, subsample (MVS, the CPU default bootstrap), rsm and one_hot_max_size; each fitted with
seed 0 on the training rows of every dev split in meta.json (wm.baselines.DEV) and scored on its score rows with
wm.metrics.summary; chosen by the dev-mean Kendall tau, the lower dev-mean regret breaking ties. Iterations (as
wm.baselines.fit_predict): early stopping on the export's held-out runs (every 10th training run in hash order), RMSE,
at most ITER_MAX trees, patience PATIENCE; then a refit on every training row with the best number of trees. Then the
chosen setting with seeds 0, 1, 2 on every view (val included), mean prediction: {view}_pred.npy, {view}_fit.json.
Resumable (a CPU job can be preempted): each (setting, dev split) result is appended to DIR/search.jsonl
and each view's prediction is written when it is done; a restart skips both.
"""
import json
import os
import random
import sys
import time

import catboost
import numpy as np
from catboost import CatBoostRegressor, Pool

sys.path.append(".")
from wm.metrics import dev_entries, dev_mean, dev_split, summary  # noqa: E402  (pure Python)

N_SETTINGS, ITER_MAX, PATIENCE, SEEDS = 64, 5000, 50, (0, 1, 2)  # 64 as the plan says (32 before 28 Nov; the first 32 unchanged)
# LLMWM_SHARD=k/n (v3, as wm.baselines): settings i % n == k, then views; each shard its own search log
SHARD = tuple(map(int, os.environ["LLMWM_SHARD"].split("/"))) if os.environ.get("LLMWM_SHARD") else None
mine = lambda i: SHARD is None or i % SHARD[1] == SHARD[0]
THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
MODEL = f"CatBoost {catboost.__version__} regressor (RMSE), tuned on the dev mean (#39 item 4)"
RESOLVED = ("boosting_type", "bootstrap_type", "grow_policy", "border_count", "max_ctr_complexity", "nan_mode",
            "leaf_estimation_method", "leaf_estimation_iterations")


def sample(rng):
    return {"depth": rng.choice([4, 5, 6, 7, 8, 10]), "learning_rate": round(10 ** rng.uniform(-2, -0.5), 5),
            "l2_leaf_reg": round(10 ** rng.uniform(-1, 1.5), 4), "random_strength": rng.choice([0.1, 0.5, 1.0, 2.0, 5.0]),
            "subsample": rng.choice([0.5, 0.66, 0.8, 1.0]), "rsm": round(rng.uniform(0.3, 1.0), 3),
            "one_hot_max_size": rng.choice([2, 4, 10])}


def space():
    rng = random.Random(39)
    return [sample(rng) for _ in range(N_SETTINGS)]


def pools(z):
    """Training rows without / with the held-out runs, all training rows, score rows. Categorical columns first."""
    nc = z["Xc_train"].shape[1]
    mk = lambda c, n, y=None: Pool(np.concatenate([c.astype(object), n.astype(object)], axis=1), label=y, cat_features=list(range(nc)))
    h, y = z["held"], z["y_train"]
    return {"fit": mk(z["Xc_train"][~h], z["Xn_train"][~h], y[~h]), "val": mk(z["Xc_train"][h], z["Xn_train"][h], y[h]) if h.any() else None,
            "all": mk(z["Xc_train"], z["Xn_train"], y), "score": mk(z["Xc_score"], z["Xn_score"]), "rows": len(y), "held": int(h.sum())}


def fit_predict(P, params, seed):
    """Early stopping on the held-out runs (best iteration), then a refit on every training row with that many trees."""
    kw = dict(loss_function="RMSE", bootstrap_type="MVS", random_seed=seed, thread_count=THREADS, verbose=False,
              allow_writing_files=False, **params)
    n = ITER_MAX
    if P["val"] is not None:
        es = CatBoostRegressor(iterations=ITER_MAX, od_type="Iter", od_wait=PATIENCE, use_best_model=True, **kw)
        n = es.fit(P["fit"], eval_set=P["val"]).get_best_iteration() + 1
    m = CatBoostRegressor(iterations=n, **kw).fit(P["all"])
    return m.predict(P["score"]), n, m


def read_log(log):
    """(setting, view) -> record; a last line cut by a preemption is skipped (and terminated before the next append)."""
    done = {}
    if os.path.exists(log):
        for l in open(log):
            try:
                x = json.loads(l)
            except json.JSONDecodeError:
                continue
            done[(x["i"], x["view"])] = x
        if open(log).read()[-1:] not in ("", "\n"):
            open(log, "a").write("\n")
    return done


def tune(d, dev, V, U, version="v2"):
    log = os.path.join(d, "search.jsonl" + (f".shard{SHARD[0]}of{SHARD[1]}" if SHARD else ""))
    done = {k: x for f in sorted(os.listdir(d)) if f.startswith("search.jsonl") for k, x in read_log(os.path.join(d, f)).items()}
    settings = space()
    for i, params in enumerate(settings):
        for v in dev:
            if not mine(i):  # another shard's setting
                continue
            if (i, v) in done:
                assert done[(i, v)]["params"] == params, f"{log}: setting {i} differs from the search space"
                continue
            t0 = time.time()
            mu, n, _ = fit_predict(V[v], params, 0)
            s = summary([{"parent": u["parent"], "mu": float(m), "d": u["d"], "target": u["target"]} for u, m in zip(U[v], mu)])
            rec = {"i": i, "view": v, "params": params, "iterations": n, "seconds": round(time.time() - t0, 1),
                   **{k: s.get(k, float("nan")) for k in ("kendall_tau", "regret", "top1", "effect_mae")}}
            if version == "v3" and dev_split(v, version) == "programs":  # pooled with the other folds
                rec["mu"] = [float(m) for m in mu]
            with open(log, "a") as f:
                f.write(json.dumps(rec) + "\n")
            done[(i, v)] = rec
            print(i, v, n, rec["seconds"], round(rec["kendall_tau"], 4), flush=True)
    if any((i, v) not in done for i in range(len(settings)) for v in dev):  # only with LLMWM_SHARD
        return None, None

    def dev_scores(i):  # the dev mean of the evaluation protocol (docs/evaluation_spec.md) (v3: family folds averaged, programs folds pooled)
        recs = {v: [{"parent": u["parent"], "mu": m, "d": u["d"], "target": u["target"]} for u, m in zip(U[v], done[(i, v)]["mu"])]
                for v in dev if "mu" in done[(i, v)]}
        return dev_mean(dev_entries({v: done[(i, v)] for v in dev}, recs, version), ("kendall_tau", "regret"))
    per = [{"i": i, "params": p, "tau": (sc := dev_scores(i))["kendall_tau"], "regret": sc["regret"],
            "iterations": {v: done[(i, v)]["iterations"] for v in dev}} for i, p in enumerate(settings)]
    return max(per, key=lambda x: (x["tau"], -x["regret"])), per


def final(d, V, best):
    for k, (v, P) in enumerate(V.items()):
        fit_f = os.path.join(d, f"{v}_fit.json")
        if os.path.exists(fit_f) and json.load(open(fit_f)).get("params") == best["params"] or not mine(k):
            continue
        t0, mus, ns = time.time(), [], []
        for seed in SEEDS:
            mu, n, m = fit_predict(P, best["params"], seed)
            mus.append(mu)
            ns.append(n)
        np.save(os.path.join(d, f"{v}_pred.tmp.npy"), np.mean(mus, axis=0))
        os.replace(os.path.join(d, f"{v}_pred.tmp.npy"), os.path.join(d, f"{v}_pred.npy"))
        allp = m.get_all_params()
        info = {"model": MODEL, "params": best["params"], "seeds": list(SEEDS), "iterations": ns, "train_rows": P["rows"],
                "held_rows": P["held"], "resolved": {k: allp.get(k) for k in RESOLVED}, "threads": THREADS,
                "seconds": round(time.time() - t0, 1)}
        json.dump(info, open(fit_f + ".tmp", "w"))
        os.replace(fit_f + ".tmp", fit_f)
        print(v, info, flush=True)


def main(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    V = {v: pools(np.load(os.path.join(d, f"{v}.npz"))) for v in sorted(meta["views"])}
    U = {v: [json.loads(l) for l in open(os.path.join(d, f"{v}_units.jsonl"))] for v in V}
    dev = [v for v in meta["dev"] if v in V]
    best, per = tune(d, dev, V, U, meta.get("labels", "v2"))
    if best is None:
        return print(f"shard {SHARD}: own settings done, the others still run")
    json.dump({"rule": f"dev-mean Kendall tau over {N_SETTINGS} random settings, ties by dev-mean regret (#39 item 4)",
               "dev": dev, "iter_max": ITER_MAX, "patience": PATIENCE, "best": best, "settings": per},
              open(os.path.join(d, f"search.json.tmp{os.getpid()}"), "w"), indent=1)
    os.replace(os.path.join(d, f"search.json.tmp{os.getpid()}"), os.path.join(d, "search.json"))  # shards write it too
    print("best", json.dumps(best), flush=True)
    final(d, V, best)


if __name__ == "__main__":
    main(sys.argv[1])
