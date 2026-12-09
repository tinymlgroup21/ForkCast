"""the five small-model views (splits/small_v3_views.json) scored like the dev splits, first on their single-action
units (n 486 / 58 / 279 / 779 / 54), where the stepwise and the one-shot predictor read the same input.

  python -m wm.small_v3 baselines ROWS.jsonl OUTDIR        # CPU: parent copy, program mean, lookup, quantile GBDT
  python -m wm.tabpfn_baseline export ROWS.jsonl OUTDIR/tabpfn35 --version small   # then tabpfn_fit.py --v3.5 (1 GPU)
  LLMWM_NODES=nodes_v3 python -m wm.small_v3 report ROWS.jsonl OUTDIR results/small_v3.md   # + .json, per-unit predictions
  LLMWM_NODES=nodes_v3 python -m wm.composition small ROWS.jsonl OUTDIR results/composition_small_v3.md   # every length

C4 effect (heldout_c4). Every model is fitted on the view's training rows and scored on the same units: wm.metrics.summary
(effect MAE, Kendall tau, top-1 and regret within a compression target), the 80% coverage where it has an interval, and
the replicate floor of the same units (wm.noise: the replicate's d as the prediction). Parent copy predicts no change
(d = 0). The quantile GBDT has the v3 setting (`gbdt_quantile_tune_v3.json`), 19 levels x 3 seeds as on the dev splits.
The stepwise setting (lr {1e-4, 2e-4, 4e-4} at r 16, then r 64 at the best lr; epochs 1-7) is chosen on each view's calib rows (Kendall tau, then regret), never on its score units; the
other epochs are listed apart. A view's predictor columns stay empty until its runs are evaluated.
"""
import collections
import json
import os
import sys

import numpy as np

from .baselines import fit_predict, predict
from .dataset import usable, views
from .metrics import QUANTILES, comp_target, cov_width, summary

DATA = "llmwm-data"
P = os.path.join(DATA, "predictor", "small_v3")
T = "heldout_c4"
STEP, ONE = "stepwise-v3", "masked-lr5e-6@ep5"  # the tuned stepwise runs
GRID = {f"lora16-lr{lr}@ep{e}" for lr in ("1e-4", "2e-4", "4e-4") for e in range(1, 8)}  # the lr grid, 21 settings


def grid_key(name, run_dir):
    """The setting of a tuned run directory: small-seed_stepwise-v3-lora16-lr2e-4@ep5_s0 -> lora16-lr2e-4@ep5 (28 Nov
    22:2x: cut after STEP + "-", else no key is ever in GRID and every view stays pending)."""
    return run_dir[len(name) + 1 + len(STEP) + 1:-len("_s0")]


assert {grid_key("small-seed", f"small-seed_{STEP}-lora16-lr{lr}@ep{e}_s0") for lr in ("1e-4", "2e-4", "4e-4") for e in range(1, 8)} == GRID
KEYS = ("effect_mae", "kendall_tau", "top1", "regret")


def load(rows_path):
    reg = {p["id"]: p for p in json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plan", "parents.json")))}
    rows = [json.loads(l) for l in open(rows_path)]
    rows = [r for r in rows if usable(r) and (r["d_root"].get(T) or {}).get("d") is not None]
    for r in rows:
        r["y"] = r["d_root"][T]["d"]
    return reg, views(rows, "small")


def rec(r, mu, **kw):
    return {"node": r["node"], "parent": r["parent"], "d": r["y"], "mu": float(mu), "target": comp_target(r["program"]),
            "stratum": r.get("stratum"), "depth": len(r["program"]), **kw}


def baselines(rows_path, out, only=None):
    """Resumable (a CPU job can be preempted): a view whose gbdt-quantile file exists is skipped; `only`: one view."""
    reg, V = load(rows_path)
    params = json.load(open(os.path.join(DATA, "analysis", "v3", "gbdt_quantile_tune_v3.json")))["best"]["full"]["params"]
    os.makedirs(out, exist_ok=True)
    for name, (train, score, _) in V.items():
        if (only and name != only) or os.path.exists(os.path.join(out, f"{name}_gbdt-quantile.jsonl")):
            continue
        res = {"parent-copy": [rec(r, 0.0) for r in score]}
        res.update({b: [rec(r, m) for r, m in zip(score, mu)] for b, mu in predict(train, score, reg).items()})
        q = np.sort(np.mean([np.stack([fit_predict(train, score, reg, "full", dict(params, loss="quantile", quantile=t), s)
                                       for t in QUANTILES], axis=1) for s in (0, 1, 2)], axis=0), axis=1)
        i = QUANTILES.index
        res["gbdt-quantile"] = [rec(r, qq[i(0.5)], lo=float(qq[i(0.1)]), hi=float(qq[i(0.9)])) for r, qq in zip(score, q)]
        for b, rs in res.items():  # gbdt-quantile last; each file whole or not at all (a preemption mid-write)
            with open(os.path.join(out, f"{name}_{b}.jsonl.tmp"), "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in rs)
            os.replace(os.path.join(out, f"{name}_{b}.jsonl.tmp"), os.path.join(out, f"{name}_{b}.jsonl"))
        print(name, len(train), len(score), flush=True)


def preds(path, nodes):
    """node -> record of a predictor's preds file (the C4 records), for these nodes."""
    if not os.path.exists(path):
        return None
    out = {}
    for x in map(json.loads, open(path)):
        if x["split"] == T and x["node"] in nodes:
            out[x["node"]] = {k: x[k] for k in ("node", "parent", "d", "mu", "lo", "hi", "lo_conformal", "hi_conformal",
                                                 "target", "stratum") if k in x}
    return out


def floor(nodes):
    """The replicate's d as the prediction of the original's, for the units of `nodes` on a replicate parent, data-free
    units with their own d (wm.noise.replicate_pair, the one rule of the noise floor; comment of 28 Nov)."""
    from .noise import replicate_pair
    from .sched import Plan, replicate_parents
    plan, out = Plan(), {}
    rep = replicate_parents(plan.parents)
    for n in sorted(nodes):
        ab = replicate_pair(plan, n, T, rep)
        if ab is not None:
            out[n] = {"node": n, "parent": plan.nodes[n]["parent"], "d": ab[0], "mu": ab[1], "target": comp_target(plan.nodes[n]["path"])}
    return out


def score(rs, boot=1000):
    """wm.metrics.summary with 95% CIs over runs (the statistical unit is the cluster, `splits/clusters.json`)."""
    from .clusters import load as clusters
    run = clusters("run")
    rs = list(rs)
    s = summary(rs, boot=boot, cluster=run)
    out = {k: s.get(k) for k in KEYS} | {f"{k}_ci": s.get(f"{k}_ci") for k in KEYS} | {"clusters": s.get("clusters")}
    if rs and max(collections.Counter(r["parent"] for r in rs).values()) < 2:  # no parent with 2 or more units (small-programs' single actions): pooled over units,
        import random  # its CI from resampled runs
        from .metrics import kendall_tau_b
        f = lambda x: (float(np.mean([abs(r["mu"] - r["d"]) for r in x])), kendall_tau_b([r["mu"] for r in x], [r["d"] for r in x]))
        by = {}
        for r in rs:
            by.setdefault(run[r["parent"]], []).append(r)
        rng, keys = random.Random(0), sorted(by)
        draws = [f([r for c in rng.choices(keys, k=len(keys)) for r in by[c]]) for _ in range(boot)]
        ci = lambda i: sorted(d[i] for d in draws if d[i] == d[i])
        q = lambda v: [v[int(0.025 * (len(v) - 1))], v[int(0.975 * (len(v) - 1))]] if v else None
        mae, tau = f(rs)
        out = {"effect_mae": mae, "kendall_tau": tau, "top1": None, "regret": None, "pooled": True,
               "effect_mae_ci": q(ci(0)), "kendall_tau_ci": q(ci(1)), "clusters": len(keys)}
    if rs and all("lo" in r for r in rs):  # per parent, then over parents
        out["coverage80"], out["width80"] = cov_width(rs)
    if rs and all("lo_conformal" in r for r in rs):  # the predictors: CQR on the view's calib rows (wm.predictor.evaluate)
        out["coverage80_cqr"] = cov_width([{**r, "lo": r["lo_conformal"], "hi": r["hi_conformal"]} for r in rs])[0]
    return {"n": len(rs), **out}


def models(name, units, out):
    """Every model's C4 records on these score units of a view (units: node -> row; the report: its single-action units,
    in wm.composition: every length) and the stepwise epochs: (models, score records and calib scores per
    epoch, the epoch chosen on calib or None). The stepwise arm is evaluated on single-action units only."""
    nodes = set(units)
    M = {b: {x["node"]: x for x in map(json.loads, open(os.path.join(out, f"{name}_{b}.jsonl"))) if x["node"] in nodes}
         for b in ("parent-copy", "program-mean", "lookup", "gbdt-quantile") if os.path.exists(os.path.join(out, f"{name}_{b}.jsonl"))}
    td = os.path.join(out, "tabpfn35")
    if os.path.exists(os.path.join(td, f"{name}_q.npy")):
        un = [json.loads(l)["node"] for l in open(os.path.join(td, f"{name}_units.jsonl"))]
        q, i = np.load(os.path.join(td, f"{name}_q.npy")), QUANTILES.index
        M["tabpfn35"] = {n: rec(units[n], qq[i(0.5)], lo=float(qq[i(0.1)]), hi=float(qq[i(0.9)])) for n, qq in zip(un, q) if n in nodes}
    one = preds(os.path.join(P, f"{name}_{ONE}_s0", f"preds_{name}_T1.0_n32.jsonl"), nodes)
    if one:
        M["one-shot (masked, lr 5e-6, 5 ep)"] = one
    ep, cal, best = {}, {}, None  # tuning (review of 28 Nov): every evaluated setting <tag>@ep<k> of the v3 stepwise text
    import glob
    for d in sorted(glob.glob(os.path.join(P, f"{glob.escape(name)}_{STEP}-*@ep*_s0"))):
        key = grid_key(name, os.path.basename(d))
        cf = next((f for f in (os.path.join(d, f"preds_{name}_calib_T1.0_n32.jsonl"), os.path.join(d, f"preds_{name}-calib_T1.0_n32.jsonl"))
                   if os.path.exists(f)), None)
        s_ = preds(os.path.join(d, f"preds_{name}_T1.0_n32.jsonl"), nodes)
        c_ = preds(cf, {json.loads(l)["node"] for l in open(cf)}) if cf else None
        if s_ and c_:
            ep[key], cal[key] = s_, score(list(c_.values()), boot=0)
    grid = GRID
    if grid <= set(ep):  # the lr grid evaluated (r 64 and the variants join when they exist): choose on calib (tau, then regret)
        ok = lambda x, bad: x if isinstance(x, float) and x == x else bad
        rule = lambda k: (ok(cal[k]["kendall_tau"], -9.0), -ok(cal[k]["regret"], 9.0))
        best = max(sorted(ep), key=rule)
        M[f"stepwise ({best}, chosen on calib)"] = ep[best]
        for lr in ("1e-4", "2e-4", "4e-4"):  # how much the choice moves the score, next to it
            k = max(sorted(x for x in ep if f"-lr{lr}@" in x), key=rule)
            M[f"stepwise, best epoch at lr {lr} ({k}; calib tau {cal[k]['kendall_tau']:.3f}, regret {cal[k]['regret']:.4f})"] = ep[k]
    return M, ep, cal, best


def report(rows_path, out, md_path):
    _, V = load(rows_path)
    res, md = {"target": T, "views": {}}, ["# #50: small-model views, single-action units (C4 effect, nats)\n",
                                          "Train on each view's training rows, score its single-action units; the stepwise epoch "
                                          "chosen on the view's calib rows. `results/small_v3.json` holds every per-unit prediction. CIs: 95%, 1,000 "
                                          "bootstraps over runs (`splits/clusters.json`, #41); a view with fewer than 6 runs carries "
                                          "no claim (eval_plan.md section 4), only its numbers.\n"]
    for name, (_, score_rows, _) in V.items():
        single = {r["node"]: r for r in score_rows if len(r["program"]) == 1}
        nodes = set(single)
        M, ep, cal, best = models(name, single, out)
        need = {"parent-copy", "program-mean", "lookup", "gbdt-quantile", "tabpfn35", "one-shot (masked, lr 5e-6, 5 ep)"}
        if not need <= set(M) or best is None:  # pushed per view, once every model of the view is scored (review 27 Nov)
            md += [f"## {name} (n = {len(nodes)}): pending ({', '.join(sorted(need - set(M)) + ([] if best else [f'stepwise grid ({len(ep)} of 21 settings)']))})\n"]
            continue
        fl = floor(nodes)
        rows = {b: score(list(v.values())) for b, v in M.items()}
        rows["replicate floor"] = score(list(fl.values()))
        res["views"][name] = {"n": len(nodes), "scores": rows, "stepwise_calib": cal, "stepwise_epoch": best,
                              "stepwise_other_epochs": {e: score(list(v.values())) for e, v in ep.items()},
                              "units": {b: list(v.values()) for b, v in M.items()}, "floor_units": list(fl.values())}
        md += [f"## {name} (n = {len(nodes)})\n", "| model | n (runs) | effect MAE [95% CI over runs] | Kendall tau [95% CI] | top-1 | regret | 80% coverage raw | 80% coverage calib-CQR |",
               "|---|---|---|---|---|---|---|---|"]
        f = lambda x: "-" if x is None or x != x else f"{x:.3f}"
        fc = lambda s, k: f(s[k]) + (f" [{f(s[k + '_ci'][0])}, {f(s[k + '_ci'][1])}]" if s.get(k + "_ci") else "")
        md += [f"| {b} | {s['n']} ({s.get('clusters') or '-'}) | {fc(s, 'effect_mae')} | {fc(s, 'kendall_tau')}{' (pooled)' if s.get('pooled') else ''} | "
               f"{f(s['top1'])} | {f(s['regret'])} | {f(s.get('coverage80'))} | {f(s.get('coverage80_cqr'))} |" for b, s in rows.items()]
        if any(s.get("pooled") for s in rows.values()):
            md += ["", "Pooled: no parent has two single-action score units here, so MAE and tau are over the units, not "
                       "means over parents; top-1 and regret need two programs of one parent.", ""]
        if ep:
            md += ["", f"Stepwise setting chosen on the calib rows (tau, then regret): {best}. Every setting (calib tau / calib regret / "
                       "score tau; the score column is never used for the choice): " + ", ".join(
                f"{k}: {f(cal[k]['kendall_tau'])} / {f(cal[k]['regret'])} / {f(score(list(v.values()))['kendall_tau'])}" for k, v in sorted(ep.items())), ""]
        md.append("")
    done = [v for v in res["views"]]  # summary over the complete views: Kendall tau (effect MAE)
    if done:
        ms = [m for m in res["views"][done[0]]["scores"] if all(m in res["views"][v]["scores"] for v in done)]
        f = lambda x: "-" if x is None or x != x else f"{x:.3f}"
        md[2:2] = ["## Summary: Kendall tau (effect MAE) per view, single-action units\n",
                   "| model | " + " | ".join(f"{v} (n {res['views'][v]['n']})" for v in done) + " |", "|---|" + "---|" * len(done)]
        md[5:5] = [f"| {m} | " + " | ".join(f"{f(res['views'][v]['scores'][m]['kendall_tau'])} ({f(res['views'][v]['scores'][m]['effect_mae'])})"
                                          for v in done) + " |" for m in ms] + [""]
    open(md_path, "w").write("\n".join(md) + "\n")
    json.dump(res, open(md_path.rsplit(".", 1)[0] + ".json", "w"), indent=1, default=float)
    print("wrote", md_path, {n: {b: s["kendall_tau"] for b, s in v["scores"].items()} for n, v in res["views"].items()})


def _all(d, name):
    """Every node of the calib preds file (calib rows are scored whole)."""
    f = os.path.join(d, f"preds_{name}-calib_T1.0_n32.jsonl")
    return {json.loads(l)["node"] for l in open(f)} if os.path.exists(f) else set()


if __name__ == "__main__":
    {"baselines": lambda: baselines(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None),
     "report": lambda: report(sys.argv[2], sys.argv[3], sys.argv[4])}[sys.argv[1]]()
