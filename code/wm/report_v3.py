"""v3 dev scores and the section 9b candidates.

  python -m wm.report_v3 OUT.md        # also writes OUT.json

Predictor runs: DATA/predictor/v3/<view>_<arm>_s<seed>/; baselines: DATA/analysis/v3. Every dev mean is
the one of the evaluation protocol (docs/evaluation_spec.md) (wm.metrics.dev_entries): family the mean over its lineage folds, programs its five
folds pooled; size-pythia, val and calib are not in it. C4 throughout.
  1. dev mean and per dev split Kendall tau of every predictor arm (mean over the seeds run), baseline, tabular-only
     ensemble and the ensemble arm
  2. the section 9b candidates: headline baseline (best dev-mean tau, ties by regret, tabular-only ensembles included),
     the strongest tabular model (whose median the ensemble arm uses), the best predictor method
  3. paired on every dev split, the method candidates and the strong mask against the headline baseline: 95% CI
     over training runs (family: over lineages, one per fold, each counting once), sign-flip p, no claim below 6
     clusters; dev results are previews, claims are made on test splits only
  4. the parse / EOS rates of every predictor run
"""
import itertools
import json
import math
import os
import random
import statistics as st
import sys

from .clusters import load as clusters
from .metrics import DEV_V3, MIN_CLUSTERS, QUANTILES, dev_entries, dev_mean, dev_split, paired, per_parent, signflip, summary

DATA = os.environ.get("LLMWM_DATA", "llmwm-data")
AN = os.environ.get("LLMWM_ANALYSIS", os.path.join(DATA, "analysis", "v3"))
P = os.environ.get("LLMWM_PRED_DEV", os.path.join(DATA, "predictor", "v3"))  # not wm.stage1's LLMWM_PRED
REPO = "."
DEV = json.load(open(os.path.join(REPO, "splits", "dev_v3.json")))
VIEWS = ["val"] + [v for v in DEV if v != "calib"]
ARMS = ("masked", "unmasked", "probe", "none", "strong", "resid", "lawprompt", "stack", "resid-tab", "head", "head-resid-tab",
        "icl")  # icl: the base LLM with its 32 nearest training rows in context, no fine-tuning
# + the saved-epoch runs: <arm>@ep<k>, selected on the dev mean like every setting
ARMS += tuple(sorted({d.rsplit("_s", 1)[0].split("_")[-1] for d in (os.listdir(P) if os.path.isdir(P) else []) if "@ep" in d}))
METHODS = ("masked", "resid", "lawprompt", "stack", "resid-tab", "head", "head-resid-tab", "ensemble")  # section 2 /
BASE = ("lookup", "program-mean", "last-op-mean", "program-median", "nearest", "nearest-median32",
        "gbdt", "gbdt-probe", "gbdt-none", "tuned:gbdt-tuned",
        "tuned:gbdt-tuned-probe", "tuned:gbdt-tuned-none", "gbdt-quantile", "catboost", "tabpfn35", "law", "law-clamp",
        # the same models with the methods' numeric attributes (analysis/v3/attr)
        "attr:tuned:gbdt-tuned", "attr:gbdt-quantile", "attr:catboost", "attr:tabpfn35",
        "near:gbdt-quantile", "near:tabpfn35")  # + the nearest training row's effect and distance
TABULAR_MODELS = ("gbdt", "gbdt-probe", "gbdt-none", "tuned:gbdt-tuned", "tuned:gbdt-tuned-probe", "tuned:gbdt-tuned-none",
                  "gbdt-quantile", "catboost", "tabpfn35", "attr:tuned:gbdt-tuned", "attr:gbdt-quantile", "attr:catboost", "attr:tabpfn35")
TABULAR = ("gbdt-quantile", "tuned:gbdt-tuned", "tabpfn35")  # section 2: the tabular-only ensembles' members
KEYS = ("kendall_tau", "top1", "regret", "effect_mae", "sibling_mae")
SPLIT = "heldout_c4"
RUN = clusters("run")


def run_files(view, arm, seed):
    """(preds, eval, gate_failed) of a run, or None."""
    d = os.path.join(P, f"{view}_{arm}_s{seed}")
    for tag, failed in (("", False), ("_FAILED", True)):
        pf, ef = (os.path.join(d, f"{k}_{view}{tag}_T1.0_n32.{x}") for k, x in (("preds", "jsonl"), ("eval", "json")))
        if os.path.exists(pf):
            return pf, ef, failed
    return None


def merge(rs):
    """One unit's record over the seeds that predicted it: mu / lo / hi and the head's quantiles averaged; the
    calib-CQR fields of one seed are dropped (the interval is calibrated after merging, wm.stage1)."""
    out = {k: v for k, v in rs[0].items() if k not in ("lo_conformal", "hi_conformal")}
    out.update({k: st.mean(r[k] for r in rs) for k in ("mu", "lo", "hi") if k in rs[0]})
    if all("q" in r for r in rs):
        out["q"] = [st.mean(x) for x in zip(*(r["q"] for r in rs))]
    return out


def pred(view, arm):
    """The predictor arm on a view: per unit the merge of the seeds that predicted it (section 2: 3 seeds; fewer while
    they run, as the table says; comment: a unit is not dropped because one seed missed it). Sorted by node id."""
    runs = []
    for s in (0, 1, 2):
        f = run_files(view, arm, s)
        if f:
            runs.append({r["node"]: r for r in map(json.loads, open(f[0])) if r["split"] == SPLIT})
    return {n: merge([r[n] for r in runs if n in r]) for n in sorted(set().union(*runs))} if runs else {}


def gate_failed(arm):
    """the dev views where a run of this arm is below the gate; such a setting is not eligible."""
    return sorted(f"{v}_s{s}" for v in VIEWS if dev_split(v, "v3") for s in (0, 1, 2) if (f := run_files(v, arm, s)) and f[2])


def seeds(view, arm):
    return sum(run_files(view, arm, s) is not None for s in (0, 1, 2))


def baseline(view, name):
    an = AN
    if name.startswith(("attr:", "near:")):  # / the attribute / nearest-row runs, one directory down
        an, name = os.path.join(AN, {"attr": "attr", "near": "near58"}[name[:4]]), name[5:]  # near58: the mean over tied rows
    t = name[6:] if name.startswith("tuned:") else name
    f = os.path.join(an, f"baselines_tuned_v3_{view}_{t}.jsonl" if name.startswith("tuned:") else
                     f"gbdt_quantile_v3_{view}_gbdt-quantile.jsonl" if name == "gbdt-quantile" else
                     f"{name}_v3_{view}_{name}.jsonl" if name in ("tabpfn35", "catboost") else
                     f"laws_v3_{view}_{name}.jsonl" if name.startswith("law") else f"baselines_v3_{view}_{name}.jsonl")
    return {r["node"]: r for r in map(json.loads, open(f))} if os.path.exists(f) else {}


def tab_mix(view, names):
    B = [baseline(view, n) for n in names]
    common = set.intersection(*(set(b) for b in B)) if all(B) else set()
    return {n: {**B[0][n], "mu": st.mean(b[n]["mu"] for b in B)} for n in sorted(common)}


MASKED = "masked"  # the masked arm at the selected setting (main sets it)


def median(r):
    """A tabular model's median: the 0.5 quantile where it stores quantiles (TabPFN-3.5, the quantile GBDT), else mu
    (TabPFN's mu is its mean)."""
    return r["q"][QUANTILES.index(0.5)] if "q" in r else r["mu"]


def mix(view, other):
    """The ensemble arm: per unit the mean of the masked predictor and the strongest tabular model's median."""
    A, B = pred(view, MASKED), baseline(view, other)
    return {n: {**A[n], "mu": (A[n]["mu"] + median(B[n])) / 2} for n in sorted(set(A) & set(B))}


def dev_of(get):
    """Per view the summary of get(view), the dev entries and the dev mean."""
    recs = {v: [x[n] for n in sorted(x)] for v in VIEWS for x in (get(v),)}  # sorted by node id
    sums = {v: summary(r) for v, r in recs.items() if r}
    ent = dev_entries({v: s for v, s in sums.items() if dev_split(v, "v3")}, recs, "v3")
    return sums, ent, dev_mean(ent, KEYS) if set(ent) == set(DEV_V3) else {}  # a dev mean only over all eight splits


def fold_mean_by_run(pairs, boot=2000, seed=0):
    """method: the mean over the folds of each fold's paired difference (per parent, then over parents); 95% CI by
    resampling training runs jointly across the folds (a run appears in several folds), sign-flip p on run sums."""
    per = []  # per fold: {parent: {key: diff}}
    for a, b in pairs:
        pa, pb = per_parent(a), per_parent(b)
        # a non-finite difference (a constant prediction's tau) is dropped, not carried into p; sorted parents
        per.append({p: {k: x for k in KEYS if k in pa[p] and k in pb[p] and math.isfinite(x := pa[p][k] - pb[p][k])}
                    for p in sorted(set(pa) & set(pb), key=str)})
    per = [f for f in per if f]
    if not per:
        return None
    runs = sorted({RUN[p] for f in per for p in f})
    rng, out = random.Random(seed), {"folds": len(per), "clusters": len(runs), "claim": len(runs) >= MIN_CLUSTERS,
                                     "units": sum(len(a) for a, _ in pairs)}
    fm = lambda f, k, w: (sum(w.get(RUN[p], 0) * d[k] for p, d in f.items() if k in d) / s if (s := sum(w.get(RUN[p], 0) for p, d in f.items() if k in d)) else None)
    for k in KEYS:
        point = [fm(f, k, {r: 1 for r in runs}) for f in per]
        point = [x for x in point if x is not None]
        if not point:
            continue
        draws = []
        for _ in range(boot):
            w = {}
            for r in rng.choices(runs, k=len(runs)):
                w[r] = w.get(r, 0) + 1
            xs = [x for x in (fm(f, k, w) for f in per) if x is not None]
            if xs:
                draws.append(st.mean(xs))
        draws.sort()
        sums = {}
        for f in per:  # each run's share of the reported mean: sum over folds of its parents' d / (folds x parents in the fold)
            nf = sum(k in d for d in f.values())
            for p, d in f.items():
                if k in d:
                    sums[RUN[p]] = sums.get(RUN[p], 0.0) + d[k] / (len(per) * nf)
        out[k] = {"diff": st.mean(point), "ci": [draws[int(0.025 * (len(draws) - 1))], draws[int(0.975 * (len(draws) - 1))]],
                  "p_signflip": signflip([sums[r] for r in sorted(sums)])}  # the sampled sign flips by run id, not set order
    return out


def compare(A, B, boot=2000):
    """{dev split: paired result} of A(view) - B(view) on the units both score."""
    out = {}
    for g in DEV_V3:
        vs = [v for v in VIEWS if dev_split(v, "v3") == g]
        pairs = []
        for v in vs:
            a, b = A(v), B(v)
            c = sorted(set(a) & set(b))
            pairs.append(([a[n] for n in c], [b[n] for n in c]))
        if g == "method":  # five leave-one-method-out folds, each method once; CIs over runs (jointly)
            r = fold_mean_by_run(pairs, boot)
            if r:
                out[g] = r
            continue
        if g == "family":  # one lineage per fold, each counting once: fold means, bootstrap and sign-flip over folds
            folds = [paired(a, b, boot=0, cluster=RUN) for a, b in pairs if a]
            if not folds:
                continue
            rng, r = random.Random(0), {"folds": len(folds), "clusters": len(folds), "claim": len(folds) >= MIN_CLUSTERS,
                                        "units": sum(len(a) for a, _ in pairs)}
            for k in KEYS:
                xs = [f[k]["diff"] for f in folds if k in f and not math.isnan(f[k]["diff"])]
                if xs:
                    m = sorted(st.mean(rng.choices(xs, k=len(xs))) for _ in range(boot))
                    r[k] = {"diff": st.mean(xs), "ci": [m[int(0.025 * (boot - 1))], m[int(0.975 * (boot - 1))]],
                            "p_signflip": signflip(xs)}
            out[g] = r
        else:  # programs: the five folds pooled; the other splits are one view each
            a = [x for p in pairs for x in p[0]]
            b = [x for p in pairs for x in p[1]]
            if a:
                out[g] = {"units": len(a), **paired(a, b, boot=boot, cluster=RUN)}
    return out


def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def main(out):
    models = {f"predictor {a}": (lambda a: lambda v: pred(v, a))(a) for a in ARMS}
    models.update({b: (lambda b: lambda v: baseline(v, b))(b) for b in BASE})
    mixes = [c for k in (2, 3) for c in itertools.combinations(TABULAR, k)]
    models.update({"tabular-only mean: " + " + ".join(c): (lambda c: lambda v: tab_mix(v, c))(c) for c in mixes})
    res = {"labels": "v3", "split": SPLIT, "views": VIEWS, "dev": {}, "per_view": {}, "seeds": {}, "rates": {}}
    for name, get in models.items():
        sums, ent, dm = dev_of(get)
        if sums:
            res["per_view"][name], res["dev"][name] = sums, {"entries": ent, "mean": dm}
    tab = {m: res["dev"][m]["mean"] for m in TABULAR_MODELS if res["dev"].get(m, {}).get("mean")}
    ok = lambda x: x if isinstance(x, (int, float)) and not math.isnan(x) else -math.inf  # NaN (e.g. constant predictions) ranks last
    best = lambda cands: max(cands, key=lambda m: (ok(cands[m].get("kendall_tau")), ok(-cands[m].get("regret", math.inf)))) if cands else None
    strongest = best(tab)
    res["gate_failed"] = {a: g for a in ARMS if (g := gate_failed(a))}  # listed, marked, not eligible
    grid = {a: res["dev"][f"predictor {a}"]["mean"] for a in ARMS if a.startswith("masked-") and "@ep" in a
            and res["dev"].get(f"predictor {a}", {}).get("mean") and a not in res["gate_failed"]}  # masked-lr<lr>@ep<k>, seed 0
    bs = best(grid)  # every other arm runs at this setting: <arm>-lr<lr>@ep<k>; the head also with -hlr<head lr>
    lr_, ep_ = bs[len("masked"):].split("@") if bs else ("", "")
    arm_of = {"masked": bs or "masked"}
    for m in set(METHODS + ARMS) - {"masked", "ensemble"}:
        c = {a: res["dev"][f"predictor {a}"]["mean"] for a in ARMS if (a == f"{m}{lr_}@{ep_}" or (a.startswith(f"{m}{lr_}-hlr")
             and a.endswith(f"@{ep_}"))) and res["dev"].get(f"predictor {a}", {}).get("mean") and a not in res["gate_failed"]}
        if c:
            arm_of[m] = best(c)  # the head: its own learning rate chosen on the dev mean
    global MASKED
    MASKED = arm_of["masked"]
    if strongest:
        sums, ent, dm = dev_of(lambda v: mix(v, strongest))
        if sums:
            res["per_view"]["ensemble"], res["dev"]["ensemble"] = sums, {"entries": ent, "mean": dm}
    cand_base = {m: res["dev"][m]["mean"] for m in list(BASE) + [m for m in res["dev"] if m.startswith("tabular-only")]
                 if res["dev"].get(m, {}).get("mean")}
    method_name = lambda m: "ensemble" if m == "ensemble" else f"predictor {arm_of.get(m, m)}"
    cand_meth = {m: res["dev"][method_name(m)]["mean"] for m in METHODS if res["dev"].get(method_name(m), {}).get("mean")}
    res["9b"] = {"best_setting": bs, "headline_baseline": best(cand_base), "strongest_tabular_model": strongest, "best_method": best(cand_meth),
                 "best_tabular_only": best({m: v for m, v in cand_base.items() if m.startswith("tabular-only")}), "arm_of": arm_of}
    res["seeds"] = {a: {v: seeds(v, a) for v in VIEWS if seeds(v, a)} for a in ARMS}
    for a in ARMS:
        for v in VIEWS:
            for s in (0, 1, 2):
                f = run_files(v, a, s)
                if f and os.path.exists(f[1]):
                    rt = json.load(open(f[1])).get("rates", {})
                    res["rates"][f"{v}_{a}_s{s}"] = {"gate_failed": f[2], **{t: {k: x[k] for k in ("parse_units", "parse_samples",
                                                     "eos_samples") if k in x} for t, x in rt.items()}}
    md = ["# v3 dev scores (C4; dev mean of eval_plan.md section 2; predictor = Qwen3.5-9B)\n",
          "## 1. Dev mean and Kendall tau per dev split\n",
          "| model | seeds | " + " | ".join(KEYS) + " | " + " | ".join(DEV_V3) + " |", "|---|---|" + "---|" * (len(KEYS) + len(DEV_V3))]
    for name, d in res["dev"].items():
        a = name.split(" ", 1)[1] if name.startswith("predictor ") else None
        ns = sorted(set(res["seeds"].get(a, {}).values())) if a else []
        mark = " (gate failed: not eligible)" if a in res["gate_failed"] else ""
        md.append(f"| {name}{mark} | {'/'.join(map(str, ns)) if ns else '-'} | " + " | ".join(fmt(d["mean"].get(k)) for k in KEYS) + " | "
                  + " | ".join(fmt(d["entries"].get(g, {}).get("kendall_tau")) for g in DEV_V3) + " |")
    nf = os.path.join(REPO, "results", "noise_v3.json")
    if os.path.exists(nf):  # what a predictor that knew the labels up to measurement noise would score (all replicates)
        fl = json.load(open(nf))["targets"][SPLIT]["metric_floor"] or {}
        md.append("| noise floor (v3 replicates, all visible endpoints) | - | " + " | ".join(fmt(fl.get(k)) for k in KEYS) + " |"
                  + " - |" * len(DEV_V3))
    md += ["", "## 2. Section 9b candidates (from the dev means above)\n"] + [f"- {k}: {v}" for k, v in res["9b"].items()]
    bm, bt = res["9b"]["best_method"], res["9b"]["best_tabular_only"]
    if bm and bt:  # per axis, the best LLM arm against the best tabular-only ensemble, next to the ceiling
        A = (lambda v: mix(v, strongest)) if bm == "ensemble" else (lambda v: pred(v, arm_of.get(bm, bm)))
        r = compare(A, models[bt])
        fl = (json.load(open(nf))["targets"][SPLIT]["metric_floor"] or {}) if os.path.exists(nf) else {}
        md += ["", f"## Per axis (#46 item 5): best LLM arm `{bm}` vs best tabular-only `{bt}`; ceiling = the replicates' "
               "floor over all visible endpoints; diff = LLM - tabular, 95% CI over runs (family: lineages)\n",
               "| axis | tau LLM | tau tabular | tau ceiling | effect MAE LLM | effect MAE tabular | tau diff | effect MAE diff |",
               "|---|---|---|---|---|---|---|---|"]
        c = lambda x, k: (f"{x[k]['diff']:+.3f} [{x[k]['ci'][0]:+.3f}, {x[k]['ci'][1]:+.3f}] p={x[k]['p_signflip']:.3f}"
                          if x and k in x and x[k].get("ci") and x[k].get("p_signflip") is not None else "-")
        res["per_axis"] = {}
        for g in DEV_V3:
            a_, b_ = res["dev"][method_name(bm)]["entries"].get(g, {}), res["dev"][bt]["entries"].get(g, {})
            res["per_axis"][g] = {"llm": a_, "tabular": b_, "paired": r.get(g)}
            md.append(f"| {g} | {fmt(a_.get('kendall_tau'))} | {fmt(b_.get('kendall_tau'))} | {fmt(fl.get('kendall_tau'))} | "
                      f"{fmt(a_.get('effect_mae'))} | {fmt(b_.get('effect_mae'))} | {c(r.get(g), 'kendall_tau')} | {c(r.get(g), 'effect_mae')} |")
    # / every method at the selected setting (the head at its own LR), the in-context base LLM and the
    # tabular references, Kendall tau per dev axis and the dev mean
    rows_ = [(m, method_name(m)) for m in METHODS] + [("in-context base LLM (#31)", "predictor icl")] + \
        [(b, b) for b in ("tabpfn35", "gbdt-quantile", "catboost", "tuned:gbdt-tuned") + ((res["9b"]["best_tabular_only"],) if res["9b"]["best_tabular_only"] else ())] + \
        [("GBDT without state (#58 item 4)", "tuned:gbdt-tuned-none"), ("GBDT + probe", "tuned:gbdt-tuned-probe"),
         ("lookup", "lookup"), ("nearest lookup (#58)", "nearest"), ("nearest, median of 32 (#58)", "nearest-median32"),
         ("program mean", "program-mean"), ("program median (#58)", "program-median")]
    rows_ = [(lab, k) for lab, k in rows_ if res["dev"].get(k, {}).get("entries")]
    if rows_:
        for key, title in (("kendall_tau", "Kendall tau"), ("effect_mae", "effect MAE")):
            md += ["", f"## Per axis, every method and baseline ({title}; dev mean tau and effect MAE in the last column)\n",
                   "| model | arm | " + " | ".join(DEV_V3) + " | dev mean tau (effect MAE) |", "|---|---|" + "---|" * (len(DEV_V3) + 1)]
            for lab, k in rows_:
                e, dm = res["dev"][k]["entries"], res["dev"][k].get("mean") or {}
                md.append(f"| {lab} | {k.replace('predictor ', '')} | " + " | ".join(fmt(e.get(g, {}).get(key)) for g in DEV_V3)
                          + f" | {fmt(dm.get('kendall_tau'))} ({fmt(dm.get('effect_mae'))}) |")
        if res["dev"].get("nearest", {}).get("entries"):  # every arm against the nearest lookup, cluster = run
            md += ["", "## Paired against the nearest lookup (#58); diff = model - nearest, 95% CI over runs (family: lineages), sign-flip p\n",
                   "| model | axis | units | clusters | tau diff | effect MAE diff |", "|---|---|---|---|---|---|"]
            cell = lambda x, k: (f"{x[k]['diff']:+.3f} [{x[k]['ci'][0]:+.3f}, {x[k]['ci'][1]:+.3f}] p={x[k]['p_signflip']:.3f}"
                                 if k in x and x[k].get("ci") and x[k].get("p_signflip") is not None else "-")
            res["vs_nearest"] = {}
            for lab, k in rows_:
                if k == "nearest":
                    continue
                A = (lambda v: mix(v, strongest)) if k == "ensemble" else models[k] if k in models else None
                if A is None:
                    continue
                r = compare(A, models["nearest"])
                res["vs_nearest"][lab] = r
                for g, x in r.items():
                    md.append(f"| {lab} | {g} | {x['units']} | {x['clusters']}{'' if x['claim'] else ' (no claim)'} | "
                              f"{cell(x, 'kendall_tau')} | {cell(x, 'effect_mae')} |")
    hb = res["9b"]["headline_baseline"]
    if hb:
        md += ["", f"## 3. Paired on the dev splits against the headline baseline ({hb}); diff = first - second\n",
               "| comparison | dev split | units | clusters | " + " | ".join(KEYS) + " |", "|---|---|---|---|" + "---|" * len(KEYS)]
        res["paired"] = {}
        B = models[hb] if hb in models else None
        others = [m for m in METHODS if m in cand_meth] + ["strong", "icl"]
        best_tab = res["9b"]["best_tabular_only"]
        for m in others + ([f"vs best tabular-only: {res['9b']['best_method']}"] if best_tab and res["9b"]["best_method"] in ("stack", "ensemble") else []):
            if m.startswith("vs best tabular-only"):
                bm = res["9b"]["best_method"]
                A, Bx, title = (lambda v: mix(v, strongest)) if bm == "ensemble" else (lambda v: pred(v, arm_of.get(bm, bm))), models[best_tab], f"{bm} vs {best_tab}"
            else:
                A, Bx, title = (lambda v: mix(v, strongest)) if m == "ensemble" else (lambda m: lambda v: pred(v, arm_of.get(m, m)))(m), B, f"{m} vs {hb}"
            r = compare(A, Bx)
            res["paired"][title] = r
            for g, x in r.items():
                cell = lambda k: (f"{x[k]['diff']:+.3f} [{x[k]['ci'][0]:+.3f}, {x[k]['ci'][1]:+.3f}] p={x[k]['p_signflip']:.3f}"
                                  if k in x and x[k].get("ci") and x[k].get("p_signflip") is not None else "-")
                md.append(f"| {title} | {g} | {x['units']} | {x['clusters']}{'' if x['claim'] else ' (no claim)'} | "
                          + " | ".join(cell(k) for k in KEYS) + " |")
    md += ["", "## 4. #38 rates (minimum over the runs of an arm; gate 0.99 on parse_units, parse_samples, eos_samples per asked target)\n",
           "| arm | runs | below the gate | heldout_c4 parse_samples | accloss parse_samples | accloss eos_samples |", "|---|---|---|---|---|---|"]
    for a in ARMS:
        rs = {k: v for k, v in res["rates"].items() if f"_{a}_s" in k}
        if rs:
            lo = lambda t, k: min((x[t][k] for x in rs.values() if t in x and k in x[t]), default=None)
            md.append(f"| {a} | {len(rs)} | {sum(x['gate_failed'] for x in rs.values())} | {fmt(lo(SPLIT, 'parse_samples'))} | "
                      f"{fmt(lo('accloss', 'parse_samples'))} | {fmt(lo('accloss', 'eos_samples'))} |")
    open(out, "w").write("\n".join(md) + "\n")
    json.dump(res, open(out.rsplit(".", 1)[0] + ".json", "w"), indent=1, default=float)
    print(f"wrote {out}", json.dumps(res["9b"]))


if __name__ == "__main__":
    main(sys.argv[1])
