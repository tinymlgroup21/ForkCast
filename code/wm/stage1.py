"""Stage-1 test scoring: on every test split and stratum of stage 1, the headline
method against the headline baseline (both fixed in section 9b before this runs), CIs over clusters, sign-flip p, Holm.

  python -m wm.stage1 METHOD BASELINE OUT.md [--tabular NAME] [--tabular-only NAME]    # light; also writes OUT.json
  python -m wm.stage1 --selfcheck   # the ceilings of section 5 and the stage-1 baseline list, on a temporary row file

METHOD: a predictor arm (masked, resid, lawprompt, stack) or "ensemble" (the masked predictor and the median of the
strongest tabular model, --tabular); BASELINE: a model name of wm.report_v3 (a baseline or "tabular-only mean: ...").
Predictor: the val view's checkpoints evaluated on each test view's score file, DATA/predictor/v3_stage1/
<split>_<arm>_s<seed>/, the mean over the seeds; baselines: the test views of the v3 runs in
LLMWM_ANALYSIS (LLMWM_STAGE1=1). LLMWM_STAGE1=dry scores the dry-test views (val units standing) instead, which
tests this code without any test label.
  entries   test_A (all; its `new` stratum carries the claim about unseen programs), test_B, test_C `en` (family-transfer
            claim; also on its strict part without `shares` families) and `xl` (no claim), test_E, test_F on training
            parents and on the other parents
  per entry both models' scores with CIs, the paired difference of each primary metric (Kendall tau, regret; 95% CI over
            runs, lineages on test_C, 2,000 resamples; two-sided sign-flip p on cluster sums), no claim below 6 clusters
  claims    Holm over every (entry, primary metric) that carries a claim; better / worse only if the CI excludes 0 and
            the Holm p < 0.05; a stratum where the two metrics point opposite ways is marked mixed
  checks    a method with a tabular part also against the best tabular-only ensemble (--tabular-only); on test_C the
            strong-mask predictor against the headline baseline; every other baseline's scores per entry
            (STAGE1_BASE; one without predictions stops the run)
  ceiling   section 5: each entry against the replicate ceiling of the visible pairs, test_G against its own pairs
            (d_replicate in the row file of LLMWM_ROWS; twenty-third pass)
"""
import json
import os
import random
import statistics as st
import sys
from collections import defaultdict

import numpy as np

from .clusters import load as clusters
from .metrics import MIN_CLUSTERS, QUANTILES, comp_target, conformal, cov_width, crps_quantiles, dev_split, holm, paired, signflip, summary, widen
from .report_v3 import BASE, REPO, TABULAR, VIEWS, baseline, median, merge, tab_mix
from .report_v3 import pred as dev_pred

# the baselines stage 1 scores. The two item-3 columns
# (near:*) are dev-table variants with no stage-1 step; every name here must have predictions, else the run stops.
STAGE1_BASE = tuple(b for b in BASE if not b.startswith("near:"))

DATA = os.environ.get("LLMWM_DATA", "llmwm-data")
P1 = os.environ.get("LLMWM_PRED", os.path.join(DATA, "predictor", "v3_stage1"))
DRY = os.environ.get("LLMWM_STAGE1") == "dry"
SPLIT = "heldout_c4"
PRIMARY = ("kendall_tau", "regret")  # section 3; higher tau and lower regret are better
KEYS = ("kendall_tau", "regret", "top1", "effect_mae", "sibling_mae")
REG = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
UNITS = [json.loads(l) for f in ("units.jsonl", "units_new_programs.jsonl") if os.path.exists(os.path.join(REPO, "splits", f))
         for l in open(os.path.join(REPO, "splits", f))]  # test_G's registry file next to units.jsonl
HAS_TRAIN = {u["parent"] for u in UNITS if u["split"] == "train"}
PROG_METHODS = {u["unit"]: {a.get("method") for a in u["program"]} for u in UNITS}  # test_F per method


def pred(split, arm):
    """Per unit the merge over the seeds that predicted it (wm.report_v3.merge: mu / lo / hi and the head's quantiles
    averaged), every seed's samples (CRPS); a run below the gate is read; no unit is dropped because one seed did
    not parse it ( comment). the calib-CQR interval is calibrated after merging, on the seeds' merged
    predictions of the view's calib rows (preds_<view>_calib_*.jsonl); without them for every seed it is left out."""
    runs, cals = [], []
    for s in (0, 1, 2):
        for tag in ("", "_FAILED"):
            f = os.path.join(P1, f"{split}_{arm}_s{s}", f"preds_{split}{tag}_T1.0_n32.jsonl")
            if os.path.exists(f):
                runs.append({r["node"]: r for r in map(json.loads, open(f)) if r["split"] == SPLIT})
                c = f.replace("_T1.0_n32.jsonl", "_calib_T1.0_n32.jsonl")
                cals.append({r["node"]: r for r in map(json.loads, open(c)) if r["split"] == SPLIT} if os.path.exists(c) else None)
                break
    out = {n: {**merge([r[n] for r in runs if n in r]), "samples": [x for r in runs if n in r for x in r[n].get("samples", [])],
               "seeds": sum(n in r for r in runs)} for n in sorted(set().union(*runs))} if runs else {}
    if runs and all(c is not None for c in cals):
        cal = [merge([c[n] for c in cals if n in c]) for n in sorted(set().union(*cals))]
        q = conformal(cal) if cal else None
        for r in out.values():
            if q is not None:
                r["lo_conformal"], r["hi_conformal"] = r["lo"] - q, r["hi"] + q
    return out, len(runs)


def complete(R, ref):
    """comment, "no dropped units": every labelled unit of an entry (ref: the units a baseline predicts, i.e. all of
    them) is scored by every model; a unit a model has no prediction for gets the mean of that model's mu on the same
    parent's other units (interval of zero width), and is counted."""
    by = defaultdict(list)
    for r in R.values():
        by[r["parent"]].append(r["mu"])
    out, n = dict(R), 0
    for k, u in ref.items():
        if k not in out and by.get(u["parent"]):
            m = st.mean(by[u["parent"]])
            out[k] = {**u, "mu": m, "lo": m, "hi": m, "fallback": True}
            n += 1
    return out, n


def model(name, split, tabular=None):
    """The model's per-unit predictions on a test view, completed to every labelled unit (complete)."""
    if name == "ensemble":
        A, B = pred(split, "masked")[0], baseline(split, tabular)
        R = {n: {**A[n], "mu": (A[n]["mu"] + median(B[n])) / 2} for n in sorted(set(A) & set(B))}
    elif name in ARMS_P:
        R = pred(split, name)[0]
    elif name.startswith("tabular-only mean: "):
        R = tab_mix(split, tuple(name.split(": ", 1)[1].split(" + ")))
    else:
        R = baseline(split, name)
    ref = baseline(split, REF)
    R, n = complete(R, ref) if ref else (R, 0)
    FALLBACK[(name, split)] = n
    return R


REF = "tuned:gbdt-tuned"  # the reference unit set of a test view: a baseline predicts every labelled unit
FALLBACK = {}  # (model, view) -> units completed by `complete`


def entries():
    """(entry, test view, claims, cluster kind, unit filter) of stage 1."""
    en = lambda r: REG[r["parent"]].get("test_c_stratum") == "en"
    if DRY:
        return [("dry-test_A", "dry-test_A", True, "run", None), ("dry-test_A@new", "dry-test_A", True, "run", lambda r: r.get("stratum") == "new"),
                ("dry-test_B", "dry-test_B", True, "run", None)]
    return robustness([("test_A", "test_A", True, "run", None), ("test_A@new", "test_A", True, "run", lambda r: r.get("stratum") == "new"),
            ("test_G", "test_G", True, "run", None),  # the designed unseen programs, in the Holm family
            ("test_B", "test_B", True, "run", None),
            ("test_C@en", "test_C", True, "lineage", en),
            ("test_C@en-strict", "test_C", True, "lineage", lambda r: en(r) and not REG[r["parent"]].get("shares")),
            ("test_C@dom", "test_C", False, "lineage", lambda r: REG[r["parent"]].get("test_c_stratum") == "dom"),  # no claim
            ("test_C@xl", "test_C", False, "lineage", lambda r: REG[r["parent"]].get("test_c_stratum") == "xl"),
            ("test_E", "test_E", True, "run", None),
            ("test_F@training-parents", "test_F", True, "run", lambda r: r["parent"] in HAS_TRAIN),
            ("test_F@other-parents", "test_F", True, "run", lambda r: r["parent"] not in HAS_TRAIN)])


RB = "@no-retrained-prefix"


def robustness(E):
    """every claim entry holding units on a re-trained prefix (wm.dataset.prefix_rebuilt) is repeated
    without them, a robustness line with no claim of its own."""
    from .dataset import DATA, prefix_rebuilt
    rows = os.environ.get("LLMWM_ROWS")  # the row file's prefix_rebuilt, fixed when the rows were built (the
    if rows and os.path.exists(rows):    # live tree changed between the rehearsal's two runs: a prefix was rebuilt)
        rt = {r["node"] for r in map(json.loads, open(rows)) if "train" in (r.get("prefix_rebuilt") or [])}
    else:
        rt = {u["unit"] for u in UNITS if u["split"].startswith("test")
              and "train" in prefix_rebuilt(u["parent"], u["path"], os.path.join(DATA, "nodes_v3"))}
    return E + [(e + RB, v, False, cl, lambda r, f=f: r["node"] not in rt and (f is None or f(r)))
                for e, v, c, cl, f in E if c and any(u["unit"] in rt and u["split"] == v for u in UNITS)]


# section 6: the dev split of each entry's axis, whose interval errors calibrate it (a view, a dev split, or val's units
# on training parents); the dry entries use other splits than their own units
AXIS = {"test_A": ("val", lambda r: r["parent"] in HAS_TRAIN), "test_A@new": ("programs", None), "test_G": ("programs", None), "test_B": ("seed", None),
        "test_C@en": ("family", None), "test_C@en-strict": ("family", None), "test_C@dom": ("family", None), "test_C@xl": ("family", None),
        "test_E": ("settings", None), "test_F@training-parents": ("method", None), "test_F@other-parents": ("method", None),
        "dry-test_A": ("seed", None), "dry-test_A@new": ("programs", None), "dry-test_B": ("stage", None)}


def axis_recs(arm, axis):
    """The arm's dev predictions (3-seed means, wm.report_v3) on every view of the axis' dev split."""
    split, keep = AXIS[axis.replace(RB, "")]
    vs = [v for v in VIEWS if v == split or dev_split(v, "v3") == split or (split == "settings" and v.startswith("settings-"))]
    tag = os.environ.get("LLMWM_DEV_TAG", "")  # the dev runs of the selected setting, <arm>-lr<lr>@ep<k>
    out = [r for v in vs for r in dev_pred(v, arm + tag).values() if keep is None or keep(r)]
    if not out:  # never an empty axis-calibrated column without a message
        raise FileNotFoundError(f"no dev predictions of {arm}{tag} on the {split} views under LLMWM_PRED_DEV")
    return out


def intervals(rs, cal):
    """80% coverage and mean width: raw, calib-CQR (the eval's conformal fields) and axis-calibrated (CQR margin of the
    axis' dev predictions), each over the entry's units."""
    out = {"raw": cov_width(rs)}  # per parent, then over parents
    if all("lo_conformal" in r for r in rs):
        out["calib"] = cov_width([{**r, "lo": r["lo_conformal"], "hi": r["hi_conformal"]} for r in rs])
    if cal:
        out["axis"] = cov_width(widen(rs, conformal(cal)))
    return out


def crps_of(name, view):
    """Per unit CRPS from the common 19 quantile levels (section 3): a predictor arm's pooled samples, or a quantile
    baseline's predicted quantiles (gbdt-quantile, tabpfn35)."""
    R = pred(view, name)[0] if name in ARMS_P else baseline(view, name)
    q = lambda r: r["q"] if r.get("q") else np.quantile(r["samples"], QUANTILES).tolist()  # the head arms have their 19 levels
    return {n: (r, crps_quantiles(q(r), r["d"])) for n, r in R.items() if r.get("q") or r.get("samples")}


def crps_compare(A, B, keep, cl, boot=2000):
    """Paired CRPS a - b (lower is better): per parent the mean over common units, the mean over parents, 95% CI
    resampling clusters, sign-flip p on cluster sums (section 4's rule, as a secondary result)."""
    by = defaultdict(list)
    for n in sorted(set(A) & set(B)):  # sorted before resampling
        if keep is None or keep(A[n][0]):
            by[A[n][0]["parent"]].append(A[n][1] - B[n][1])
    per = {p: st.mean(v) for p, v in by.items()}
    if not per:
        return None
    cs = defaultdict(list)
    for p, v in per.items():
        cs[cl[p]].append(v)
    keys, rng = sorted(cs), random.Random(0)
    draws = sorted(st.mean([v for k in rng.choices(keys, k=len(keys)) for v in cs[k]]) for _ in range(boot))
    return {"diff": st.mean(per.values()), "ci": [draws[int(0.025 * (boot - 1))], draws[int(0.975 * (boot - 1))]],
            "p_signflip": signflip([sum(v) for v in cs.values()]), "parents": len(per), "clusters": len(keys),
            "claim": len(keys) >= MIN_CLUSTERS}


ARMS_P = ("masked", "unmasked", "probe", "none", "strong", "resid", "lawprompt", "stack", "resid-tab", "head", "head-resid-tab")


def compare(A, B, keep, cl):
    common = sorted(n for n in set(A) & set(B) if keep is None or keep(A[n]))
    a, b = [A[n] for n in common], [B[n] for n in common]
    return len(common), (paired(a, b, boot=2000, cluster=cl) if common else None)


def ceilings(rows=None):
    """Section 5: the replicate ceiling of every entry.
    - "visible": the visible replicate pairs (results/noise_v3.json).
    - "test_G": test_G's own, from its replicate pairs (twenty-third pass). mu = the replicate's d, d = the unit's,
      over the test_G units of the stage's row file (LLMWM_ROWS) that carry d_replicate. The unsealed build writes it;
      in the rehearsal it is synthetic. None without such rows."""
    nf = os.path.join(REPO, "results", "noise_v3.json")
    out = {"visible": json.load(open(nf))["targets"][SPLIT]["metric_floor"] if os.path.exists(nf) else None, "test_G": None}
    rows = rows or os.environ.get("LLMWM_ROWS")
    if rows and os.path.exists(rows):
        g = {u["unit"] for u in UNITS if u["split"] == "test_G"}
        recs = [{"parent": r["parent"], "d": r["d_root"][SPLIT]["d"], "mu": r["d_replicate"][SPLIT]["d"], "target": comp_target(r["program"])}
                for r in map(json.loads, open(rows)) if r["node"] in g and (r.get("d_replicate") or {}).get(SPLIT)
                and (r["d_root"].get(SPLIT) or {}).get("d") is not None]
        out["test_G"] = summary(sorted(recs, key=lambda r: (r["parent"], r["target"], r["d"])), boot=1000) if recs else None
    return out


def entry_ceiling(view, ce):
    """The ceiling an entry is read against: test_G's own for the test_G view (stops when it is missing outside the dry
    run), the visible pairs' otherwise."""
    if view == "test_G":
        if ce["test_G"] is None:
            raise SystemExit("stage 1: test_G has no replicate pairs in the row file (d_replicate): build the rows again")
        return ce["test_G"]
    return ce["visible"]


def ceiling_overlaps(base_scores, k, ceil):
    """Section 5: no claim on a primary metric of an entry where the 95% CI of the entry's replicate
    ceiling (`entry_ceiling`) overlaps the headline baseline's."""
    c = (ceil or {}).get(f"{k}_ci")
    b = base_scores.get(f"{k}_ci")
    return bool(c and b and c[0] <= b[1] and b[0] <= c[1])


def verdict(k, x, p_holm, claims):
    if not claims or x is None or not x.get("ci") or p_holm is None:
        return "no claim"
    good = (lambda d: d > 0) if k == "kendall_tau" else (lambda d: d < 0)
    if p_holm < 0.05 and all(good(c) for c in x["ci"]):
        return "better"
    if p_holm < 0.05 and all(not good(c) and c != 0 for c in x["ci"]):
        return "worse"
    return "not distinguishable"


def main(method, base, out, tabular=None, tabular_only=None):
    CL = {"run": clusters("run"), "lineage": clusters("lineage")}
    res = {"method": method, "baseline": base, "tabular": tabular, "tabular_only": tabular_only, "dry": DRY, "entries": {}}
    tests = [("main", method, base)]
    if method in ("stack", "ensemble") and tabular_only:  # section 4: the gain must not come from the tabular part alone
        tests.append(("vs tabular-only", method, tabular_only))
    tests.append(("strong mask (#35)", "strong", base))
    pv, CE = {}, ceilings()
    for e, view, claims, ck, keep in entries():
        M, B = model(method, view, tabular), model(base, view)
        if not M or not B:  # a registered entry without predictions is a failure, never a smaller Holm family
            raise SystemExit(f"stage 1: entry {e} (view {view}) has no predictions of {method if not M else base}")
        cl, ceil = CL[ck], entry_ceiling(view, CE)
        x = {"view": view, "claims": claims, "cluster": ck, "scores": {}, "tests": {}, "ceiling": "test_G" if view == "test_G" else "visible"}
        for name in [method, base] + [b for b in STAGE1_BASE if b != base]:
            R = model(name, view, tabular)
            if not R:  # a registered baseline without predictions fails like the method and the baseline
                raise SystemExit(f"stage 1: entry {e} (view {view}) has no predictions of the registered baseline {name}")
            rs = [r for r in R.values() if keep is None or keep(r)]
            if rs:
                x["scores"][name] = summary(rs, boot=2000, cluster=cl)
        x["seeds"] = pred(view, method if method != "ensemble" else "masked")[1]
        for t, a, b in tests:
            if t.startswith("strong") and view != ("dry-test_A" if DRY else "test_C"):
                continue
            n, r = compare(model(a, view, tabular), model(b, view, tabular), keep, cl)
            if r:
                x["tests"][t] = {"units": n, **r, "claim": claims and r["clusters"] >= MIN_CLUSTERS,
                                 "no_claim_ceiling": [k for k in PRIMARY if ceiling_overlaps(x["scores"].get(base, {}), k, ceil)]}
                if x["tests"][t]["claim"]:
                    for k in PRIMARY:
                        if r.get(k, {}).get("p_signflip") is not None and k not in x["tests"][t]["no_claim_ceiling"]:
                            pv[(t, e, k)] = r[k]["p_signflip"]
        res["entries"][e] = x
    for t, _, _ in tests:  # Holm per stage and per comparison: the family is every (entry, primary metric) with a claim
        adj = holm({(e, k): p for (tt, e, k), p in pv.items() if tt == t})
        for e, x in res["entries"].items():
            r = x["tests"].get(t)
            if r:
                r["verdict"] = {k: verdict(k, r.get(k), adj.get((e, k)), r["claim"] and k not in r["no_claim_ceiling"]) for k in PRIMARY}
                r["p_holm"] = {k: adj.get((e, k)) for k in PRIMARY}
                v = set(r["verdict"].values())
                r["mixed"] = {"better", "worse"} <= v
    md = [f"# Stage 1{' (dry run: val units stand in)' if DRY else ''}: {method} vs {base} (C4; eval_plan.md sections 3-4)\n",
          "| comparison | entry | units | clusters | tau diff [95% CI] p / Holm p | regret diff [95% CI] p / Holm p | verdict |",
          "|---|---|---|---|---|---|---|"]
    for t, _, _ in tests:
        for e, x in res["entries"].items():
            r = x["tests"].get(t)
            if not r:
                continue
            cell = lambda k: (f"{r[k]['diff']:+.3f} [{r[k]['ci'][0]:+.3f}, {r[k]['ci'][1]:+.3f}] p={r[k]['p_signflip']:.3f} / "
                              f"{r['p_holm'][k]:.3f}" if r.get(k, {}).get("ci") and r["p_holm"][k] is not None else
                              f"{r[k]['diff']:+.3f}" if k in r else "-")
            vd = "mixed" if r["mixed"] else ", ".join(f"{k}: {v}" for k, v in r["verdict"].items())
            md.append(f"| {t} | {e} | {r['units']} | {r['clusters']}{'' if r['claim'] else ' (no claim)'} | {cell('kendall_tau')} | "
                      f"{cell('regret')} | {vd} |")
    md += ["", "Scores per entry (95% CI over clusters):", "", "| entry | model | " + " | ".join(KEYS) + " |", "|---|---|" + "---|" * len(KEYS)]
    for e, x in res["entries"].items():
        for name, s in x["scores"].items():
            md.append(f"| {e} | {name} | " + " | ".join(
                f"{s[k]:.3f} [{s[k + '_ci'][0]:.3f}, {s[k + '_ci'][1]:.3f}]" if k + "_ci" in s else (f"{s[k]:.3f}" if k in s else "-")
                for k in KEYS) + " |")
    # test_F per unseen method (the entries above score all of a parent's test_F units together): effect MAE
    # and the mean bias mu - d, for the method and the headline baseline
    md += ["", "test_F per method (effect MAE / mean bias mu - d, nats; #47 item 3):", "", "| entry | method | units | "
           + f"{method} | {base} |", "|---|---|---|---|---|"]
    for e, view, claims, ck, keep in entries():
        if view != "test_F":
            continue
        M, Bm = model(method, view, tabular), model(base, view)
        for meth in ("awq", "hqq", "nf4", "ria"):
            ns = [n for n in set(M) & set(Bm) if (keep is None or keep(M[n])) and meth in M[n].get("program_methods", PROG_METHODS.get(n, ()))]
            if ns:
                def pp(X, fn):  # per parent, then over parents, each parent once (section 3)
                    by = defaultdict(list)
                    for n in ns:
                        by[X[n]["parent"]].append(fn(X[n]))
                    return st.mean(st.mean(v) for v in by.values())
                f = lambda X: f"{pp(X, lambda r: abs(r['mu'] - r['d'])):.3f} / {pp(X, lambda r: r['mu'] - r['d']):+.3f}"
                res["entries"][e].setdefault("per_method", {})[meth] = {"units": len(ns), method: f(M), base: f(Bm)}
                md.append(f"| {e} | {meth} | {len(ns)} | {f(M)} | {f(Bm)} |")
    # section 5: the replicate ceiling of each entry (the visible pairs' from wm.noise; test_G its own, 23rd pass)
    if CE["visible"] or CE["test_G"]:
        fc = lambda c: f"tau {c['kendall_tau']:.3f}, regret {c['regret']:.4f}" if c else "-"
        res["ceilings"] = CE
        md += ["", f"Noise ceiling (replicates; visible nodes: {fc(CE['visible'])}; test_G's own pairs: {fc(CE['test_G'])}) and "
               "the share of the baseline-to-ceiling gap the method closes, each entry against its own ceiling (section 5):", "",
               "| entry | ceiling | tau share | regret share |", "|---|---|---|---|"]
        for e, x in res["entries"].items():
            ceil = CE[x["ceiling"]]
            if not ceil:
                continue
            a, b = x["scores"].get(method, {}), x["scores"].get(base, {})
            share = lambda k: ((a[k] - b[k]) / (ceil[k] - b[k]) if k in a and k in b and ceil[k] != b[k] else None)
            x["gap_closed"] = {k: share(k) for k in PRIMARY}
            md.append(f"| {e} | {x['ceiling']} | " + " | ".join("-" if x["gap_closed"][k] is None else f"{x['gap_closed'][k]:+.2f}" for k in PRIMARY) + " |")
    arm = "masked" if method == "ensemble" else method
    if arm in ARMS_P:  # section 3, uncertainty: CRPS of the predictor against the quantile baselines, its own Holm family
        pc = {}
        for e, view, claims, ck, keep in entries():
            A = crps_of(arm, view)
            for other in ("gbdt-quantile", "tabpfn35"):
                r = crps_compare(A, crps_of(other, view), keep, CL[ck]) if A else None
                if r:
                    r["claim"] = r["claim"] and claims
                    res["entries"].setdefault(e, {}).setdefault("crps", {})[other] = r
                    if r["claim"]:
                        pc[(e, other)] = r["p_signflip"]
        adj = holm(pc)
        md += ["", f"CRPS of the {arm} predictor minus each quantile baseline (lower is better; section 3, secondary):", "",
               "| entry | vs | parents | clusters | diff [95% CI] p / Holm p | verdict |", "|---|---|---|---|---|---|"]
        for e, x in res["entries"].items():
            for other, r in x.get("crps", {}).items():
                hp = adj.get((e, other))
                ok = r["claim"] and hp is not None and hp < 0.05
                v = ("better" if ok and r["ci"][1] < 0 else "worse" if ok and r["ci"][0] > 0 else
                     "not distinguishable" if r["claim"] else "no claim")
                r["p_holm"], r["verdict"] = hp, v
                md.append(f"| {e} | {other} | {r['parents']} | {r['clusters']} | {r['diff']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] "
                          f"p={r['p_signflip']:.3f} / {'-' if hp is None else f'{hp:.3f}'} | {v} |")
    if arm in ARMS_P:  # section 6 (the ensemble: its predictor's intervals)
        md += ["", f"80% intervals of the {arm} predictor (coverage / mean width in nats; section 6):", "",
               "| entry | axis | raw | calib-CQR | axis-calibrated |", "|---|---|---|---|---|"]
        for e, view, claims, ck, keep in entries():
            rs = [r for r in pred(view, arm)[0].values() if (keep is None or keep(r)) and "lo" in r]
            if rs:
                iv = intervals(rs, axis_recs(arm, e))
                res["entries"].setdefault(e, {})["intervals"] = iv
                f = lambda k: f"{iv[k][0]:.3f} / {iv[k][1]:.3f}" if k in iv else "-"
                md.append(f"| {e} | {AXIS[e.replace(RB, '')][0]} | {f('raw')} | {f('calib')} | {f('axis')} |")
    res["fallback_units"] = {f"{m} @ {v}": n for (m, v), n in FALLBACK.items() if n}  # comment: none dropped, these completed
    md += ["", "Units without a prediction of a model, completed with that model's parent mean (#41 comment: no unit dropped): "
           + (json.dumps(res["fallback_units"]) if res["fallback_units"] else "none")]
    open(out, "w").write("\n".join(md) + "\n")
    json.dump(res, open(out.rsplit(".", 1)[0] + ".json", "w"), indent=1, default=str)
    print(f"wrote {out}")


def selfcheck():
    """the stage-1 baselines leave out the near:* columns only; test_G is read against the
    ceiling of its own replicate pairs from the row file, the other entries against the visible pairs; a test_G
    without pairs stops the run."""
    import tempfile
    assert all(not b.startswith("near:") for b in STAGE1_BASE) and len(STAGE1_BASE) == len(BASE) - 2, STAGE1_BASE
    g = [u for u in UNITS if u["split"] == "test_G"][:40]  # registry records only (a few parents, 12 programs each)
    assert g, "no test_G unit in the registry"
    rng = random.Random(0)
    with tempfile.TemporaryDirectory() as t:
        f = os.path.join(t, "rows.jsonl")
        with open(f, "w") as fo:
            for u in g:  # made-up effects: replicate = unit + small noise (no label is read)
                d = rng.random()
                fo.write(json.dumps({"node": u["unit"], "parent": u["parent"], "program": u["program"],
                                     "d_root": {SPLIT: {"d": d}}, "d_replicate": {SPLIT: {"d": d + 0.001 * rng.random()}}}) + "\n")
        ce = ceilings(f)
        assert ce["test_G"] is not None and ce["test_G"]["kendall_tau"] > 0.9, ce["test_G"]
        assert entry_ceiling("test_G", ce) is ce["test_G"] and entry_ceiling("test_A", ce) is ce["visible"]
        open(f, "w").close()
        try:
            entry_ceiling("test_G", ceilings(f))
            raise AssertionError("test_G without replicate pairs must stop the run")
        except SystemExit:
            pass
    assert ceiling_overlaps({"kendall_tau_ci": [0.5, 0.7]}, "kendall_tau", {"kendall_tau_ci": [0.6, 0.9]})
    assert not ceiling_overlaps({"kendall_tau_ci": [0.5, 0.7]}, "kendall_tau", {"kendall_tau_ci": [0.8, 0.9]})
    print("stage1 self-check passed")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--selfcheck"]:
        sys.exit(selfcheck())
    kw = {k: a[a.index(f"--{k.replace('_', '-')}") + 1] for k in ("tabular", "tabular_only") if f"--{k.replace('_', '-')}" in a}
    main(*[x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))][:3], **kw)
