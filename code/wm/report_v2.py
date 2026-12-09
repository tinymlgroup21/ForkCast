"""the evaluation protocol (docs/evaluation_spec.md) step 4: the v2 scores in one place (light: reads eval / prediction files only).

  python -m wm.report_v2 OUT.md        # also writes OUT.json

Predictor runs: DATA/predictor/v2/<view>_<prompt>_s<seed>/; baselines: DATA/analysis/baselines_v2*.
  1. per view and prompt: mean +- SD over the 3 seeds of every score (C4)
  2. the 3-seed predictor (mean of the seeds' medians) vs GBDT and vs lookup, paired over the same units
  3. masked vs unmasked and the state ablation full / probe / none, paired
  4. 80% coverage: raw, conformal on calib, and calibrated per test axis (cross-fitted on the view's own parents)
  5. other targets of the headline predictor; val per stratum; the noise floor of the replicates
"""
import hashlib
import json
import os
import statistics as st
import sys
from collections import defaultdict

from .clusters import load as clusters
from .metrics import conformal, cov_width, paired, summary, widen

DATA = os.environ.get("LLMWM_DATA", "llmwm-data")
AN = os.environ.get("LLMWM_ANALYSIS", os.path.join(DATA, "analysis"))  # reruns: analysis/v2_39b
REPO = "."
P = os.path.join(DATA, "predictor", "v2")
VIEWS = ("val", "seed", "stage", "size", "family", "programs")
DEV = ("seed", "stage", "size", "family", "programs")
PROMPTS = ("prompt_masked", "prompt", "prompt_masked_probe", "prompt_masked_none")
KEYS = ("kendall_tau", "top1", "regret", "effect_mae", "sibling_mae")
SPLIT = "heldout_c4"


def preds(view, prompt, seed, split=SPLIT):
    f = os.path.join(P, f"{view}_{prompt}_s{seed}", f"preds_{view}_T1.0_n32.jsonl")
    return {r["node"]: r for r in map(json.loads, open(f)) if r["split"] == split} if os.path.exists(f) else {}


def ensemble(view, prompt, split=SPLIT):
    """Mean of the 3 seeds' medians and interval ends, over the units every seed scored."""
    runs = [preds(view, prompt, s, split) for s in (0, 1, 2)]
    runs = [r for r in runs if r]
    common = set.intersection(*(set(r) for r in runs)) if runs else set()
    # the calib-CQR interval of one seed is not the three-seed interval; v2 kept no calib predictions, so
    # with more than one seed the column is left out rather than recalibrated
    drop = ("lo_conformal", "hi_conformal") if len(runs) > 1 else ()
    return {n: {**{k: v for k, v in runs[0][n].items() if k not in drop}, **{k: st.mean(r[n][k] for r in runs) for k in ("mu", "lo", "hi")}}
            for n in sorted(common)}


def mix(view, prompt="prompt_masked", other="gbdt-quantile"):  # the evaluation protocol (docs/evaluation_spec.md) 13th pass: the strongest tabular model
    """ensemble arm: per unit the mean of the 3-seed predictor and the tuned GBDT (the predictor's interval moved by
    the same shift), over the units both scored."""
    A, B = ensemble(view, prompt), baseline(view, other)
    return {n: {**A[n], "mu": (A[n]["mu"] + B[n]["mu"]) / 2, "lo": A[n]["lo"] + (B[n]["mu"] - A[n]["mu"]) / 2,
                "hi": A[n]["hi"] + (B[n]["mu"] - A[n]["mu"]) / 2} for n in set(A) & set(B)}


TABULAR = ("gbdt-quantile", "tuned:gbdt-tuned", "tabpfn35")  # (TabPFN: 3.5, the better dev mean on v2)


def tab_mix(view, names):
    """the equal-weight mean of tabular baselines' point estimates (the control for the ensemble arm)."""
    B = [baseline(view, n) for n in names]
    common = set.intersection(*(set(b) for b in B)) if all(B) else set()
    return {n: {**B[0][n], "mu": st.mean(b[n]["mu"] for b in B)} for n in common}


def tab_mixes():
    import itertools
    return [c for k in (2, 3) for c in itertools.combinations(TABULAR, k)]


def baseline(view, name):
    """Per-unit predictions of a baseline: wm.baselines (name), the tuned GBDT of ("tuned:<name>"), TabPFN v2
    ("tabpfn") and the law-style fit of ("law" / "law-clamp")."""
    f = os.path.join(AN if name.startswith("tuned:") or name == "gbdt-quantile" else os.path.join(DATA, "analysis"),
                     f"baselines_tuned_v2_{view}_{name[6:]}.jsonl" if name.startswith("tuned:") else
                     f"gbdt_quantile_v2_{view}_gbdt-quantile.jsonl" if name == "gbdt-quantile" else
                     f"tabpfn_v2_{view}_tabpfn.jsonl" if name == "tabpfn" else
                     f"tabpfn35_v2_{view}_tabpfn35.jsonl" if name == "tabpfn35" else
                     f"catboost_v2_{view}_catboost.jsonl" if name == "catboost" else
                     f"laws_v2_{view}_{name}.jsonl" if name.startswith("law") else f"baselines_v2_{view}_{name}.jsonl")
    return {r["node"]: r for r in map(json.loads, open(f))} if os.path.exists(f) else {}


def cov(rs):
    return cov_width(rs)[0]  # per parent, then over parents


def width(rs):
    return cov_width(rs)[1]


def axis_cov(rs, w=False):
    """Coverage (w: mean width) of the intervals calibrated on the other half of the runs ( cross-fit; halves of runs, clusters("run"), as the evaluation protocol (docs/evaluation_spec.md) says, not of checkpoints), per parent then over parents."""
    from .clusters import load
    run = load("run")
    half = lambda r: int(hashlib.sha256(run[r["parent"]].encode()).hexdigest(), 16) % 2
    a, b = [r for r in rs if half(r) == 0], [r for r in rs if half(r) == 1]
    if not a or not b:
        return None
    return cov_width(widen(a, conformal(b)) + widen(b, conformal(a)))[1 if w else 0]


def fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def main(out):
    res = {"labels": "v2", "split": SPLIT, "per_run": {}, "paired": {}, "coverage": {}, "other_targets": {}, "strata": {}}
    md = ["# Step 4: v2 scores (C4 unless stated; predictor = Qwen3.5-9B, lr 1e-5, 7 epochs, 3 seeds)\n"]
    # 1. per view x prompt, mean +- SD over seeds
    md += ["## 1. Predictor scores per view and prompt: mean +- SD over 3 seeds\n",
           "| view | prompt | " + " | ".join(KEYS) + " |", "|---|---|" + "---|" * len(KEYS)]
    dev_mean = defaultdict(lambda: defaultdict(list))
    for v in VIEWS:
        for p in PROMPTS:
            runs = []
            for s in (0, 1, 2):
                f = os.path.join(P, f"{v}_{p}_s{s}", f"eval_{v}_T1.0_n32.json")
                if os.path.exists(f):
                    runs.append(json.load(open(f))[SPLIT]["raw"])
            if not runs:
                continue
            agg = {k: (st.mean(r[k] for r in runs if k in r), st.stdev(r[k] for r in runs if k in r) if len(runs) > 1 else 0.0)
                   for k in KEYS if all(k in r for r in runs)}
            res["per_run"][f"{v}/{p}"] = agg
            md.append(f"| {v} | {p} | " + " | ".join(f"{agg[k][0]:.3f} +- {agg[k][1]:.3f}" if k in agg else "-" for k in KEYS) + " |")
            if v in DEV:
                for k in agg:
                    dev_mean[p][k].append(agg[k][0])
    b = json.load(open(os.path.join(DATA, "analysis", "baselines_v2.json")))
    md += ["", "Dev mean (5 dev splits), predictor prompts and baselines:", "",
           "| model | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for p in PROMPTS:
        md.append(f"| predictor {p} | " + " | ".join(fmt(st.mean(dev_mean[p][k])) if dev_mean[p][k] else "-" for k in KEYS) + " |")
    for name in ("gbdt", "gbdt-probe", "gbdt-none", "lookup", "program-mean"):
        md.append(f"| {name} | " + " | ".join(fmt(b["dev_mean"][name].get(k)) for k in KEYS) + " |")
    tuned = json.load(open(os.path.join(AN, "baselines_tuned_v2.json")))["dev_mean"]
    for name in ("gbdt-tuned", "gbdt-tuned-probe", "gbdt-tuned-none"):
        md.append(f"| {name} (#29) | " + " | ".join(fmt(tuned[name].get(k)) for k in KEYS) + " |")
    md.append("| TabPFN v2 (#29) | " + " | ".join(fmt(json.load(open(os.path.join(REPO, "results", "tabpfn_v2.json")))["dev_mean"]["tabpfn"].get(k))
                                            for k in KEYS) + " |")
    for name, tag in (("TabPFN-3.5 (#39)", "tabpfn35"), ("CatBoost (#39)", "catboost")):
        f = os.path.join(REPO, "results", f"{tag}_v2.json")
        dm = json.load(open(f))["dev_mean"][tag] if os.path.exists(f) else {}
        md.append(f"| {name} | " + " | ".join(fmt(dm.get(k)) for k in KEYS) + " |")
    md.append("| law-clamp (#31) | " + " | ".join(fmt(json.load(open(os.path.join(REPO, "results", "laws_v2.json")))["dev_mean"]["law-clamp"].get(k))
                                             for k in KEYS) + " |")
    qg = {v: summary(list(baseline(v, "gbdt-quantile").values())) for v in DEV if baseline(v, "gbdt-quantile")}
    if qg:  # the evaluation protocol (docs/evaluation_spec.md) thirteenth pass: the quantile GBDT's median, a headline-baseline candidate
        res["gbdt_quantile_dev_mean"] = {k: st.mean(qg[v][k] for v in qg if k in qg[v]) for k in KEYS}
        md.append("| gbdt-quantile, median (#39) | " + " | ".join(fmt(res["gbdt_quantile_dev_mean"][k]) for k in KEYS) + " |")
    ens = {v: summary(list(mix(v).values())) for v in DEV if mix(v)}  # ensemble arm
    res["ensemble_dev_mean"] = {k: st.mean(ens[v][k] for v in ens if k in ens[v]) for k in KEYS}
    md.append("| ensemble: (predictor masked + gbdt-quantile median) / 2 (#39) | " + " | ".join(fmt(res["ensemble_dev_mean"][k]) for k in KEYS) + " |")
    res["tabular_mix_dev_mean"] = {}
    for names in tab_mixes():
        tm = {v: summary(list(tab_mix(v, names).values())) for v in DEV if tab_mix(v, names)}
        if tm:
            res["tabular_mix_dev_mean"][" + ".join(names)] = {k: st.mean(tm[v][k] for v in tm if k in tm[v]) for k in KEYS}
            md.append(f"| tabular-only mean: {' + '.join(names)} (#39) | "
                      + " | ".join(fmt(res["tabular_mix_dev_mean"][" + ".join(names)][k]) for k in KEYS) + " |")
    noise = json.load(open(os.path.join(REPO, "results", "noise_v2.json")))["metric_floor"]
    md.append("| noise floor (replicates) | " + " | ".join(fmt(noise.get(k)) for k in KEYS) + " |")
    res["dev_mean"] = {p: {k: st.mean(v) for k, v in d.items()} for p, d in dev_mean.items()}
    # 2-3. paired comparisons
    tm = res["tabular_mix_dev_mean"]
    best_mix = tuple(max(tm, key=lambda k: tm[k]["kendall_tau"]).split(" + ")) if tm else None
    pairs = ([("ensemble vs the best tabular-only mean (#39)", "ens", ("tabmix", best_mix)),
              ("predictor masked vs the best tabular-only mean (#39)", "prompt_masked", ("tabmix", best_mix))] if best_mix else []) + [
             ("ensemble vs quantile GBDT (#39)", "ens", ("baseline", "gbdt-quantile")),
             ("predictor masked vs quantile GBDT (#39)", "prompt_masked", ("baseline", "gbdt-quantile")),
             ("ensemble vs tuned GBDT (#39)", "ens", ("baseline", "tuned:gbdt-tuned")),
             ("predictor masked vs tuned GBDT (#29)", "prompt_masked", ("baseline", "tuned:gbdt-tuned")),
             ("predictor masked vs TabPFN (#29)", "prompt_masked", ("baseline", "tabpfn")),
             ("predictor masked vs GBDT", "prompt_masked", ("baseline", "gbdt")),
             ("predictor masked vs lookup", "prompt_masked", ("baseline", "lookup")),
             ("masked vs unmasked (#26)", "prompt_masked", ("prompt", "prompt")),
             ("state full vs probe (#28)", "prompt_masked", ("prompt", "prompt_masked_probe")),
             ("state full vs none (#28)", "prompt_masked", ("prompt", "prompt_masked_none"))]
    # CIs over clusters (training runs; family lineages on the family view), sign-flip p on cluster means, and no
    # claim below 6 clusters; the parent-level CIs of the earlier versions of this table are withdrawn
    CL = {v: clusters("lineage" if v == "family" else "run") for v in VIEWS}
    md += ["", "## 2-3. Paired over the same units (3-seed predictor; diff = first - second; 95% bootstrap CI over clusters "
               "(runs; lineages on family) and the sign-flip p (#41); `no claim` = fewer than 6 clusters)\n",
           "| comparison | view | units | clusters | " + " | ".join(KEYS) + " |", "|---|---|---|---|" + "---|" * len(KEYS)]
    for title, pa, (kind, other) in pairs:
        for v in VIEWS:
            A = mix(v) if pa == "ens" else ensemble(v, pa)
            B = baseline(v, other) if kind == "baseline" else tab_mix(v, other) if kind == "tabmix" else ensemble(v, other)
            common = sorted(set(A) & set(B))
            if not common:
                continue
            r = paired([A[n] for n in common], [B[n] for n in common], boot=2000, cluster=CL[v])
            res["paired"][f"{title}/{v}"] = {"units": len(common), **r}
            cell = lambda k: (f"{r[k]['diff']:+.3f} [{r[k]['ci'][0]:+.3f}, {r[k]['ci'][1]:+.3f}] p={r[k]['p_signflip']:.3f}"
                              if k in r and r[k]["ci"] else "-")
            md.append(f"| {title} | {v} | {len(common)} | {r['clusters']}{'' if r['claim'] else ' (no claim)'} | "
                      + " | ".join(cell(k) for k in KEYS) + " |")
    # 4. coverage
    md += ["", "## 4. 80% interval coverage of the 3-seed predictor (masked)\n",
           "| view | raw | conformal on calib | calibrated per axis (cross-fit) | mean width raw / calib / axis (nats) |",
           "|---|---|---|---|---|"]
    for v in VIEWS:
        E = list(ensemble(v, "prompt_masked").values())
        if not E:
            continue
        cal = [{**r, "lo": r["lo_conformal"], "hi": r["hi_conformal"]} for r in E] if all("lo_conformal" in r for r in E) else []
        c = {"raw": cov(E), "conformal_calib": cov(cal), "axis": axis_cov(E),
             "width_raw": width(E), "width_calib": width(cal), "width_axis": axis_cov(E, w=True)}  # with the width
        res["coverage"][v] = c
        md.append(f"| {v} | {fmt(c['raw'])} | {fmt(c['conformal_calib'])} | {fmt(c['axis'])} | "
                  f"{fmt(c['width_raw'])} / {fmt(c['width_calib'])} / {fmt(c['width_axis'])} |")
    # 5. other targets (headline predictor, dev mean) and val strata
    md += ["", "## 5. Other targets of the masked predictor (3-seed mean over the dev splits)\n",
           "| target | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for split in ("heldout_c4", "heldout_fwe", "wikitext_val", "heldout_wiki26", "accloss"):
        vals = defaultdict(list)
        for v in DEV:
            for s in (0, 1, 2):
                f = os.path.join(P, f"{v}_prompt_masked_s{s}", f"eval_{v}_T1.0_n32.json")
                if os.path.exists(f) and split in json.load(open(f)):
                    r = json.load(open(f))[split]["raw"]
                    for k in KEYS:
                        if k in r:
                            vals[k].append(r[k])
        if vals:
            res["other_targets"][split] = {k: st.mean(x) for k, x in vals.items()}
            md.append(f"| {split} | " + " | ".join(fmt(st.mean(vals[k])) if vals[k] else "-" for k in KEYS) + " |")
    md += ["", "Val per stratum (#19; conformal-widened, mean over seeds):", "",
           "| stratum | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    has_train = {json.loads(l)["parent"] for l in open(os.path.join(REPO, "splits", "units.jsonl")) if '"split": "train"' in l}
    E = ensemble("val", "prompt_masked")
    for part, keep in (("training parents", lambda p: p in has_train), ("whole-val parents", lambda p: p not in has_train)):
        rs = [r for r in E.values() if keep(r["parent"])]  # val in two parts (analogs of test_A and test_B)
        if rs:
            res["strata"][f"val@{part}"] = summary(rs)
            md.append(f"| val, {part} | " + " | ".join(fmt(res["strata"][f"val@{part}"].get(k)) for k in KEYS) + " |")
    for strat in ("@seen", "@new"):
        rs = []
        for s in (0, 1, 2):
            f = os.path.join(P, f"val_prompt_masked_s{s}", "eval_val_T1.0_n32.json")
            if os.path.exists(f) and strat in json.load(open(f))[SPLIT]:
                rs.append(json.load(open(f))[SPLIT][strat])
        if rs:
            res["strata"][strat] = {k: st.mean(r[k] for r in rs if k in r) for k in KEYS if all(k in r for r in rs)}
            md.append(f"| {strat[1:]} | " + " | ".join(fmt(res["strata"][strat].get(k)) for k in KEYS) + " |")
    open(out, "w").write("\n".join(md) + "\n")
    json.dump(res, open(out.rsplit(".", 1)[0] + ".json", "w"), indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
