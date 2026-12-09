"""where the predictor loses to GBDT on effect size (step 4 on v2): stage and size errors by the last action and
by the program kind; the stage view with and without C.

  python -m wm.breakdown OUT.md      # light: reads the per-unit predictions of step 4 and of the baselines

Predictor = the 3-seed mean of the masked prompt (wm.report_v2.ensemble); GBDT = wm.baselines' per-unit output.
Per group: n, mean d, effect MAE and mean bias (mu - d) of both.
"""
import json
import statistics as st
import sys
from collections import defaultdict

from .metrics import paired, summary
from .report_v2 import baseline, ensemble

KIND = {"prune": "P", "quant": "Q"}


def last_kind(prog):
    a = prog[-1]
    return a["op"] if a["op"] != "train" else "train-" + a["kind"]


def prog_kind(prog):
    return " > ".join(KIND.get(a["op"], "C" if a.get("kind") == "cpt" else "R") for a in prog)


def table(A, G, key):
    groups = defaultdict(list)
    for n in sorted(set(A) & set(G)):
        groups[key(A[n]["program"]) if "program" in A[n] else "?"].append(n)
    rows = []
    for g, ns in sorted(groups.items(), key=lambda x: -len(x[1])):
        d = [A[n]["d"] for n in ns]
        ea = [abs(A[n]["mu"] - A[n]["d"]) for n in ns]
        eg = [abs(G[n]["mu"] - G[n]["d"]) for n in ns]
        ba = [A[n]["mu"] - A[n]["d"] for n in ns]
        bg = [G[n]["mu"] - G[n]["d"] for n in ns]
        rows.append((g, len(ns), st.mean(d), st.mean(ea), st.mean(eg), st.mean(ba), st.mean(bg)))
    return rows


def main(out):
    md = ["# #33: stage and size errors by action (v2, C4; predictor = 3-seed masked; GBDT = sklearn as in step 4)\n"]
    res = {}
    progs = {}
    for v in ("stage", "size"):
        A, G = ensemble(v, "prompt_masked"), baseline(v, "gbdt")
        for p in map(json.loads, open(f"llmwm-data/predictor/text_v2/{v}/score.jsonl")):
            progs[p["node"]] = p["program"]
        for n in A:
            A[n]["program"] = progs.get(n)
        for title, key in (("last action", last_kind), ("program kind", prog_kind)):
            md += [f"## {v}: by {title}\n", "| group | n | mean d | MAE predictor | MAE GBDT | bias predictor | bias GBDT |",
                   "|---|---|---|---|---|---|---|"]
            rows = table(A, G, key)
            res[f"{v}/{title}"] = rows
            md += [f"| {g} | {n} | {d:+.3f} | {ea:.3f} | {eg:.3f} | {ba:+.3f} | {bg:+.3f} |" for g, n, d, ea, eg, ba, bg in rows] + [""]
        if v == "stage":
            md += ["## stage: with and without C (programs containing cpt)\n",
                   "| units | n | tau predictor | tau GBDT | MAE predictor | MAE GBDT | paired tau diff [CI] | paired MAE diff [CI] |",
                   "|---|---|---|---|---|---|---|---|"]
            for label, keep in (("all", lambda p: True), ("without C", lambda p: not any(a.get("kind") == "cpt" for a in p)),
                                ("C only", lambda p: any(a.get("kind") == "cpt" for a in p))):
                ns = [n for n in sorted(set(A) & set(G)) if A[n]["program"] and keep(A[n]["program"])]
                ra, rg = [A[n] for n in ns], [G[n] for n in ns]
                sa, sg, pd = summary(ra), summary(rg), paired(ra, rg, boot=2000)
                ci = lambda k: f"{pd[k]['diff']:+.3f} [{pd[k]['ci'][0]:+.3f}, {pd[k]['ci'][1]:+.3f}]" if k in pd and pd[k]["ci"] else "-"
                res[f"stage/{label}"] = {"n": len(ns), "predictor": sa, "gbdt": sg, "paired": pd}
                md.append(f"| {label} | {len(ns)} | {sa.get('kendall_tau', float('nan')):.3f} | {sg.get('kendall_tau', float('nan')):.3f} | "
                          f"{sa['effect_mae']:.3f} | {sg['effect_mae']:.3f} | {ci('kendall_tau')} | {ci('effect_mae')} |")
            md.append("")
    open(out, "w").write("\n".join(md) + "\n")
    json.dump(res, open(out.rsplit(".", 1)[0] + ".json", "w"), indent=1, default=str)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1])
