"""is the accloss target or the accuracy signal the problem? Per arm of the v2 diagnosis and per view, Kendall tau against the
measured accloss of three rankings of the same units:
  direct      the predictor's own accloss prediction
  via C4      the same run's C4 prediction
  true C4     the measured C4 effect (an upper reference: how well dNLL orders accuracy)
next to the units that have a measured accloss and those scored, the parse and EOS rates of the eval, and
the share of tied accloss targets as printed in the text rows. The v2 step-4 numbers (tau 0.393; 0.238 / 0.472) were
scored on a biased 8-20% of the units, since generation stopped at 40 tokens, and are withdrawn (11-24).

  python -m wm.accloss_check OUT.json [RUN_DIR]      # light: reads eval / prediction files and text rows
"""
import json
import os
import sys

import numpy as np

from .metrics import summary

DATA = "llmwm-data"
VIEWS = ("val", "seed", "stage", "size", "family", "programs")
ARMS = {"masked": "text_v2b", "accpp": "text_v2b"}


def main(out, runs=os.path.join(DATA, "predictor", "v2c")):
    res, keys = {}, ("direct", "via_c4", "true_c4")
    for arm, text in ARMS.items():
        res[arm] = {}
        for v in VIEWS:
            d = os.path.join(runs, f"{v}_{arm}_s0")
            pf, ef = os.path.join(d, f"preds_{v}_T1.0_n32.jsonl"), os.path.join(d, f"eval_{v}_T1.0_n32.json")
            failed = not os.path.exists(pf)  # a run below the parse gate keeps its files under a _FAILED name
            if failed:
                pf, ef = (os.path.join(d, f"{k}_{v}_FAILED_T1.0_n32.{x}") for k, x in (("preds", "jsonl"), ("eval", "json")))
            if not os.path.exists(pf) or "na_samples" not in json.load(open(ef)).get("rates", {}).get("accloss", {}):
                continue  # missing, or scored before generation stopped at the answer (6d360a4)
            P = [json.loads(l) for l in open(pf)]
            acc = {r["node"]: r for r in P if r["split"] == "accloss"}
            c4 = {r["node"]: r for r in P if r["split"] == "heldout_c4"}
            common = sorted(set(acc) & set(c4))
            score = [json.loads(l) for l in open(os.path.join(DATA, "predictor", text, v, "score.jsonl"))]
            rows = [json.loads(l) for l in open(os.path.join(DATA, "predictor", text, v, "train.jsonl"))]
            printed = [r["target"].split("accloss=")[1] for r in rows if "accloss=" in r["target"]]
            rec = lambda mu: [{"parent": acc[n]["parent"], "d": acc[n]["d"], "mu": mu(n), "target": acc[n]["target"]} for n in common]
            res[arm][v] = {"gate_failed": failed, "measured_units": sum("accloss" in r["d"] for r in score), "scored_units": len(common),
                           "rates": json.load(open(ef)).get("rates", {}).get("accloss"),
                           **{k: summary(rec(f)) for k, f in zip(keys, (lambda n: acc[n]["mu"], lambda n: c4[n]["mu"], lambda n: c4[n]["d"]))},
                           "train_targets": len(printed), "distinct_printed": len(set(printed))}
        dev = [v for v in VIEWS[1:] if v in res[arm] and res[arm][v]["direct"].get("kendall_tau") is not None]
        res[arm]["dev_mean_tau"] = {k: float(np.mean([res[arm][v][k]["kendall_tau"] for v in dev])) for k in keys} if dev else None
        res[arm]["dev_views"] = dev
    json.dump(res, open(out, "w"), indent=1)
    for arm in ARMS:
        print(arm, json.dumps(res[arm]["dev_mean_tau"]))
        for v in VIEWS:
            if v in res[arm]:
                x = res[arm][v]
                print(f"  {v:9s} scored {x['scored_units']}/{x['measured_units']} measured, rates {x['rates']}, "
                      + " ".join(f"{k} {x[k].get('kendall_tau', float('nan')):.3f}" for k in keys))


if __name__ == "__main__":
    main(*sys.argv[1:])
