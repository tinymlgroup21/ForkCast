"""TabPFN v2 regression (Hollmann et al., Nature 2025) on the gbdt-probe features, untuned. TabPFN lives in its
own venv, so this runs in three steps:

  python -m wm.tabpfn_baseline export ROWS.jsonl DIR [--version v2] [--target heldout_c4]   # project venv, CPU
  the tabpfn environment/bin/python -I wm/tabpfn_fit.py DIR                                    # TabPFN venv, 1 GPU
  python -m wm.tabpfn_baseline score ROWS.jsonl DIR OUT.json [--version v2] [--boot 1000]  # project venv, CPU

export: per view of wm.dataset.views, the features of wm.baselines (model fields, the probe quality of the root, the
program) for the training and score rows. fit: at most 10,000 training rows per fit; with more, the mean over 4
random subsamples of 10,000. score: wm.metrics as for every baseline, per-unit files next to OUT for wm.compare.
"""
import argparse
import json
import os

import numpy as np

from .baselines import DEV, FRACTIONS, NEAR, features, keys_for, subset, with_near
from .dataset import usable, views
from .metrics import comp_target, crps_summary, summary

REPO = "."


def load(rows_path, target, version):
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    rows = [json.loads(l) for l in open(rows_path)]
    rows = [r for r in rows if usable(r) and (r["d_root"].get(target) or {}).get("d") is not None]
    for r in rows:
        r["y"] = r["d_root"][target]["d"]
    return reg, views(rows, version)


def export(a):
    reg, vs = load(a.rows, a.target, a.version)
    os.makedirs(a.dir, exist_ok=True)
    for view, (train_all, score, _) in vs.items():
      for f in (FRACTIONS if a.curve else (1.0,)):  # the learning curve's nested subsets of the training parents
        train, name = subset(train_all, f), view if f == 1.0 else f"{view}@{f}"
        if not (train and score):
            continue
        sk = sorted({k for r in train for k, v in (r.get("root_state") or {}).items() if isinstance(v, (int, float))})
        keys = keys_for("probe", sk)
        if NEAR:  # the training rows' columns with their group on the fold axis left out (twenty-third pass)
            train, (score,) = with_near(train, [score], reg, view)
        np.savez(os.path.join(a.dir, f"{name}.npz"), X_train=np.array([features(r, keys, reg) for r in train], np.float32),
                 y_train=np.array([r["y"] for r in train], np.float32),
                 X_score=np.array([features(r, keys, reg) for r in score], np.float32))
        with open(os.path.join(a.dir, f"{name}_units.jsonl"), "w") as f:
            f.writelines(json.dumps({"node": r["node"], "parent": r["parent"], "d": r["y"], "target": comp_target(r["program"]),
                                     "stratum": r.get("stratum")}) + "\n" for r in score)
        print(name, len(train), len(score), len(keys), flush=True)


NLL = ("heldout_c4", "heldout_fwe", "wikitext_val", "heldout_wiki26")


def export_oof(a):
    """/ stacking with TabPFN-3.5 (on v3 the strongest tabular model by dev tau): per view and NLL target, the
    folds of wm.baselines.oof (5 by run hash) as views of their own, VIEW~TARGET~k<k> (fit on the other folds,
    predict fold k) and VIEW~TARGET~all (fit on every training row, predict the score and calib rows); then tabpfn_fit.py
    --v3.5 DIR and `collect-oof` (wm.predictor text --gbdt reads its lines)."""
    import hashlib
    from .baselines import run_of
    os.makedirs(a.dir, exist_ok=True)
    for t in NLL:
        reg, vs = load(a.rows, t, a.version)
        for view, (train, score, calib) in vs.items():
            sk = sorted({k for r in train for k, v in (r.get("root_state") or {}).items() if isinstance(v, (int, float))})
            keys = keys_for("probe", sk)
            fold = {r["node"]: int(hashlib.sha1(f"oof|{run_of(r['parent'])}".encode()).hexdigest()[:12], 16) % 5 for r in train}
            parts = [(f"k{k}", [r for r in train if fold[r["node"]] != k], [r for r in train if fold[r["node"]] == k]) for k in range(5)]
            for tag, fit, pred in parts + [("all", train, score + calib)]:
                if not (fit and pred):
                    continue
                name = f"{view}~{t}~{tag}"
                np.savez(os.path.join(a.dir, f"{name}.npz"), X_train=np.array([features(r, keys, reg) for r in fit], np.float32),
                         y_train=np.array([r["y"] for r in fit], np.float32),
                         X_score=np.array([features(r, keys, reg) for r in pred], np.float32))
                with open(os.path.join(a.dir, f"{name}_units.jsonl"), "w") as f:
                    f.writelines(json.dumps({"node": r["node"]}) + "\n" for r in pred)
            print(t, view, len(train), len(score) + len(calib), flush=True)


def collect_oof(a):
    """One line per (view, target, node): "gbdt" = TabPFN-3.5's [q10, q50, q90] (the field name wm.predictor text reads)."""
    from .metrics import QUANTILES
    i = [QUANTILES.index(q) for q in (0.1, 0.5, 0.9)]
    n = 0
    with open(a.out, "w") as f:
        for u in sorted(x for x in os.listdir(a.dir) if x.endswith("_units.jsonl")):
            name = u[:-len("_units.jsonl")]
            view, t, _ = name.split("~")
            q = np.load(os.path.join(a.dir, f"{name}_q.npy"))
            nodes = [json.loads(l)["node"] for l in open(os.path.join(a.dir, u))]
            assert q.shape[0] == len(nodes), name
            f.writelines(json.dumps({"view": view, "target": t, "node": nd, "gbdt": [float(qq[j]) for j in i]}) + "\n"
                         for nd, qq in zip(nodes, q))
            n += len(nodes)
    print(json.dumps({"lines": n, "out": a.out}))


def score(a):
    assert a.version != "v3", "v3: score with wm.tabular_baseline (the dev mean of eval_plan.md section 2)"
    res = {"target": a.target, "labels": a.version, "model": "TabPFN v2 regressor (tabpfn 2.0.9), untuned", "views": {}}
    base = a.out.rsplit(".", 1)[0]
    for name in sorted(f[:-len("_units.jsonl")] for f in os.listdir(a.dir) if f.endswith("_units.jsonl")):
        units = [json.loads(l) for l in open(os.path.join(a.dir, f"{name}_units.jsonl"))]
        mu = np.load(os.path.join(a.dir, f"{name}_pred.npy"))
        assert len(mu) == len(units), name
        recs = [{**u, "mu": float(m), "split": a.target} for u, m in zip(units, mu)]
        with open(f"{base}_{name}_tabpfn.jsonl", "w") as f:
            f.writelines(json.dumps(x) + "\n" for x in recs)
        res["views"][name] = {"score_units": len(recs), "tabpfn": summary(recs, boot=a.boot),
                              "fit": json.load(open(os.path.join(a.dir, f"{name}_fit.json")))}
        qf = os.path.join(a.dir, f"{name}_q.npy")
        if os.path.exists(qf):  # CRPS
            q = np.load(qf)
            res["views"][name]["tabpfn"]["crps"] = crps_summary([{**u, "q": list(map(float, qq))} for u, qq in zip(units, q)])
    scored = [n for n in DEV if n in res["views"]]
    keys = ("kendall_tau", "top1", "regret", "effect_mae", "sibling_mae") + (("crps",) if all("crps" in res["views"][n]["tabpfn"] for n in scored) else ())
    res["dev_mean"] = {"splits": scored, "tabpfn": {k: float(np.mean([res["views"][n]["tabpfn"][k] for n in scored])) for k in keys}}
    for f in FRACTIONS[:-1]:  # learning curve, when exported with --curve
        fs = [n for n in DEV if f"{n}@{f}" in res["views"]]
        if fs:
            res["dev_mean"][f"tabpfn@{f}"] = {k: float(np.mean([res["views"][f"{n}@{f}"]["tabpfn"][k] for n in fs])) for k in keys}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"dev_mean": res["dev_mean"], **{n: {k: v["tabpfn"].get(k) for k in keys} for n, v in res["views"].items()}}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("export", "score", "export-oof", "collect-oof"))
    ap.add_argument("rows", help="ROWS.jsonl (collect-oof: unused, give -)")
    ap.add_argument("dir")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--version", default="v2")
    ap.add_argument("--target", default="heldout_c4")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--curve", action="store_true", help="#39: also export the 10 / 25 / 50% subsets of the training parents")
    a = ap.parse_args()
    {"export": export, "score": score, "export-oof": export_oof, "collect-oof": collect_oof}[a.cmd](a)
