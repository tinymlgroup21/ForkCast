"""Paired comparison of two predictors on the same units: per-parent score differences with a 95% bootstrap CI.

  python -m wm.compare A.jsonl B.jsonl [--split heldout_c4] [--boot 2000]

A / B: per-unit predictions (wm.predictor eval preds_*.jsonl, wm.baselines --out ..._<view>_<name>.jsonl) with node,
parent, target, d, mu. Only units both score are compared.
"""
import argparse
import json

from .metrics import paired


def load(path, split):
    return {r["node"]: r for r in map(json.loads, open(path)) if r.get("split", split) == split}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--split", default="heldout_c4")
    ap.add_argument("--boot", type=int, default=2000)
    x = ap.parse_args()
    a, b = load(x.a, x.split), load(x.b, x.split)
    common = sorted(set(a) & set(b))
    print(json.dumps({"units": len(common), "only_a": len(a) - len(common), "only_b": len(b) - len(common),
                      **paired([a[n] for n in common], [b[n] for n in common], boot=x.boot)}, indent=1))
