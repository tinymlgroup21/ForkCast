"""Self-test of the compression actions on one small checkpoint (run as a GPU job).

  python -m wm.selftest_compress MODEL_DIR
  python -m wm.selftest_compress MODEL_DIR --code-path   # full-action test of a registered parent: every
                                                         # action incl. sealed ones, structure only, no loss computed

For each action: realised sparsity / 2:4 pattern / quantization levels, and the held-out NLL change
on 64 rows. Expected: sparsity matches the target, GPTQ hurts less than RTN at the same bits,
SparseGPT hurts no more than Wanda (usually less), Wanda no more than magnitude, AWQ less than RTN, every
action raises NLL. Exits non-zero on a violation.
"""
import json
import sys

import torch

from .common import Timer, load_model, rows, token_dir
from .compress import apply, check
from .labels import token_nll
from .programs import key

ACTIONS = [
    {"op": "prune", "method": "wanda", "sparsity": 0.5},
    {"op": "prune", "method": "sparsegpt", "sparsity": 0.5},
    {"op": "prune", "method": "wanda", "sparsity": "2:4"},
    {"op": "prune", "method": "sparsegpt", "sparsity": "2:4"},
    {"op": "prune", "method": "magnitude", "sparsity": 0.5},
    {"op": "prune", "method": "magnitude", "sparsity": "2:4"},
    {"op": "prune", "method": "magnitude", "sparsity": 0.3},
    {"op": "quant", "method": "rtn", "bits": 4},
    {"op": "quant", "method": "gptq", "bits": 4},
    {"op": "quant", "method": "awq", "bits": 4},
    {"op": "prune", "method": "ria", "sparsity": 0.5},  # structure checked here, effects never on the registry
    {"op": "prune", "method": "ria", "sparsity": "2:4"},
    {"op": "quant", "method": "hqq", "bits": 4},
    {"op": "quant", "method": "nf4", "bits": 4},
]


def sealed_actions(path):
    """The single actions that are test units on the registered parent whose snapshot is `path`; empty for a
    checkpoint outside the registry."""
    import os
    from .programs import key as k, node_id
    from .sched import Plan
    plan = Plan()
    pid = next((p for p in plan.parents if plan.snapshot(p) and os.path.realpath(plan.snapshot(p)) == os.path.realpath(path)), None)
    if pid is None:
        return set()
    units = {u["unit"]: u for u in map(json.loads, open(os.path.join(".", "splits", "units.jsonl")))}
    from .programs import A
    reg = lambda a: A("P", method=a["method"], sparsity=a["sparsity"]) if a["op"] == "prune" else A("Q", method=a["method"], bits=a["bits"])
    return {k(a) for a in ACTIONS if units.get(node_id(pid, (reg(a),)), {}).get("split", "train").startswith("test")}


def nll(model, x):
    dt = next(model.parameters()).dtype
    model.float()
    v = token_nll(model, x).mean().item()
    model.to(dt)
    return v


def main():
    path, code_path = sys.argv[1], "--code-path" in sys.argv
    model = load_model(path, torch.float32)  # fp32 so fake-quant values are stored exactly
    model.eval()
    td = token_dir(path)
    calib, held = rows(td, "calib"), rows(td, "heldout_fwe", 0, 64)
    base = {k: v.clone() for k, v in model.state_dict().items()}
    y0 = None if code_path else nll(model, held)
    if not code_path:
        print(json.dumps({"base_nll": round(y0, 4)}), flush=True)
    res, bad = {}, []
    sealed = set() if code_path else sealed_actions(path)  # code path: nothing is measured, so nothing is exposed
    for a in ACTIONS:
        if key(a) in sealed:  # no check measures a sealed unit of a registered parent
            print(json.dumps({"action": f"{a['method']}_{a.get('sparsity', a.get('bits'))}", "skipped": "sealed unit on this parent"}), flush=True)
            continue
        model.load_state_dict(base)
        t = Timer()
        with t("action"):
            apply(model, a, calib)
        c = check(model, a)
        c["finite"] = all(bool(torch.isfinite(p).all()) for p in model.parameters())
        name = f"{a['method']}_{a.get('sparsity', a.get('bits'))}"
        if not c["finite"]:
            bad.append(f"{name}: non-finite weights")
        d = None if code_path else nll(model, held) - y0
        res[name] = d
        print(json.dumps({"action": name, **({} if code_path else {"d_nll": round(d, 4)}),
                          **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items()}, "sec": t.parts["action"]}),
              flush=True)
        if a["op"] == "prune":
            target = 0.5 if a["sparsity"] in (0.5, "2:4") else a["sparsity"]
            if not (target - 0.002 <= c["sparsity"] <= target + 0.01):
                bad.append(f"{name}: sparsity {c['sparsity']:.4f}")
            if a["sparsity"] == "2:4" and not c["nm_ok"]:
                bad.append(f"{name}: 2:4 pattern broken")
        elif "max_levels_in_group" in c:
            if c["max_levels_in_group"] > 2 ** a["bits"]:
                bad.append(f"{name}: {c['max_levels_in_group']} levels > 2^{a['bits']}")
        if d is not None and d <= 0:
            bad.append(f"{name}: NLL did not increase ({d:.4f})")
    have = lambda *k: not code_path and all(x in res for x in k)  # a skipped (sealed) action drops its comparisons
    if have("gptq_4", "rtn_4") and res["gptq_4"] >= res["rtn_4"]:
        bad.append(f"gptq_4 ({res['gptq_4']:.4f}) not better than rtn_4 ({res['rtn_4']:.4f})")
    if have("awq_4", "rtn_4") and res["awq_4"] >= res["rtn_4"]:
        bad.append(f"awq_4 ({res['awq_4']:.4f}) not better than rtn_4 ({res['rtn_4']:.4f})")
    for s in ("0.5", "2:4"):
        if have(f"sparsegpt_{s}", f"wanda_{s}") and res[f"sparsegpt_{s}"] > res[f"wanda_{s}"] * 1.1:
            bad.append(f"sparsegpt_{s} clearly worse than wanda_{s}")
        if have(f"wanda_{s}", f"magnitude_{s}") and res[f"wanda_{s}"] > res[f"magnitude_{s}"]:
            bad.append(f"wanda_{s} worse than magnitude_{s}")
    if have("magnitude_0.3", "magnitude_0.5") and not res["magnitude_0.3"] < res["magnitude_0.5"]:
        bad.append("magnitude 30% not milder than 50%")
    # a method that calibrates must use every calibration chunk: with the rows of chunks 2-4 (rows 9-32) replaced by
    # other rows, every statistic its hooks collect on layer 0 changes (the old AWQ pre-hook fed chunk 1 to every chunk, so
    # its layer-0 statistics stayed); a data-free method collects none and its weights stay
    from . import compress
    other = calib.clone()
    other[8:32] = rows(td, "calib2")[8:32]
    for a in ACTIONS:
        if code_path or key(a) in sealed:
            continue
        name, data_free = f"{a['method']}_{a.get('sparsity', a.get('bits'))}", a["method"] in ("rtn", "magnitude", "hqq", "nf4")
        got = []
        for c_ in (calib, other):
            model.load_state_dict(base)
            compress.STATS = {}
            apply(model, a, c_)
            got.append((compress.STATS, {k: v.clone() for k, v in model.state_dict().items() if data_free and v.dtype.is_floating_point}))
        compress.STATS = None
        (s0, w0), (s1, w1) = got
        if data_free:
            ok = not s0 and all(torch.equal(w0[k], w1[k]) for k in w0)
        else:
            ok = bool(s0) and s0.keys() == s1.keys() and not any(torch.equal(s0[k], s1[k]) for k in s0)
        print(json.dumps({"action": name, "chunks_2_4_replaced": "no statistics, weights identical" if data_free and ok else
                          f"layer-0 statistics changed on {sum(not torch.equal(s0[k], s1[k]) for k in s0 if k in s1)} of {len(s0)} linears"}), flush=True)
        if not ok:
            bad.append(f"{name}: with calibration chunks 2-4 replaced, " + ("weights or statistics" if data_free else "layer-0 statistics") + " did not behave")
    print(json.dumps({"violations": bad}), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
