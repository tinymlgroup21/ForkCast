"""Precision check for issue (GPU job).

  python -m wm.check_precision ROOT_DIR

For the root and two children (Wanda 50%; GPTQ 4-bit), on every held-out split:
  1. tf32 vs strict fp32: the mean NLL and the effect d = child - root under each matmul precision;
  2. storage rounding of the pruned child: d with weights rounded to fp16, to bf16, and not rounded.
Prints one JSON line per measurement; the gap |d(tf32) - d(fp32)| must be far below the effects
being predicted, and storing in the root's dtype should match "not rounded" more closely than bf16.
"""
import json
import os
import sys

import torch

from .common import load_model, rows, stored_dtype, token_dir
from .compress import apply
from .labels import token_nll

SPLITS = ("heldout_fwe", "heldout_c4", "wikitext_val")
ACTIONS = {"wanda50": {"op": "prune", "method": "wanda", "sparsity": 0.5},
           "gptq4": {"op": "quant", "method": "gptq", "bits": 4}}


def nll(model, data, prec):
    torch.set_float32_matmul_precision(prec)
    return {s: token_nll(model, x, set_precision=False).mean().item() for s, x in data.items()}


def main():
    root = sys.argv[1]
    if not os.path.isdir(root):  # a repo id: use its cached snapshot (jobs run offline)
        from huggingface_hub import try_to_load_from_cache
        root = os.path.dirname(try_to_load_from_cache(root, "config.json"))
    td, sd = token_dir(root), stored_dtype(root)
    data = {s: rows(td, s) for s in SPLITS}
    model = load_model(root, torch.float32)
    model.eval()
    base = {k: v.clone() for k, v in model.state_dict().items()}
    y = {p: nll(model, data, p) for p in ("high", "highest")}
    print(json.dumps({"root": root, "stored_dtype": str(sd), "nll_tf32": y["high"], "nll_fp32": y["highest"]}), flush=True)
    calib = rows(td, "calib")
    for name, a in ACTIONS.items():
        model.load_state_dict(base)
        apply(model, a, calib)
        exact = {k: v.clone() for k, v in model.state_dict().items()}
        variants = {"none": None} if a["op"] == "quant" else {"none": None, "fp16": torch.float16, "bf16": torch.bfloat16}
        for tag, dt in variants.items():
            model.load_state_dict(exact)  # restores buffers too
            if dt is not None:  # round parameters only, as wm.node does before storing
                for p in model.parameters():
                    p.data = p.data.to(dt).float()
            for p in ("high", "highest"):
                c = nll(model, data, p)
                d = {s: c[s] - y[p][s] for s in SPLITS}
                print(json.dumps({"child": name, "rounding": tag, "precision": "tf32" if p == "high" else "fp32",
                                  "d": {s: round(v, 5) for s, v in d.items()}}), flush=True)


if __name__ == "__main__":
    main()
