"""a parent whose shipped config.json contradicts how it was trained, fixed in a copy (weights untouched).

  python -m wm.convert_config SRC OUT 'OVERRIDE_JSON' EXPECT_NLL     # 1-GPU job

Tri-1.9B base: config rope_theta 10,000 at every commit, the card says 100,000; on 32 val_fwe rows (validation only,
never a label) the root has NLL 4.941 as shipped and 2.724 with 100,000. OUT gets
symlinks to every file of SRC except config.json, patched with OVERRIDE (also inside rope_parameters, where
transformers keeps RoPE settings); then the same rows are scored from OUT, and check.json passes if the NLL matches
EXPECT_NLL within 1e-3 (the scheduler loads converted parents only then, wm.sched.Plan.snapshot).
"""
import json
import os
import sys

import torch


def main(src, out, override, expect):
    from .common import load_model, rows, token_dir
    from .labels import token_nll
    over = json.loads(override)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(src):
        d = os.path.join(out, f)
        if f != "config.json" and not os.path.lexists(d):
            os.symlink(os.path.realpath(os.path.join(src, f)), d)
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg.update(over)
    if isinstance(cfg.get("rope_parameters"), dict):
        cfg["rope_parameters"].update({k: v for k, v in over.items() if k.startswith("rope_")})
    cfg["converted_from"] = {"format": "config override", "override": over, "snapshot": os.path.realpath(src)}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    model = load_model(out, torch.float32)
    model.eval()
    nll = token_nll(model, rows(token_dir(out), "val_fwe", 0, 32)).mean().item()
    res = {"converted": out, "override": over, "val_fwe_nll_32": nll, "expect": float(expect),
           "pass": abs(nll - float(expect)) < 1e-3}
    json.dump(res, open(os.path.join(out, "check.json"), "w"), indent=1)
    print(json.dumps(res))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main(*sys.argv[1:5])
