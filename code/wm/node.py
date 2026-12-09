"""Run one compression node: load the parent, apply one action, label the result in the same process.

  python -m wm.node PARENT_DIR OUT_DIR 'ACTION_JSON' [--save] [--no-downstream]

Precision:
- the parent is loaded in fp32 (exact: every stored checkpoint is fp16, bf16 or fp32) and the action runs in fp32;
- a non-quantized result is rounded to the storage dtype of the parent, i.e. of the root (fp16 for Pythia,
  bf16 for most families), which is exactly what a child would load, and is labelled on those rounded
  weights (saved to OUT_DIR/ckpt with --save);
- a quantized result keeps its exact fake-quantized fp32 values, is labelled here and is never saved
  (quantization is the last action of a program);
- every label uses fp32 weights with tf32 matmuls.
ACTION_JSON may name the calibration split ("calib" default, "calib2" for seed replicates).
"""
import argparse
import json
import os

import torch
from transformers import AutoTokenizer

from .common import Timer, load_model, rows, stored_dtype, token_dir, write_json
from .compress import FALLBACKS, apply, check
from .run_labels import label, resave_check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parent_dir")
    ap.add_argument("out_dir")
    ap.add_argument("action")
    ap.add_argument("--save", action="store_true", help="store the result (in the root's dtype) for children")
    ap.add_argument("--no-downstream", action="store_true")
    ap.add_argument("--resave", action="store_true", help="(with --save) store the checkpoint again; the node's labels stay as "
                    "they are (a checkpoint freed before a child was registered, #42 / #47); the rebuilt model is labelled "
                    "again on the NLL sets and compared bit for bit (resave_labels.json, #48)")
    ap.add_argument("--recheck", action="store_true", help="#48: compute a done node again and compare its NLL sets with the "
                    "stored ones (resave_labels.json); nothing else is stored")
    a = ap.parse_args()
    action = json.loads(a.action)
    quant = action["op"] == "quant"
    if quant and a.save:
        raise SystemExit("a quantized node is a leaf and is never stored")
    os.makedirs(a.out_dir, exist_ok=True)
    timer = Timer()
    td = token_dir(a.parent_dir)
    sd = stored_dtype(a.parent_dir)
    with timer("load"):
        model = load_model(a.parent_dir, torch.float32)
    with timer("action"):
        apply(model, action, rows(td, action.get("calib", "calib")))
    node = {"parent": a.parent_dir, "action": action, "check": check(model, action),
            "stored_dtype": None if quant else str(sd).replace("torch.", ""), **({"hinv_fallbacks": FALLBACKS} if FALLBACKS else {})}
    if not quant:
        # Round PARAMETERS to the stored precision (the root's), exactly what a child loads. Buffers are left
        # alone: e.g. rotary inv_freq is recomputed in fp32 at load time and never stored, and rounding it
        # here shifted labels by ~1e-4 nats (wm.check_precision).
        for p in model.parameters():
            p.data = p.data.to(sd)
        if a.save and not a.recheck:
            with timer("save"):
                ck = os.path.join(a.out_dir, "ckpt")
                model.save_pretrained(ck, safe_serialization=True)
                AutoTokenizer.from_pretrained(a.parent_dir).save_pretrained(ck)
            node["ckpt"] = ck
        for p in model.parameters():  # ... and label exactly what was stored
            p.data = p.data.float()
        if a.resave or a.recheck:  # the labels of this node were computed before; the rebuilt model is labelled again
            rf = os.path.join(a.out_dir, "resave.json")
            if a.resave and not os.path.exists(rf):  # the first resave's time stays (wm.dataset.prefix_rebuilt)
                write_json(rf, {"check": node["check"], "seconds": timer.parts})
            r = resave_check(model, td, a.out_dir, "compress", timer, recheck=a.recheck)
            print(json.dumps({"resaved": node.get("ckpt"), "recheck": a.recheck, "identical": r["identical"],
                              "check": node["check"]}), flush=True)
            return
    if a.recheck:  # a quantized node labelled before the probe ran on it, computed again; only if its NLL sets
        # repeat bit for bit does its record get the state (the first run's labels stay; a mismatch stops, as)
        r = resave_check(model, td, a.out_dir, "compress", timer, recheck=True)
        if r["identical"]:
            from .labels import probe
            with timer("probe"):
                state, per_block = probe(model, rows(td, "probe"))
            lf = os.path.join(a.out_dir, "labels.json")
            write_json(os.path.join(a.out_dir, "probe_per_block.json"), per_block)
            write_json(lf, {**json.load(open(lf)), "state": state, "state_run": "recomputed, NLL sets bit for bit (#49)"})
        print(json.dumps({"recheck": True, "identical": r["identical"], "state_added": r["identical"]}), flush=True)
        return
    write_json(os.path.join(a.out_dir, "node.json"), node)
    lab = label(model, a.parent_dir, td, a.out_dir, timer, with_probe=True,  # every node, quantized ones too
                with_downstream=not a.no_downstream)
    node["gpu_seconds"] = lab["gpu_seconds"]
    write_json(os.path.join(a.out_dir, "node.json"), node)
    print(json.dumps({"check": node["check"], "nll": {k: v["mean"] for k, v in lab["nll"].items()},
                      "gpu_seconds": timer.parts}), flush=True)


if __name__ == "__main__":
    main()
