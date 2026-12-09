"""Label one checkpoint: probe state, downstream accuracy, held-out NLL.

  python -m wm.run_labels MODEL_DIR OUT_DIR [--no-downstream]

Precision: every label is computed on fp32 weights with tf32 matmuls. A stored checkpoint
is bf16, so its fp32 copy is exact; quantized nodes are labelled by wm.node before anything is stored.
Writes OUT_DIR/labels.json and OUT_DIR/nll_<split>.npy (per-token NLL, float32, rows x 2047),
so node-vs-parent effects can be computed with paired standard errors.
"""
import argparse
import os

import numpy as np
import torch
from transformers import AutoTokenizer

from .common import Timer, load_model, rows, token_dir, write_json
from .labels import downstream, model_fields, probe, token_nll

NLL_SPLITS = ("heldout_fwe", "heldout_c4", "wikitext_val", "heldout_wiki26")  # heldout_wiki26 from v2 on


def label(model, model_dir, td, out_dir, timer, *, with_probe=True, with_downstream=True):
    """All labels of one node, on a model already in fp32. Returns the labels dict (also written to disk)."""
    assert next(model.parameters()).dtype == torch.float32, "labels are defined on fp32 weights"
    torch.set_float32_matmul_precision("high")  # every label in tf32, whatever ran before (issue)
    os.makedirs(out_dir, exist_ok=True)
    lab = {"model_dir": model_dir, "token_dir": td, "model": model_fields(model)}
    if with_probe:
        with timer("probe"):
            state, per_block = probe(model, rows(td, "probe"))
        lab["state"] = state
        write_json(os.path.join(out_dir, "probe_per_block.json"), per_block)
    if with_downstream:
        with timer("downstream"):
            lab["downstream"] = downstream(model, AutoTokenizer.from_pretrained(model_dir))
    lab["nll"] = {}
    for split in NLL_SPLITS:
        with timer(f"nll_{split}"):
            nll = token_nll(model, rows(td, split)).numpy().astype(np.float32)
        np.save(os.path.join(out_dir, f"nll_{split}.npy"), nll)
        lab["nll"][split] = {"mean": float(nll.mean(dtype=np.float64)), "tokens": int(nll.size)}
    lab["gpu_seconds"] = timer.parts
    write_json(os.path.join(out_dir, "labels.json"), lab)
    return lab


def nll_check(model, td, ref_dir, timer):
    """The NLL sets of `model` computed again and compared per row with the ones stored in ref_dir (every set that has a
    file there): bit for bit (identical) and d = new - stored with its paired SE. Nothing is written."""
    torch.set_float32_matmul_precision("high")
    res = {"identical": True, "sets": {}}
    for split in NLL_SPLITS:
        f = os.path.join(ref_dir, f"nll_{split}.npy")
        if not os.path.exists(f):
            continue
        with timer(f"resave_nll_{split}"):
            new = token_nll(model, rows(td, split)).numpy().astype(np.float32)
        old = np.load(f)
        diff = new.mean(axis=1, dtype=np.float64) - old.mean(axis=1, dtype=np.float64)  # per row, as wm.dataset.paired
        same = bool(np.array_equal(new, old))
        res["identical"] &= same
        res["sets"][split] = {"identical": same, "d": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(len(diff))),
                              "max_abs_token": float(np.abs(new - old).max())}
    return res


def resave_check(model, td, out_dir, kind, timer, recheck=False):
    """a node computed again (wm.sched resave) labelled again on the four NLL sets (no probe, no downstream) and
    compared with its stored labels, per row: compression must repeat bit for bit; a training rebuild is a replicate
    pair (d = new - stored, with its paired SE). recheck: a resave from before this check, whose rebuilt checkpoint was
    freed, computed a third time. Writes OUT_DIR/resave_labels.json; the stored labels are not touched. The comparison
    is `nll_check` (also the prefix check of the mirrors, wm.mirror)."""
    res = {"kind": kind, "recheck": recheck, **nll_check(model, td, out_dir, timer)}
    res["gpu_seconds"] = timer.parts
    write_json(os.path.join(out_dir, "resave_labels.json"), res)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--no-downstream", action="store_true")
    a = ap.parse_args()
    timer = Timer()
    td = token_dir(a.model_dir)  # fails early if this tokenizer has no token files
    with timer("load"):
        model = load_model(a.model_dir, torch.float32)
    lab = label(model, a.model_dir, td, a.out_dir, timer, with_downstream=not a.no_downstream)
    print({k: v["mean"] for k, v in lab["nll"].items()}, timer.parts, flush=True)


if __name__ == "__main__":
    main()
