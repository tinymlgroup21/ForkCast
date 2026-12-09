"""Reproduction gate: before any production run, our Wanda / SparseGPT on
LLaMA-7B (v1), run under the Wanda paper's own protocol, must match its Table 3 within 1% perplexity;
RTN w4g128 must match AWQ's Table 4 within 1%; GPTQ w4g128 is reported next to AWQ's two GPTQ rows.

  python -m wm.repro_gate fetch     # CPU job: model + C4 train shard 0 + WikiText-2 raw test into the HF cache
  python -m wm.repro_gate run [SETTINGS]   # GPU job, offline; comma list of settings (default all);
                                          # exits non-zero if any gated setting misses its reference

Protocol copied from github.com/locuslab/wanda (lib/data.py, lib/eval.py):
- calibration: 128 windows of 2048 tokens from C4 en train shard 0; python random.seed(0); draw a random
  document until one has > 2048 tokens, then a random window; slow (SentencePiece) tokenizer, as there;
- evaluation: WikiText-2 raw *test* joined with "\n\n", tokenized once, cut into non-overlapping
  2048-token windows (tail dropped), perplexity = exp(mean token NLL).
Weights and matmuls follow the evaluation protocol (docs/evaluation_spec.md) (fp32 weights, tf32 for evaluation), not the paper's fp16.
"""
import gzip
import json
import math
import random
import sys

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download

MODEL, REV = "huggyllama/llama-7b", "4782ad278652c7c71b72204d462d6d01eaaf7549"
C4 = ("allenai/c4", "en/c4-train.00000-of-01024.json.gz")
WT2 = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")
SEQ = 2048
# Table 3 of arXiv 2306.11695v3 (Wanda), LLaMA-7B, WikiText perplexity, fixed calibration set
REF = {"dense": 5.68, "wanda_0.5": 7.26, "sparsegpt_0.5": 7.22, "wanda_2:4": 11.53, "sparsegpt_2:4": 11.00,
       # Table 4 of arXiv 2306.00978v6 (AWQ), LLaMA-7B, INT4 g128. RTN is data-free, so it is a pass / fail check.
       "rtn_4": 5.96}
# GPTQ depends on calibration data and sequence length, which AWQ's Table 4 does not state: reported, not gated.
INFO = {"gptq_4": {"GPTQ-R (reorder)": 5.83}, "gptq_4_noreorder": {"GPTQ (no reorder)": 6.22},
        # AWQ (v3): its own calibration is 128 x 512 tokens of the Pile, ours the gate's C4 set: reported, not gated
        "awq_4": {"AWQ": 5.78}}
ACTIONS = {"wanda_0.5": {"op": "prune", "method": "wanda", "sparsity": 0.5},
           "sparsegpt_0.5": {"op": "prune", "method": "sparsegpt", "sparsity": 0.5},
           "wanda_2:4": {"op": "prune", "method": "wanda", "sparsity": "2:4"},
           "sparsegpt_2:4": {"op": "prune", "method": "sparsegpt", "sparsity": "2:4"},
           "rtn_4": {"op": "quant", "method": "rtn", "bits": 4},
           "gptq_4": {"op": "quant", "method": "gptq", "bits": 4, "act_order": True},
           "gptq_4_noreorder": {"op": "quant", "method": "gptq", "bits": 4, "act_order": False},
           "awq_4": {"op": "quant", "method": "awq", "bits": 4}}
TOL = 0.01


def fetch():
    p = snapshot_download(MODEL, revision=REV, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    print("model", p)
    print("c4", hf_hub_download(*C4, repo_type="dataset"))
    print("wikitext2", hf_hub_download(*WT2, repo_type="dataset"))


def c4_calib(tok):
    with gzip.open(hf_hub_download(*C4, repo_type="dataset"), "rt") as f:
        docs = [json.loads(line)["text"] for line in f]  # file order = load_dataset order
    random.seed(0)
    out = []
    for _ in range(128):
        while True:
            ids = tok(docs[random.randint(0, len(docs) - 1)], return_tensors="pt").input_ids
            if ids.shape[1] > SEQ:
                break
        i = random.randint(0, ids.shape[1] - SEQ - 1)
        out.append(ids[:, i:i + SEQ])
    return torch.cat(out)


def wikitext2_test(tok):
    import pyarrow.parquet as pq
    text = pq.read_table(hf_hub_download(*WT2, repo_type="dataset"), columns=["text"]).column(0).to_pylist()
    ids = tok("\n\n".join(text), return_tensors="pt").input_ids
    n = ids.numel() // SEQ
    return ids[0, : n * SEQ].view(n, SEQ)


@torch.no_grad()
def ppl(model, x, bs=4):
    torch.set_float32_matmul_precision("high")
    tot = 0.0
    for i in range(0, len(x), bs):
        b = x[i:i + bs].cuda()
        logits = model(input_ids=b).logits.float()
        tot += F.cross_entropy(logits[:, :-1].flatten(0, 1), b[:, 1:].flatten(), reduction="sum").item()
    return math.exp(tot / (len(x) * (SEQ - 1)))


def run():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .compress import apply, check
    path = snapshot_download(MODEL, revision=REV, allow_patterns=["*.json", "*.safetensors", "tokenizer*"])
    tok = AutoTokenizer.from_pretrained(path, use_fast=False)
    calib, test = c4_calib(tok), wikitext2_test(tok)
    print(json.dumps({"calib": list(calib.shape), "test_windows": len(test)}), flush=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, device_map={"": 0}, attn_implementation="sdpa")
    model.eval()
    base = {k: v.clone() for k, v in model.state_dict().items()}
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(ACTIONS)
    got = {"dense": ppl(model, test)}
    for name in only:
        a = ACTIONS[name]
        model.load_state_dict(base)
        apply(model, a, calib)
        got[name] = ppl(model, test)
        print(json.dumps({"setting": name, "ppl": round(got[name], 3), "ref": REF.get(name), "info": INFO.get(name),
                          **check(model, a)}), flush=True)
    bad = {k: (round(v, 3), REF[k]) for k, v in got.items() if k in REF and abs(v / REF[k] - 1) > TOL}
    print(json.dumps({"dense": round(got["dense"], 3), "fail": bad}), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    {"fetch": fetch, "run": run}[sys.argv[1]]()
