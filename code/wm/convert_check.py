"""batch 3b: accept a converted DataDecide checkpoint only if it computes what ai2-olmo computes.

  python -m wm.convert_check tokens SNAPSHOT_DIR TOKENS.npy                    # 4 rows x 512 ids of the snapshot's tokenizer
  the olmo environment/bin/python -I data/olmo_ref.py SNAPSHOT_DIR TOKENS.npy REF.npy   # reference (ai2-olmo hf_olmo)
  python -m wm.convert_check compare CONVERTED_DIR TOKENS.npy REF.npy OUT.json # ours (transformers Llama), fp32, CPU

The text is held-out C4 (decoded from the Pythia token rows), re-encoded with the DataDecide tokenizer. Pass: per-token
log-probs within 1e-4 nats everywhere and the same argmax at >= 99.9% of positions (both in fp32 on CPU).
"""
import json
import os
import sys

import numpy as np
import torch

PYTHIA_TOKENS = "llmwm-data/tokens/34884d2eda01"  # Pythia (GPT-NeoX) token dir
PYTHIA_TOK = "hf-cache/hub/models--EleutherAI--pythia-160m/snapshots/50f5173d932e8e61f858120bcb800b97af589f46"


def tokens(src, out, rows=4, n=512):
    from transformers import AutoTokenizer
    a = np.memmap(os.path.join(PYTHIA_TOKENS, "heldout_c4.u32"), dtype=np.uint32, mode="r").reshape(-1, 2048)
    text = AutoTokenizer.from_pretrained(PYTHIA_TOK).batch_decode(a[:rows].astype(np.int64))
    tok = AutoTokenizer.from_pretrained(src)
    ids = np.array([tok(t, add_special_tokens=False)["input_ids"][:n] for t in text], dtype=np.int64)
    assert ids.shape == (rows, n), ids.shape
    np.save(out, ids)
    print("tokens", ids.shape, int(ids.max()))


def compare(conv, toks, ref, out):
    from transformers import AutoModelForCausalLM
    torch.set_float32_matmul_precision("highest")
    model = AutoModelForCausalLM.from_pretrained(conv, dtype=torch.float32).eval()
    x = torch.from_numpy(np.load(toks))
    with torch.no_grad():
        logits = model(input_ids=x).logits.float()
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, x[:, 1:, None])[..., 0].numpy()
    am = logits[:, :-1].argmax(-1).numpy()
    r = np.load(ref)
    d = np.abs(lp - r[0])
    res = {"converted": conv, "positions": int(d.size), "max_abs_logprob_diff": float(d.max()),
           "mean_nll_ours": float(-lp.mean()), "mean_nll_ref": float(-r[0].mean()),
           "argmax_agree": float((am == r[1].astype(np.int64)).mean())}
    res["pass"] = res["max_abs_logprob_diff"] < 1e-4 and res["argmax_agree"] >= 0.999  # a near-tie may flip one argmax
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    {"tokens": tokens, "compare": compare}[sys.argv[1]](*sys.argv[2:])
