"""load-and-generate smoke test of a native candidate in transformers 5.17 (no remote code) before it is
registered. Reads no label set: the prompts are written here and the text is data/logit_check_text.txt.

  python -m wm.smoke_check MODEL_DIR OUT.json [DTYPE]      # CPU job

Records the config / model / tokenizer classes (trust_remote_code is never set), whether the tokenizer adds BOS by
default, round trips of an English and a rare-character probe, greedy continuations of three prompts, and the mean NLL
of the four passages of the check text with the BOS framing (a sanity number for the code path, not a label).
"""
import json
import os
import sys

import torch

from .logit_check import make_rows

PROMPTS = ["The footbridge across the river was finally finished, and on the first morning",
           "Water boils at a lower temperature on a high mountain because",
           "def mean(values):\n    \"\"\"Return the arithmetic mean of a list of numbers.\"\"\"\n"]
PROBES = ["The quick brown fox jumps over the lazy dog, twice.", "Ünïcödé café: naïve; 漢字テスト 한국어 😀 ∮ ⊗ ﬁ ½"]


def main(model_dir, out, dtype="float32"):
    from transformers import AutoConfig, AutoTokenizer
    from .common import load_model
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    cfg = AutoConfig.from_pretrained(model_dir)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = load_model(model_dir, getattr(torch, dtype), device="cpu").eval()
    res = {"model_dir": model_dir, "config_class": type(cfg).__name__, "model_type": cfg.model_type,
           "model_class": type(model).__name__, "model_module": type(model).__module__, "attn": model.config._attn_implementation,
           "params": sum(p.numel() for p in model.parameters()), "tokenizer_class": type(tok).__name__,
           "bos_token": tok.bos_token, "eos_token": tok.eos_token, "hello_world_ids": tok("Hello world")["input_ids"]}
    res["roundtrip"] = [tok.decode(tok(p, add_special_tokens=False)["input_ids"]) == p for p in PROBES]
    gens = []
    for p in PROMPTS:
        enc = tok(p, return_tensors="pt")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
        gens.append({"prompt": p, "continuation": tok.decode(g[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)})
    res["generations"] = gens
    x, adds_bos = make_rows(tok, 256)
    x = torch.from_numpy(x)
    with torch.no_grad():
        logits = model(input_ids=x).logits.float()
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, x[:, 1:, None])[..., 0]
    res.update({"adds_bos_by_default": adds_bos, "check_text_rows": list(x.shape), "check_text_mean_nll": float(-lp.mean()),
                "check_text_nll_per_passage": [float(v) for v in -lp.mean(1)]})
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
