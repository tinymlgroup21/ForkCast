"""cross-check items 3-4: what the compression actions touch, per registered parent.

  python -m wm.coverage OUT.json      # CPU job: builds each architecture on the meta device (no weights)

Per architecture (repo + revision): the weights of the nn.Linear modules inside the decoder blocks, found exactly as
wm.compress finds them (decoder_layers, _linears), i.e. what Wanda, SparseGPT and magnitude prune and RTN and GPTQ
quantize; all parameters (embeddings, an untied LM head, norms, biases; tied weights counted once); the covered share;
and the linear layers whose input width is not a multiple of the quantization group (128), where the last group is
ragged (its own scale and zero point over the remaining columns).
"""
import json
import os
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from .common import decoder_layers
from .compress import _linears

REPO = "."
GROUP = 128


def arch(repo, rev):
    try:
        cfg = AutoConfig.from_pretrained(repo, revision=rev, local_files_only=True)
    except Exception:
        # not downloaded yet: read config.json into memory, never into the HF cache (a cached config alone would make
        # wm.sched take the parent for downloaded); gated repos stay unavailable without a token
        import urllib.request
        try:
            with urllib.request.urlopen(f"https://huggingface.co/{repo}/resolve/{rev}/config.json", timeout=60) as r:
                d = json.load(r)
            cfg = AutoConfig.for_model(d.pop("model_type"), **d)
        except Exception as e:
            return {"error": f"{type(e).__name__}: config not available"}
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    lins = [(f"{i}.{n}", m) for i, layer in enumerate(decoder_layers(model)) for n, m in _linears(layer).items()]
    covered = sum(m.weight.numel() for _, m in lins)
    total = sum(p.numel() for p in model.parameters())
    ragged = sorted({n.split(".", 1)[1] + f" (in {m.in_features})" for n, m in lins if m.in_features % GROUP})
    return {"model_type": cfg.model_type, "covered_params": covered, "total_params": total, "covered_share": covered / total,
            "ragged_last_group": ragged, "tied_embeddings": bool(getattr(cfg, "tie_word_embeddings", False))}


def main(out):
    reg = json.load(open(os.path.join(REPO, "plan", "parents.json")))
    cache, res = {}, {}
    for p in reg:
        k = (p["repo"], p["revision"])
        if k not in cache:
            cache[k] = arch(*k)
            print(p["id"], json.dumps(cache[k])[:300], flush=True)
        res[p["id"]] = cache[k]
    json.dump(res, open(out, "w"), indent=1)
    shares = sorted({(v.get("model_type"), round(v["covered_share"], 3)) for v in res.values() if "covered_share" in v})
    print("model_type / covered share:", shares)


if __name__ == "__main__":
    main(sys.argv[1])
