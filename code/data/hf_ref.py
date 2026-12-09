"""(round 4), reference side of wm.logit_check: per-token log-probs of a checkpoint from the implementation it was
released with (transformers 4.46.3 in the olmo environment), on CPU, eager attention. Runs with -I and imports nothing
from the project.

  the olmo environment/bin/python -I data/hf_ref.py SNAPSHOT_DIR TOKENS.npy OUT.npy DTYPE [CODE.json EXTRA_DIR]

Without CODE.json the checkpoint loads natively (e.g. Kanana-1.5: `llama`, saved by transformers 4.46.3). With it,
trust_remote_code is set, and only if every *.py file of the snapshot has the sha256 listed in CODE.json (the files
that were read before this run; InternLM2.5); EXTRA_DIR is appended to sys.path for pure-Python packages the remote code
imports and this venv lacks (einops). OUT.npy = [log-prob of each next token, argmax], shape (2, rows, n - 1).
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch


def main(src, tokens, out, dtype, code=None, extra=None):
    remote = code is not None
    if remote:
        want = json.load(open(code))
        have = {f: hashlib.sha256(open(os.path.join(src, f), "rb").read()).hexdigest() for f in os.listdir(src) if f.endswith(".py")}
        assert have == want, f"remote code differs from the files that were read: {sorted(set(have.items()) ^ set(want.items()))}"
        if extra:
            sys.path.append(extra)
    from transformers import AutoModelForCausalLM
    import transformers
    torch.manual_seed(0)
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    dt = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=dt, trust_remote_code=remote, attn_implementation="eager").eval()
    x = torch.from_numpy(np.load(tokens).astype(np.int64))
    with torch.no_grad():
        logits = model(input_ids=x, use_cache=False).logits.float()
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, x[:, 1:, None])[..., 0]
    np.save(out, np.stack([lp.numpy(), logits[:, :-1].argmax(-1).numpy().astype(np.float32)]))
    print(json.dumps({"reference": src, "class": type(model).__name__, "module": type(model).__module__, "dtype": dtype,
                      "transformers": transformers.__version__, "torch": torch.__version__, "remote_code": remote,
                      "shape": list(x.shape), "mean_nll": float(-lp.mean())}))


if __name__ == "__main__":
    main(*sys.argv[1:])
