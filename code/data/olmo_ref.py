"""batch 3b, reference side of wm.convert_check: per-token log-probs of a DataDecide checkpoint from ai2-olmo's own
hf_olmo implementation, in fp32 on CPU. Runs in the olmo environment with -I and imports nothing from the project.

  the olmo environment/bin/python -I data/olmo_ref.py SNAPSHOT_DIR TOKENS.npy OUT.npy
"""
import sys

import numpy as np
import torch
from hf_olmo import OLMoForCausalLM


def main(src, tokens, out):
    torch.manual_seed(0)
    model = OLMoForCausalLM.from_pretrained(src, torch_dtype=torch.float32).eval()
    x = torch.from_numpy(np.load(tokens).astype(np.int64))
    with torch.no_grad():
        logits = model(input_ids=x).logits.float()
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, x[:, 1:, None])[..., 0]
    np.save(out, np.stack([lp.numpy(), logits[:, :-1].argmax(-1).numpy().astype(np.float32)]))
    print("reference", src, tuple(x.shape), float(-lp.mean()))


if __name__ == "__main__":
    main(*sys.argv[1:])
