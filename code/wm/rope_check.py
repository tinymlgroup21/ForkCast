"""Tri-1.9B's card says RoPE theta 100,000, its config 10,000 at every commit. Mean NLL of the root on 32 val_fwe
rows (validation only, never a label; the root is no unit) with the shipped config and with the card's theta,
before any of its labels: the parent is labelled as shipped unless the card's theta is clearly the trained one.

  python -m wm.rope_check MODEL_DIR THETA     # 1-GPU job
"""
import json
import sys

import torch

from .common import load_model, rows, token_dir
from .labels import token_nll


def main(path, theta):
    x = rows(token_dir(path), "val_fwe", 0, 32)
    model = load_model(path, torch.float32)
    model.eval()
    rot = model.model.rotary_emb
    shipped = rot.inv_freq.clone()
    dim = 2 * shipped.numel()
    res = {"shipped_theta_nll": token_nll(model, x).mean().item()}
    new = 1.0 / (float(theta) ** (torch.arange(0, dim, 2, dtype=torch.float32, device=shipped.device) / dim))
    rot.inv_freq = new
    if hasattr(rot, "original_inv_freq"):
        rot.original_inv_freq = new
    res[f"theta_{theta}_nll"] = token_nll(model, x).mean().item()
    res["head_dim"] = dim
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
