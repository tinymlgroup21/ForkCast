"""Fast training paths, selected with LLMWM_FAST (unset = plain PyTorch, the path every phase-1 label used).

  rms      liger RMSNorm (kernels-community/liger-kernels v3), kernelized for training
  rope     the hub rotary CUDA op wrapped with a correct backward (the hub wrapper's backward ignores the rotation:
           gradient cosine 0.62 to the reference, wm/kernel_check.py); rotate-half families only, never GPT-NeoX
  compile  torch.compile of every decoder layer
e.g. LLMWM_FAST=rms,rope. Gradient error to a strict-fp32 gradient and speed per path: wm/kernel_check.py.
A path is used for labels only after a full training action matches the plain path within rerun noise.
"""
import importlib
import os

import torch

ROPE_FAMILIES = ("qwen3", "llama", "olmo2", "olmo3")
_ORIG = {}  # module -> original apply_rotary_pos_emb, put back by restore


def fixed_rope(rot):
    """apply_rotary_pos_emb on the hub rotary op, with backward = the inverse rotation (conj=True)."""
    class Rope(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, cos, sin):
            ctx.save_for_backward(cos, sin)
            y, h = x.clone(memory_format=torch.contiguous_format), x.shape[-1] // 2
            rot.apply_rotary(y[..., :h], y[..., h:], cos, sin, y[..., :h], y[..., h:], False)
            return y

        @staticmethod
        def backward(ctx, dy):
            cos, sin = ctx.saved_tensors
            dx, h = dy.clone(memory_format=torch.contiguous_format), dy.shape[-1] // 2
            rot.apply_rotary(dx[..., :h], dx[..., h:], cos, sin, dx[..., :h], dx[..., h:], True)
            return dx, None, None

    def apply(q, k, cos, sin, unsqueeze_dim=1):
        apply.calls += 1
        h = q.shape[-1] // 2
        cos, sin = cos.unsqueeze(unsqueeze_dim)[..., :h], sin.unsqueeze(unsqueeze_dim)[..., :h]
        return Rope.apply(q, cos, sin), Rope.apply(k, cos, sin)
    apply.calls = 0
    return apply


def apply_fast(model, layers, mode=None):
    """Apply the paths named in mode (default LLMWM_FAST) to an HF causal LM in train mode, before FSDP wrapping.
    Returns the list of paths applied (recorded in node.json)."""
    mode = os.environ.get("LLMWM_FAST", "") if mode is None else mode
    paths = [m for m in mode.split(",") if m]
    mtype = model.config.model_type
    if "rms" in paths:
        from kernels import LayerRepository, Mode, kernelize, use_kernel_mapping
        rep = LayerRepository(repo_id="kernels-community/liger-kernels", layer_name="LigerRMSNorm", version=3)
        with use_kernel_mapping({"RMSNorm": {"cuda": {Mode.TRAINING: rep}}}, inherit_mapping=False):
            kernelize(model, mode=Mode.TRAINING, device="cuda")
    if "rope" in paths:
        if mtype not in ROPE_FAMILIES:
            raise ValueError(f"rope path is for rotate-half families {ROPE_FAMILIES}, not {mtype}")
        from kernels import get_kernel
        mod = importlib.import_module(f"transformers.models.{mtype}.modeling_{mtype}")
        _ORIG.setdefault(mod, mod.apply_rotary_pos_emb)
        mod.apply_rotary_pos_emb = fixed_rope(get_kernel("kernels-community/rotary", version=2))
    if "compile" in paths:
        for layer in layers:
            layer.compile(dynamic=False)
    return paths


def restore():
    """Undo the process-wide rope patch (labels are always computed on the reference path)."""
    for mod, f in _ORIG.items():
        mod.apply_rotary_pos_emb = f
    _ORIG.clear()
