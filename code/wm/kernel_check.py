"""Gradient-equivalence check of the HF-hub training kernels against the plain PyTorch path.

  LLMWM_MOD=wm.kernel_check sbatch -J llmwm_kcheck a batch job 1 MODEL_DIR...

1. Unit checks (random inputs, fp32 and bf16): hub rotary (kernels-community/rotary v2) and LigerRMSNorm
   (kernels-community/liger-kernels v3) against the reference math: forward max error, gradient cosine.
   Also fixed_rope: the same CUDA op wrapped in an autograd function whose backward is the inverse rotation.
2. One training micro-batch through FSDP2 (bf16 compute, fp32 master) with activation checkpointing, as wm.train
   runs it, per Qwen3 model: plain, plain again (noise floor), all hub kernels (transformers' default mapping),
   liger RMSNorm kernelized for training, fixed_rope, both, torch.compile of every decoder layer.
   REF=fp32: compare plain bf16 and the fast paths with a strict-fp32 gradient instead.
   Loss, grad norm, cosine of each parameter group's gradient to the first plain run, fwd+bwd seconds per step.
"""
import json
import os
import sys
import time

import torch
import torch.distributed as dist

from .common import decoder_layers, rows, token_dir
from .fast import fixed_rope

GROUPS = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "mlp", "layernorm", "embed", "norm")


def rope_ref(q, k, cos, sin):
    half = lambda x: torch.cat((-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]), -1)
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + half(q) * sin, k * cos + half(k) * sin


def cos_sim(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten().double(), b.flatten().double(), dim=0).item()


def unit():
    from kernels import get_kernel
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    rot = get_kernel("kernels-community/rotary", version=2)
    liger = get_kernel("kernels-community/liger-kernels", version=3)
    out = {}
    for dt in (torch.float32, torch.bfloat16):
        torch.manual_seed(0)
        B, T, D = 2, 256, 128
        q0, k0 = torch.randn(B, 16, T, D, device="cuda", dtype=dt), torch.randn(B, 8, T, D, device="cuda", dtype=dt)
        f = torch.arange(T, device="cuda")[:, None] * (1e6 ** (-torch.arange(0, D, 2, device="cuda") / D))[None]
        emb = torch.cat((f, f), -1)[None].expand(B, T, D)
        cos, sin = emb.cos().to(dt), emb.sin().to(dt)
        gq, gk = torch.randn_like(q0), torch.randn_like(k0)
        res = []
        for fn in (rope_ref, rot.apply_rotary_transformers, fixed_rope(rot)):
            q, k = q0.clone().requires_grad_(), k0.clone().requires_grad_()
            a, b = fn(q, k, cos, sin)
            ((a * gq).sum() + (b * gk).sum()).backward()
            res.append((a.detach(), b.detach(), q.grad, k.grad))
        (a0, b0, dq0, dk0) = res[0]
        for tag, (a1, b1, dq1, dk1) in zip(("rotary_hub", "rotary_fixed"), res[1:]):
            out[f"{tag}_{dt}"] = {"fwd_max_err": max((a0 - a1).abs().max().item(), (b0 - b1).abs().max().item()),
                                  "grad_q_cos": cos_sim(dq0, dq1), "grad_k_cos": cos_sim(dk0, dk1),
                                  "grad_q_rel_err": ((dq0 - dq1).float().norm() / dq0.float().norm()).item()}
        norm = Qwen3RMSNorm(1024, eps=1e-6).cuda().to(dt)
        with torch.no_grad():
            norm.weight.uniform_(0.5, 1.5)
        x0, gy = torch.randn(4, 512, 1024, device="cuda", dtype=dt), torch.randn(4, 512, 1024, device="cuda", dtype=dt)
        res = []
        for fwd in (Qwen3RMSNorm.forward, liger.layers.LigerRMSNorm.forward):
            norm.weight.grad = None
            x = x0.clone().requires_grad_()
            y = fwd(norm, x)
            (y * gy).sum().backward()
            res.append((y.detach(), x.grad, norm.weight.grad.clone()))
        (y0, dx0, dw0), (y1, dx1, dw1) = res
        out[f"rmsnorm_{dt}"] = {"fwd_max_err": (y0 - y1).abs().max().item(), "grad_x_cos": cos_sim(dx0, dx1),
                                "grad_w_cos": cos_sim(dw0, dw1),
                                "grad_x_rel_err": ((dx0 - dx1).float().norm() / dx0.float().norm()).item()}
        print(json.dumps({f"unit_{dt}": {k: v for k, v in out.items() if str(dt) in k}}), flush=True)
    return out


def e2e(model_dir):
    from kernels import LayerRepository, Mode, get_kernel, kernelize, use_kernel_mapping
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoModelForCausalLM
    import transformers.models.qwen3.modeling_qwen3 as mq
    x = rows(token_dir(model_dir), "train", 0, 8).cuda()
    liger = {"RMSNorm": {"cuda": {Mode.TRAINING: LayerRepository(repo_id="kernels-community/liger-kernels",
                                                                  layer_name="LigerRMSNorm", version=3)}}}
    rot, orig_rope = get_kernel("kernels-community/rotary", version=2), mq.apply_rotary_pos_emb
    # The first config is the reference. REF=fp32: strict fp32 compute (no TF32), so every bf16 path is compared
    # with the exact gradient; otherwise the plain bf16 path, as in round 2.
    if os.environ.get("REF") == "fp32":
        configs = {"fp32_ref": {"fp32": True}, "plain": {}, "rmsnorm_kernel": {"rms": True},
                   "rmsnorm_kernel+fixed_rope": {"rms": True, "rope": True}, "compile": {"compile": True}}
    else:
        configs = {"plain": {}, "plain_again": {}, "all_hub_kernels": {"hub": True}, "rmsnorm_kernel": {"rms": True},
                   "fixed_rope": {"rope": True}, "rmsnorm_kernel+fixed_rope": {"rms": True, "rope": True},
                   "compile": {"compile": True}}
    ref, out = None, {}
    for name, c in configs.items():
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = not c.get("fp32")
        mp = MixedPrecisionPolicy(param_dtype=torch.float32 if c.get("fp32") else torch.bfloat16, reduce_dtype=torch.float32)
        m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, device_map={"": "cuda"},
                                                 attn_implementation="sdpa", use_kernels=c.get("hub", False))
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m.train()
        if c.get("rms"):
            with use_kernel_mapping(liger, inherit_mapping=False):
                kernelize(m, mode=Mode.TRAINING, device="cuda")
        rope = fixed_rope(rot) if c.get("rope") else orig_rope
        mq.apply_rotary_pos_emb = rope
        for layer in decoder_layers(m):
            if c.get("compile"):
                layer.compile(dynamic=False)
            fully_shard(layer, mp_policy=mp)
        fully_shard(m, mp_policy=mp)
        loss = m(input_ids=x, labels=x).loss
        loss.backward()
        g = {n: p.grad.to_local().detach().float().cpu() for n, p in m.named_parameters() if p.grad is not None}
        times = []
        for _ in range(6):
            m.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            t = time.time()
            m(input_ids=x, labels=x).loss.backward()
            torch.cuda.synchronize()
            times.append(time.time() - t)
        rec = {"loss": round(loss.item(), 6), "sec_per_step": round(sorted(times[1:])[2], 4),
               "rmsnorm_kernelized": getattr(m.model.norm.forward, "__func__", None) is not mq.Qwen3RMSNorm.forward,
               "fixed_rope_calls": getattr(rope, "calls", None),
               "grad_norm": round(sum(v.double().pow(2).sum() for v in g.values()).sqrt().item(), 6)}
        if ref is None:
            ref = g
        else:
            groups = {}
            for n, v in g.items():
                a, b = groups.setdefault(next((s for s in GROUPS if s in n), "other"), ([], []))
                a.append(ref[n].flatten())
                b.append(v.flatten())
            rec["grad_cos_to_ref"] = {k: round(cos_sim(torch.cat(a), torch.cat(b)), 6) for k, (a, b) in groups.items()}
            rec["grad_rel_err_to_ref"] = {k: round(((torch.cat(a) - torch.cat(b)).norm() / torch.cat(a).norm()).item(), 5)
                                          for k, (a, b) in groups.items()}
        out[name] = rec
        print(json.dumps({name: rec}), flush=True)
        mq.apply_rotary_pos_emb = orig_rope
        del m, g
        torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    dist.init_process_group("nccl")
    torch.cuda.set_device(0)
    res = {"unit": unit()}
    for md in sys.argv[1:]:
        print(json.dumps({"model": md}), flush=True)
        res[md.split("models--")[1].split("/")[0]] = e2e(md)
    print(json.dumps(res, indent=1), flush=True)
    dist.destroy_process_group()
