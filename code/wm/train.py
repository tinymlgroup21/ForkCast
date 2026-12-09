"""Training actions: full fine-tune and continued pretraining (kind "ft" / "cpt") and LoRA (kind "lora").

  torchrun --nproc_per_node N -m wm.train PARENT_DIR OUT_DIR 'ACTION_JSON' [--no-labels]

ACTION_JSON: {"op": "train", "kind": "ft" | "cpt" | "lora", "budget": B fraction (0.5, 1, 2, ...),
              "slot": k, "lr": peak LR, "rank": LoRA rank, "keep_mask": bool, "micro_batch": rows per GPU}
The learning rate is resolved by the caller from the evaluation protocol (docs/evaluation_spec.md); ft and cpt differ only in it.

Protocol:
- data: the train split; slot k = rows [k*65,536, (k+1)*65,536) under a fixed permutation seeded by k, so B/2
  reads the first half of B's data in the same order and siblings read identical data; budget 2 reads slots k, k+1;
- one step = 256 rows x 2048 tokens (512k tokens), the same rows in the same order whatever the GPU count;
- AdamW betas (0.9, 0.95), eps 1e-8, no weight decay, grad-norm clip 1.0, linear warm-up over 16 steps then
  constant LR; LoRA alpha = 2 x rank, no dropout, all linear layers;
- fp32 master weights, bf16 compute (FSDP2), gradient checkpointing;
- keep_mask: zeros of the parent (an earlier prune) are re-imposed after every optimizer step (ft / cpt) and on
  the merged weights (lora), so the sparsity pattern is preserved exactly;
- the result is stored in the root's dtype (parameters rounded, buffers untouched). On one GPU the node is
  labelled in the same job; with more GPUs the caller submits a 1-GPU label job, so no GPU sits idle.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist

from .common import Timer, decoder_layers, load_model, stored_dtype, text_config, token_dir, write_json

T = 2048
ROWS_PER_STEP = 256
SLOT_ROWS = 256 * ROWS_PER_STEP  # one B budget
WARMUP = 16


def lr_at(s, steps, peak, schedule="constant"):
    """LR of step s (0-based): linear warm-up over WARMUP steps, then constant (v1) or cosine decay to 0 over the
    budget. The LR would reach 0 one step after the last."""
    if s < WARMUP:
        return peak * (s + 1) / WARMUP
    if schedule == "cosine":
        return peak * 0.5 * (1 + math.cos(math.pi * (s - WARMUP + 1) / (steps - WARMUP + 1)))
    if schedule != "constant":
        raise ValueError(f"unknown schedule {schedule!r}")
    return peak


assert lr_at(15, 256, 1.0) == 1.0 and lr_at(255, 256, 1.0) == 1.0 and lr_at(0, 256, 1.0) == 1 / 16
assert lr_at(15, 256, 1.0, "cosine") == 1.0 and 0 < lr_at(255, 256, 1.0, "cosine") < 1e-4
assert abs(lr_at(136, 257, 1.0, "cosine") - 0.5) < 1e-12  # half-way through the decay (241 decay steps)


def data_order(td, slot, budget):
    """Row indices of the train split for this action, in the order they are consumed."""
    steps = int(round(256 * budget))
    need, order, k = steps * ROWS_PER_STEP, [], slot
    while len(order) < need:
        order.extend((np.random.default_rng(k).permutation(SLOT_ROWS) + k * SLOT_ROWS).tolist())
        k += 1
    order = np.asarray(order[:need], dtype=np.int64)
    mm = np.memmap(os.path.join(td, "train.u32"), dtype=np.uint32, mode="r").reshape(-1, T)
    if order.max() >= len(mm):
        raise ValueError(f"train split has {len(mm)} rows; slot {slot} x budget {budget} needs {order.max() + 1}")
    return mm, order, steps


def linear_weights(model):
    return [m.weight for l in decoder_layers(model) for m in l.modules() if isinstance(m, torch.nn.Linear)]


def zero_fraction(model):
    ws = linear_weights(model)
    return sum((w == 0).sum().item() for w in ws) / sum(w.numel() for w in ws)


def merge_lora(sd, alpha_over_r):
    """peft full state dict -> plain HF state dict with W + (alpha / r) B A folded in."""
    out, pre = {}, "base_model.model."
    for k, v in sd.items():
        if ".lora_" in k:
            continue
        name = k[len(pre):] if k.startswith(pre) else k
        if ".base_layer." in name:
            mod = k.replace(".base_layer.weight", "").replace(".base_layer.bias", "")
            name = name.replace(".base_layer", "")
            if k.endswith(".base_layer.weight"):
                a, b = sd[mod + ".lora_A.default.weight"], sd[mod + ".lora_B.default.weight"]
                v = v + alpha_over_r * (b.float() @ a.float())
        out[name] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parent_dir")
    ap.add_argument("out_dir")
    ap.add_argument("action")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--no-downstream", action="store_true")
    ap.add_argument("--resave", action="store_true", help="the checkpoint again for a child registered later (#42 / #47): "
                    "node.json and train_log.jsonl of the first run stay, this run writes resave_* and labels the rebuilt "
                    "model on the NLL sets, a replicate pair of the first run (resave_labels.json, #48)")
    ap.add_argument("--recheck", action="store_true", help="#48: train a done node again, nothing stored but recheck_* and "
                    "its NLL sets against the stored ones (resave_labels.json)")
    a = ap.parse_args()
    act = json.loads(a.action)
    kind, lora = act["kind"], act["kind"] == "lora"
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    timer = Timer(gpus=world)
    td, sd_dtype = token_dir(a.parent_dir), stored_dtype(a.parent_dir)
    mb = act["micro_batch"]
    vocab = json.load(open(os.path.join(a.parent_dir, "config.json"))).get("vocab_size") or 0
    if vocab > 200_000:  # BLOOM (250,880): 16 x 2048 fp32 logits are 33 GB, out of memory; same rows per step
        mb = act["micro_batch"] = min(mb, 4)
    if ROWS_PER_STEP % (world * mb):
        raise ValueError(f"256 rows per step not divisible by {world} GPUs x micro-batch {mb}")
    accum = ROWS_PER_STEP // (world * mb)
    mm, order, steps = data_order(td, act["slot"], act["budget"])
    memlog = os.environ.get("LLMWM_MEMLOG") == "1" and rank == 0

    def mem(tag):
        if memlog:
            print(json.dumps({"mem": tag, "alloc_gb": round(torch.cuda.memory_allocated() / 2**30, 2),
                              "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}), flush=True)

    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    with timer("load"):
        torch.manual_seed(act.get("seed", 0))  # identical LoRA init on every rank (FSDP2 shards local copies)
        # Plain PyTorch path only. With the HF-hub kernels (liger RMSNorm / rotary) Qwen3-0.6B trained 1.6x faster
        # but wrongly: on the same first batch the grad norm was 12% lower and the loss rose over 16 steps while the
        # plain path's fell. Re-enable only after a gradient-equivalence test passes.
        hf, kernels = load_model(a.parent_dir, torch.float32, device=f"cuda:{local}"), False
        mem("loaded fp32")
        z0 = zero_fraction(hf)
        if act.get("keep_mask") and z0 < 0.25:
            raise ValueError(f"keep_mask set but the parent is only {z0:.3f} sparse")
        hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if lora:
            from peft import LoraConfig, get_peft_model
            r = act["rank"]
            hf.enable_input_require_grads()
            model = get_peft_model(hf, LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.0, target_modules="all-linear"))
        else:
            model = hf
        model.train()
        from .fast import apply_fast
        fast = apply_fast(hf, decoder_layers(hf))  # LLMWM_FAST; [] = plain path (wm/fast.py)
        # OLMo-1 (v3) computes RoPE in fp32 on purpose; FSDP's cast of the layers' floating inputs made it bf16 in
        # the forward but not in the checkpoint's recompute, so OLMo keeps its fp32 inputs.
        # OLMo-2, Olmo 3 and ERNIE 4.5 return fp32 RoPE too; every other family's are already bf16,
        # so the cast does nothing there.
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                  cast_forward_inputs=text_config(hf).model_type not in ("olmo", "olmo2", "olmo3", "ernie4_5"))
        for layer in decoder_layers(hf):
            fully_shard(layer, mp_policy=mp)
        fully_shard(model, mp_policy=mp)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=act["lr"], betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
        mem("sharded + optimizer")
        masks = []
        if act.get("keep_mask") and not lora:
            masks = [(w, w.to_local() != 0) for w in linear_weights(hf)]

    log, lr_integral = [], 0.0
    per_rank = ROWS_PER_STEP // world
    with timer("train"):
        for s in range(steps):
            lr = lr_at(s, steps, act["lr"], act.get("schedule", "constant"))
            for g in opt.param_groups:
                g["lr"] = lr
            mine = order[s * ROWS_PER_STEP + rank * per_rank: s * ROWS_PER_STEP + (rank + 1) * per_rank]
            tot = torch.zeros((), device="cuda")
            for j in range(accum):
                x = torch.from_numpy(np.asarray(mm[np.sort(mine[j * mb:(j + 1) * mb])], dtype=np.int64)).cuda()
                loss = model(input_ids=x, labels=x).loss / accum
                loss.backward()
                tot += loss.detach()
                if s == 0:
                    mem(f"step 0 backward {j}")
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if s == 0:
                mem("step 0 after optimizer")
            with torch.no_grad():
                for w, m in masks:
                    w.to_local().mul_(m)
            lr_integral += lr
            dist.all_reduce(tot)  # logged every step (the loss curve shows a blow-up)
            gnv = gn.full_tensor().item() if hasattr(gn, "full_tensor") else float(gn)
            log.append({"step": s, "loss": round(tot.item() / world, 5), "lr": lr, "grad_norm": round(gnv, 4)})
            if rank == 0 and (s % 16 == 0 or s == steps - 1):
                print(json.dumps(log[-1]), flush=True)

    from .fast import restore
    restore()  # labels below run on the reference path
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    with timer("save"):
        full = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        node, skel = None, None
        if rank == 0:
            if lora:
                full = merge_lora(full, 2.0)
            skel = load_model(a.parent_dir, torch.float32, device="cpu")
            missing, unexpected = skel.load_state_dict(full, strict=False)
            if unexpected or [k for k in missing if not k.endswith("lm_head.weight")]:
                raise RuntimeError(f"state dict mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
            if act.get("keep_mask"):
                ref = load_model(a.parent_dir, torch.float32, device="cpu")
                for w, w0 in zip(linear_weights(skel), linear_weights(ref)):
                    w.data.mul_(w0.data != 0)
                del ref
            for p in skel.parameters():  # stored precision (the root's): parameters only
                p.data = p.data.to(sd_dtype)
            ck = os.path.join(a.out_dir, "ckpt")
            if not a.recheck:  # a recheck stores nothing but its check
                skel.save_pretrained(ck, safe_serialization=True)
                from transformers import AutoTokenizer
                AutoTokenizer.from_pretrained(a.parent_dir).save_pretrained(ck)
            for p in skel.parameters():
                p.data = p.data.float()
            node = {"parent": a.parent_dir, "action": act, "ckpt": None if a.recheck else ck, "stored_dtype": str(sd_dtype).replace("torch.", ""),
                    "steps": steps, "tokens": steps * ROWS_PER_STEP * T, "lr_integral": lr_integral,
                    "world_size": world, "accum": accum, "final_loss": log[-1]["loss"], "train_kernels": kernels, "train_fast": fast,
                    "check": {"zero_fraction_parent": z0, "zero_fraction": zero_fraction(skel)}}
            os.makedirs(a.out_dir, exist_ok=True)
            pre = "recheck_" if a.recheck else "resave_" if a.resave else ""
            if not (a.resave and os.path.exists(os.path.join(a.out_dir, "resave_node.json"))):  # the first resave stays
                with open(os.path.join(a.out_dir, pre + "train_log.jsonl"), "w") as f:
                    f.writelines(json.dumps(r) + "\n" for r in log)
                if pre:  # written before the check: its time is the resave's (wm.dataset.prefix_rebuilt)
                    write_json(os.path.join(a.out_dir, pre + "node.json"), {**node, "gpu_seconds": timer.parts})
    del model, opt, full
    torch.cuda.empty_cache()
    dist.barrier()
    if rank == 0 and (a.resave or a.recheck):  # the rebuilt model labelled again (NLL sets), a replicate pair
        from .run_labels import resave_check
        r = resave_check(skel.to("cuda"), td, a.out_dir, "train", timer, recheck=a.recheck)
        print(json.dumps({"resaved": node["ckpt"], "recheck": a.recheck, "identical": r["identical"]}), flush=True)
    elif rank == 0:
        if world == 1 and not a.no_labels:
            from .run_labels import label
            lab = label(skel.to("cuda"), a.parent_dir, td, a.out_dir, timer, with_downstream=not a.no_downstream)
            node["labelled"] = True
            node["nll"] = {k: v["mean"] for k, v in lab["nll"].items()}
        node["gpu_seconds"] = timer.parts
        write_json(os.path.join(a.out_dir, "node.json"), node)
        print(json.dumps({"check": node["check"], "final_loss": node["final_loss"], "nll": node.get("nll"),
                          "gpu_seconds": timer.parts}), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
