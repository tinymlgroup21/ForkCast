"""LoRA fine-tuning of the ForkCast base model (build prompt section 3, `fit`).

Run as a subprocess by `forkcast_eval.methods.forkcast`, so that the GPU memory
is free again when the process exits and the inference engine loads:

    python -m forkcast_eval.methods.forkcast_train SPEC.json

The loop follows `train()` of code/wm/predictor.py with LoRA in place of FSDP2
sharding: loss on the target tokens only, AdamW with betas 0.9 and 0.95 and no
weight decay, a learning rate constant after a warm-up of one thirtieth of the
steps, a global batch of 64 examples, gradient clipping at 1, a fixed shuffle
seed, every example refused when it does not fit `max_len`. The adapter is saved
after every epoch under OUT_DIR/ep<k>/ and the log goes to OUT_DIR/train_log.json.

`torch`, `transformers` and `peft` are imported inside `main`, so the module
imports anywhere; the pure helpers are tested on the fixture.
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_SPEC: dict[str, Any] = {
    "model": "Qwen/Qwen3.5-9B",
    "revision": None,
    "adaptation": "lora",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.0,
    "dtype": "bfloat16",
    "epochs": 3,
    "lr": 1e-4,
    "global_batch": 64,
    "micro_batch": 8,
    "warmup_divisor": 30,
    "grad_clip": 1.0,
    "max_len": 2048,
    "seed": 0,
    "max_steps": None,
    "gradient_checkpointing": True,
}


def lr_at(step: int, steps: int, lr: float, warmup_divisor: int = 30) -> float:
    """Linear warm-up over `steps // warmup_divisor` steps (at least 1), then constant."""
    warm = max(1, steps // warmup_divisor)
    return lr * min(1.0, (step + 1) / warm)


def encode(tok, prompt: str, target: str, eos_id: int, max_len: int, name: str) -> tuple[list[int], list[int]]:
    """Prompt ids then target ids and the end token; labels mask the prompt. Refuses
    an example over `max_len`, naming it, as `_encode` of the team's predictor does."""
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(target, add_special_tokens=False)["input_ids"] + [eos_id]
    if len(p) + len(t) > max_len:
        raise ValueError(f"example {name} is {len(p) + len(t)} tokens, over max_len {max_len} (never cut)")
    return p + t, [-100] * len(p) + t


def batches(order: list[int], global_batch: int) -> list[list[int]]:
    """Whole global batches only, as the team's loop (the remainder of an epoch is dropped)."""
    return [order[b0:b0 + global_batch] for b0 in range(0, len(order) - global_batch + 1, global_batch)]


def plan(n_examples: int, epochs: int, global_batch: int, max_steps: int | None) -> int:
    """Number of optimizer steps the run will take."""
    steps = epochs * (n_examples // global_batch)
    if max_steps is not None:
        steps = min(steps, int(max_steps))
    return steps


def decoder_layers(model):
    """As code/wm/common.py decoder_layers(): the list of decoder blocks of any family."""
    for path in ("model.language_model.layers", "model.layers", "gpt_neox.layers", "model.decoder.layers", "transformer.h"):
        x = model
        try:
            for a in path.split("."):
                x = getattr(x, a)
            return x
        except AttributeError:
            continue
    raise ValueError(f"no decoder-layer list in {type(model).__name__}")


def linear_module_names(model) -> list[str]:
    """Full names of every linear layer inside the decoder blocks (attention and MLP),
    the LoRA targets of F1. The language-model head and any vision tower are left out."""
    import torch

    layers = decoder_layers(model)
    prefixes = {name for name, module in model.named_modules() if module is layers}
    out = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and any(name.startswith(p + ".") for p in prefixes):
            out.append(name)
    if not out:
        raise ValueError("no linear layers found in the decoder blocks")
    return out


def load_base(model_id: str, revision: str | None, dtype, device: str):
    """The causal language model. qwen3_5 checkpoints are vision-language models and
    load their own class, as code/wm/common.py load_model() does."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_id, revision=revision)
    if getattr(cfg, "model_type", "") == "qwen3_5":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration as cls
    else:
        cls = AutoModelForCausalLM
    model = cls.from_pretrained(model_id, revision=revision, dtype=dtype, device_map={"": device}, attn_implementation="sdpa")
    visual = getattr(getattr(model, "model", None), "visual", None)
    if visual is not None:
        visual.requires_grad_(False)
    return model


def main(spec_path: str) -> int:
    import numpy as np
    import torch
    from transformers import AutoTokenizer

    with open(spec_path) as f:
        spec = {**DEFAULT_SPEC, **json.load(f)}
    out_dir = Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seed = int(spec["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[spec["dtype"]]

    tok = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
    eos_id = tok.eos_token_id
    examples = [json.loads(line) for line in open(spec["examples_path"])]
    data = [encode(tok, ex["prompt"], ex["target"], eos_id, int(spec["max_len"]), ex["name"]) for ex in examples]
    prompt_tokens = [len([x for x in lab if x == -100]) for _, lab in data]
    target_tokens = [len(lab) - p for (_, lab), p in zip(data, prompt_tokens)]

    model = load_base(spec["model"], spec["revision"], dtype, device)
    if spec["adaptation"] == "lora":
        from peft import LoraConfig, get_peft_model

        targets = linear_module_names(model)
        lora = LoraConfig(r=int(spec["lora_rank"]), lora_alpha=int(spec["lora_alpha"]), lora_dropout=float(spec["lora_dropout"]),
                          target_modules=targets, bias="none", task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)
    elif spec["adaptation"] == "full":
        raise NotImplementedError("full fine-tuning (forkcast:fullft) needs FSDP on several GPUs and is not built in milestone 1")
    else:
        raise ValueError(f"unknown adaptation {spec['adaptation']!r}")
    if spec["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = int(sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr=float(spec["lr"]), betas=(0.9, 0.95), weight_decay=0.0)
    global_batch, micro = int(spec["global_batch"]), int(spec["micro_batch"])
    accum = max(1, global_batch // micro)
    steps = plan(len(data), int(spec["epochs"]), global_batch, spec["max_steps"])
    if steps == 0:
        raise ValueError(f"{len(data)} examples give no whole global batch of {global_batch}")
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    rng = random.Random(seed)

    def batch(mb):
        L = max(len(x) for x, _ in mb)
        ids = torch.tensor([x + [pad] * (L - len(x)) for x, _ in mb], device=device)
        lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in mb], device=device)
        att = (torch.arange(L)[None, :] < torch.tensor([len(x) for x, _ in mb])[:, None]).long().to(device)
        return ids, att, lab

    log: dict[str, Any] = {
        "n_examples": len(data), "steps_planned": steps, "global_batch": global_batch, "micro_batch": micro,
        "trainable_params": n_trainable, "prompt_tokens_mean": float(np.mean(prompt_tokens)), "prompt_tokens_max": int(max(prompt_tokens)),
        "target_tokens_mean": float(np.mean(target_tokens)), "target_tokens_max": int(max(target_tokens)),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "epochs": [],
    }
    step = 0
    done = False
    for ep in range(int(spec["epochs"])):
        order = list(range(len(data)))
        rng.shuffle(order)
        losses = []
        for mine in batches(order, global_batch):
            if step >= steps:
                done = True
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step, steps, float(spec["lr"]), int(spec["warmup_divisor"]))
            tot = 0.0
            for j in range(accum):
                ids, att, lab = batch([data[i] for i in mine[j * micro:(j + 1) * micro]])
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / accum
                loss.backward()
                tot += float(loss.item())
            torch.nn.utils.clip_grad_norm_(params, float(spec["grad_clip"]))
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(tot)
            if step % 10 == 0:
                print(json.dumps({"epoch": ep + 1, "step": step, "of": steps, "loss": round(tot, 5)}), flush=True)
            step += 1
        adapter = out_dir / f"ep{ep + 1}"
        model.save_pretrained(str(adapter), safe_serialization=True)
        log["epochs"].append({"epoch": ep + 1, "steps": step, "loss": float(np.mean(losses)) if losses else float("nan"),
                              "adapter": str(adapter)})
        print(json.dumps({"saved": str(adapter), "steps": step}), flush=True)
        if done or step >= steps:
            break
    log["steps"] = step
    log["wall_seconds"] = round(time.time() - t0, 1)
    try:
        import peft
        import transformers

        log["package_versions"] = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    except ImportError:  # pragma: no cover
        pass
    with open(out_dir / "train_log.json", "w") as f:
        json.dump(log, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
