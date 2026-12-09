"""Labels measured on every node: held-out NLL (tf32), probe state, downstream accuracy.

Definitions follow the evaluation protocol (docs/evaluation_spec.md) and the State table of the evaluation protocol (docs/evaluation_spec.md).
Slots per decoder block: attn_in (q/k/v or in_proj_*), attn_out (o_proj / out_proj),
mlp_in (gate/up), mlp_out (down). Linear-attention (Gated DeltaNet) and full-attention
blocks both map onto the same four slots, so the vector has the same width for every family.
"""
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from .common import decoder_layers, text_config

SLOTS = ("attn_in", "attn_out", "mlp_in", "mlp_out")
NLL_QUANTILES = (0.1, 0.5, 0.9, 0.99)
TASKS = ("arc_easy", "arc_challenge", "piqa", "hellaswag", "winogrande", "lambada_openai")
TASKS_V3 = ("sciq", "blimp")  # from v3 on: above chance from 70M; BLiMP = the mean of its 67 subtasks
BS_V3 = 128  # their batch: BLiMP is 134,000 short sequences


def device_of(model):
    """The device of the model's weights (labels run on a GPU in the dataset; any device works)."""
    return next(model.parameters()).device


def slot_modules(layer):
    if hasattr(layer, "fc1"):  # OPT: separate q / k / v, out_proj, fc1 / fc2 on the layer itself
        a = layer.self_attn
        return {"attn_in": [a.q_proj, a.k_proj, a.v_proj], "attn_out": [a.out_proj], "mlp_in": [layer.fc1], "mlp_out": [layer.fc2]}
    if hasattr(layer, "feed_forward"):  # LFM2: attention or short-conv mixer; SwiGLU w2(silu(w1 x) * w3 x)
        f = layer.feed_forward
        a = layer.self_attn if getattr(layer, "is_attention_layer", False) else layer.conv  # conv: in_proj / out_proj Linear
        attn_in = [a.q_proj, a.k_proj, a.v_proj] if getattr(layer, "is_attention_layer", False) else [a.in_proj]
        return {"attn_in": attn_in, "attn_out": [a.out_proj], "mlp_in": [f.w1, f.w3], "mlp_out": [f.w2]}
    mlp = layer.mlp
    if hasattr(layer, "self_attention"):  # BLOOM: fused qkv, ungated MLP
        a = layer.self_attention
        return {"attn_in": [a.query_key_value], "attn_out": [a.dense],
                "mlp_in": [mlp.dense_h_to_4h], "mlp_out": [mlp.dense_4h_to_h]}
    if hasattr(layer, "attention"):  # GPT-NeoX (Pythia): fused qkv, ungated MLP
        a = layer.attention
        return {"attn_in": [a.query_key_value], "attn_out": [a.dense],
                "mlp_in": [mlp.dense_h_to_4h], "mlp_out": [mlp.dense_4h_to_h]}
    if hasattr(layer, "linear_attn"):  # Gated DeltaNet block
        a = layer.linear_attn
        attn_in, attn_out = [a.in_proj_qkv, a.in_proj_z, a.in_proj_b, a.in_proj_a], [a.out_proj]
    else:  # Llama / Qwen / OLMo / SmolLM
        a = layer.self_attn
        attn_in, attn_out = [a.q_proj, a.k_proj, a.v_proj], [a.o_proj]
    return {"attn_in": attn_in, "attn_out": attn_out, "mlp_in": [mlp.gate_proj, mlp.up_proj],
            "mlp_out": [mlp.down_proj]}


# ---------------------------------------------------------------- held-out NLL

@torch.no_grad()
def token_nll(model, x, bs=4, set_precision=True):
    """Per-token next-token NLL in nats, shape (rows, 2047). Model must already be fp32;
    matmuls run in tf32 (agreed protocol). set_precision=False keeps the caller's setting
    (used only by wm.check_precision to compare against strict fp32)."""
    if set_precision:
        torch.set_float32_matmul_precision("high")
    out = []
    for i in range(0, len(x), bs):
        b = x[i:i + bs].to(device_of(model))
        logits = model(input_ids=b).logits.float()
        nll = F.cross_entropy(logits[:, :-1].flatten(0, 1), b[:, 1:].flatten(), reduction="none")
        out.append(nll.view(len(b), -1).cpu())
        del logits, nll
    return torch.cat(out)


# ---------------------------------------------------------------- probe state

def _top_sv_ratio(w, iters=50):
    """sigma_1^2 / ||W||_F^2 by power iteration (fixed seed, deterministic)."""
    g = torch.Generator(device=w.device).manual_seed(0)
    v = torch.randn(w.shape[1], device=w.device, generator=g)
    for _ in range(iters):
        v = w.T @ (w @ v)
        v = v / v.norm()
    s1 = (w @ v).norm()
    return (s1 ** 2 / w.pow(2).sum()).item()


def _weight_stats(mods):
    w = torch.cat([m.weight.detach().float().flatten() for m in mods])
    mu, sd = w.mean(), w.std()
    big = max(mods, key=lambda m: m.weight.numel()).weight.detach().float()
    return {"w_rms": w.pow(2).mean().sqrt().item(),
            "w_max_over_rms": (w.abs().max() / w.pow(2).mean().sqrt()).item(),
            "w_kurtosis": ((w - mu) / sd).pow(4).mean().item(),
            "w_outlier_frac": ((w - mu).abs() > 6 * sd).float().mean().item(),
            "w_top_sv_ratio": _top_sv_ratio(big),
            "sparsity": (w == 0).float().mean().item()}


def probe(model, x):
    """Probe-batch state: quality, internal stats per block (mean and SD over blocks).
    One row per forward pass with no gradient checkpointing, so every hook fires exactly once."""
    torch.set_float32_matmul_precision("high")  # labels: fp32 weights, tf32 matmuls
    layers = decoder_layers(model)
    slots = [slot_modules(l) for l in layers]
    model.eval()
    model.requires_grad_(False)
    for s in slots:
        for mods in s.values():
            for m in mods:
                m.weight.requires_grad_(True)
                m.weight.grad = None

    # channel sums of squares of each slot's input activation
    act = [{k: None for k in SLOTS} for _ in layers]
    ntok = 0
    hooks = []
    for li, s in enumerate(slots):
        for k in SLOTS:
            def hook(mod, args, li=li, k=k):
                a = args[0].detach().float().pow(2).sum(dim=(0, 1))
                act[li][k] = a if act[li][k] is None else act[li][k] + a
            hooks.append(s[k][0].register_forward_pre_hook(hook))

    nlls, ent, margin = [], 0.0, 0.0
    for i in range(len(x)):
        b = x[i:i + 1].to(device_of(model))
        logits = model(input_ids=b).logits.float()[:, :-1]
        nll = F.cross_entropy(logits.flatten(0, 1), b[:, 1:].flatten(), reduction="none")
        (nll.mean() / len(x)).backward()
        with torch.no_grad():
            lp = logits.log_softmax(-1)
            ent += -(lp.exp() * lp).sum(-1).sum().item()
            top2 = logits.topk(2, dim=-1).values
            margin += (top2[..., 0] - top2[..., 1]).sum().item()
        nlls.append(nll.detach().cpu())
        ntok += nll.numel()
        del logits, lp, nll
    for h in hooks:
        h.remove()

    tok_nll = torch.cat(nlls).numpy()
    out = {"probe_nll": float(tok_nll.mean()),
           **{f"probe_nll_q{q}": float(np.quantile(tok_nll, q)) for q in NLL_QUANTILES},
           "logit_entropy": ent / ntok, "logit_margin": margin / ntok}

    per_block = []  # one dict of stats per block
    with torch.no_grad():
        n_act_tok = len(x) * x.shape[1]
        for li, s in enumerate(slots):
            d = {}
            for k in SLOTS:
                for name, v in _weight_stats(s[k]).items():
                    d[f"{k}.{name}"] = v
                ch_rms = (act[li][k] / n_act_tok).sqrt()
                d[f"{k}.act_rms"] = ch_rms.pow(2).mean().sqrt().item()
                d[f"{k}.act_outlier_ch_frac"] = (ch_rms > 6 * ch_rms.median()).float().mean().item()
                g2 = sum(m.weight.grad.float().pow(2).sum() for m in s[k])
                w2 = sum(m.weight.float().pow(2).sum() for m in s[k])
                d[f"{k}.grad_ratio"] = (g2.sqrt() / w2.sqrt()).item()
            per_block.append(d)
    for s in slots:
        for mods in s.values():
            for m in mods:
                m.weight.grad = None
                m.weight.requires_grad_(False)

    try:
        out["attn_entropy"] = attention_entropy(model, x[:1])
    except Exception as e:  # keep the rest of the state if eager attention is unavailable
        out["attn_entropy"], out["attn_entropy_error"] = math.nan, repr(e)[:200]
    for key in per_block[0]:
        v = np.array([d[key] for d in per_block])
        out[f"{key}.mean"], out[f"{key}.sd"] = float(v.mean()), float(v.std())
    return out, per_block


@torch.no_grad()
def attention_entropy(model, x):
    """Mean softmax entropy (nats) of full-attention layers on one row; linear-attention layers have none."""
    model.set_attn_implementation("eager")
    try:
        att = model(input_ids=x.to(device_of(model)), output_attentions=True).attentions
    finally:
        model.set_attn_implementation("sdpa")
    vals = []
    for a in att or ():
        if a is None:
            continue
        p = a.float().clamp_min(1e-12)
        vals.append(-(p * p.log()).sum(-1).mean().item())
    return float(np.mean(vals)) if vals else math.nan


# ---------------------------------------------------------------- downstream

@torch.no_grad()
def blimp(model, tokenizer, max_tokens=16384):
    """BLiMP as lm-eval's `blimp` group computes it (task version 2.0: 67 subtasks of 1,000 pairs, zero-shot, the
    unweighted mean of the subtask accuracies), batched instead of lm-eval's per-request loop (~1 ms per request,
    134,000 requests). Exactly lm-eval's requests: continuation " " + sentence encoded without special tokens, context
    = the prefix token (BOS, else EOS) unless the continuation starts with it; log-prob of the continuation from
    log_softmax over right-padded batches without a mask; correct iff the good sentence's log-prob is the larger
    (argmax takes the first on a tie); stderr per subtask sqrt(p (1 - p) / (n - 1)), of the mean sqrt(sum se^2) / 67."""
    import datasets
    import lm_eval
    import yaml
    group = os.path.join(os.path.dirname(lm_eval.__file__), "tasks", "blimp", "_blimp.yaml")
    names = sorted(t[len("blimp_"):] for t in yaml.safe_load(open(group))["task"])  # the group's own task list
    assert len(names) == 67, len(names)
    prefix = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    seqs, owner = [], []  # (token ids, length of the context) per sentence; owner: (subtask, pair, good?)
    for t in names:
        ds = datasets.load_dataset("nyu-mll/blimp", t, split="train")
        for i, d in enumerate(ds):
            for good, sent in ((True, d["sentence_good"]), (False, d["sentence_bad"])):
                c = tokenizer.encode(" " + sent, add_special_tokens=False)
                ctx, cont = ([prefix], c) if prefix != c[0] else (c[:1], c[1:])
                seqs.append((ctx + cont, len(ctx)))
                owner.append((t, i, good))
    dev = next(model.parameters()).device
    ll = [0.0] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda k: -len(seqs[k][0]))
    i = 0
    while i < len(order):
        L = len(seqs[order[i]][0])
        batch = order[i:i + max(1, max_tokens // L)]
        x = torch.zeros(len(batch), L, dtype=torch.long)
        for r, k in enumerate(batch):
            x[r, :len(seqs[k][0])] = torch.tensor(seqs[k][0])
        lp = F.log_softmax(model(input_ids=x.to(dev)).logits.float(), dim=-1)
        for r, k in enumerate(batch):
            ids, nc = seqs[k]
            tgt = torch.tensor(ids[nc:], device=dev)
            ll[k] = float(lp[r, nc - 1:len(ids) - 1].gather(-1, tgt[:, None]).sum())
        i += len(batch)
    pairs = {}
    for (t, j, good), v in zip(owner, ll):
        pairs.setdefault((t, j), {})[good] = v
    acc = {t: [] for t in names}
    for (t, j), v in pairs.items():
        acc[t].append(float(v[True] >= v[False]))
    sub = {t: sum(a) / len(a) for t, a in acc.items()}
    se = [math.sqrt(p * (1 - p) / (len(acc[t]) - 1)) for t, p in sub.items()]
    return {"acc": sum(sub.values()) / len(sub), "acc_stderr": math.sqrt(sum(x * x for x in se)) / len(se), "subtasks": sub,
            "_n": sum(len(a) for a in acc.values())}


def downstream(model, tokenizer, tasks=TASKS + TASKS_V3, bs=32):
    """Zero-shot accuracy with lm-evaluation-harness, on the whole eval split of every task (no limit;
    `_n` records the examples scored per task). The v2 tasks run in their own call, so their batches, and hence their
    labels, are those of v2; SciQ and BLiMP run in a second call with batch BS_V3.
    Datasets come from the local cache filled by data/prefetch_eval.py (jobs run with HF_DATASETS_OFFLINE=1),
    and any failure propagates: a node with a missing task is a failed node, never a silently partial label."""
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    eos = getattr(text_config(model), "eos_token_id", None)
    if tokenizer.eos_token is None and isinstance(eos, int):  # Pleias-1.2B: lm-eval needs an end-of-text token (v3)
        tokenizer.eos_token = tokenizer.convert_ids_to_tokens(eos)
    keep = ("acc,none", "acc_norm,none", "acc_stderr,none", "acc_norm_stderr,none", "perplexity,none")
    out = {"_versions": {}, "_n": {}}
    for group in ([t for t in tasks if t in TASKS], [t for t in tasks if t not in TASKS]):
        if not group:
            continue
        # BLOOM (250,880-token vocabulary): 128 SciQ rows of fp32 logits are 77 GB, out of memory; every
        # family up to Qwen3's 151,936 tokens keeps 128, so their labels are unchanged
        big = getattr(text_config(model), "vocab_size", 0) > 200_000
        b0 = bs if group[0] in TASKS else (16 if big else BS_V3)
        for b in (b0, max(1, b0 // 4), max(1, b0 // 16)):  # 11-26: out of memory only (TurkuNLP's Finnish tokenizer makes
            # English rows 2-3x longer: 34-59 GB more at 128): a smaller batch, recorded; a node that fits keeps its batch
            lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=b, max_length=2048)
            torch.cuda.empty_cache()  # give back the first call's cached blocks: a second task may share this GPU (wm/pool.py)
            try:
                res = simple_evaluate(model=lm, tasks=group, num_fewshot=0, log_samples=False)
                break
            except torch.OutOfMemoryError:
                if b == max(1, b0 // 16):
                    raise
                del lm
                torch.cuda.empty_cache()
        out.setdefault("_batch", {})[",".join(group)] = b
        missing = [t for t in group if t not in res["results"]]
        if missing:
            raise RuntimeError(f"lm-eval returned no result for {missing}")
        n = {t: v["effective"] for t, v in res.get("n-samples", {}).items()}
        for t in group:
            out[t] = {k.split(",")[0]: v for k, v in res["results"][t].items() if k in keep}
            out["_versions"][t] = res.get("versions", {}).get(t)
            out["_n"][t] = n.get(t)
        if "blimp" in group:
            sub = {t[len("blimp_"):]: r["acc,none"] for t, r in res["results"].items() if t.startswith("blimp_")}
            if len(sub) != 67:
                raise RuntimeError(f"BLiMP returned {len(sub)} of 67 subtasks")
            out["blimp"]["subtasks"] = sub
            out["_n"]["blimp"] = sum(v for t, v in n.items() if t.startswith("blimp_"))
    return out


def model_fields(model):
    c = text_config(model)
    n = sum(p.numel() for k, p in model.named_parameters() if not k.startswith("model.visual"))
    layer = decoder_layers(model)[0]
    lfm2 = hasattr(layer, "feed_forward")  # LFM2's feed_forward is SwiGLU, w2(silu(w1 x) * w3 x) (slot_modules)
    gated = hasattr(getattr(layer, "mlp", None), "gate_proj") or lfm2
    act = getattr(c, "hidden_act", None) or getattr(c, "activation_function", None) or ("silu" if lfm2 else "gelu")
    return {"family": c.model_type, "params": n, "layers": c.num_hidden_layers, "width": c.hidden_size,
            "heads": c.num_attention_heads, "kv_heads": getattr(c, "num_key_value_heads", None) or c.num_attention_heads,
            "mlp_type": f"{act}-{'gated' if gated else 'plain'}",
            "vocab": c.vocab_size,
            "linear_attn_layers": sum(t == "linear_attention" for t in (getattr(c, "layer_types", None) or []))}
