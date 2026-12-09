"""Compression actions: Wanda / SparseGPT / magnitude / RIA pruning (unstructured or 2:4), RTN / GPTQ / AWQ / HQQ / NF4
weight quantization.

Wanda, SparseGPT, RIA and GPTQ run layer by layer on the calibration rows (128 x 2048): the inputs of layer i+1 are the
outputs of the already-compressed layer i, as in the reference implementations. Magnitude, RTN, HQQ and NF4 are
data-free. Existing zeros (a mask from an earlier prune) always stay zero, so P > R > Q programs keep their sparsity.
Quantization is fake (dequantized values written back): asymmetric min-max per group of 128 input columns (RTN, GPTQ,
AWQ; HQQ with its fitted zero point), NF4 per block of 64 weights; it is the last action of a program, so callers label
the model right away in fp32. HQQ, NF4 and RIA match their authors' code on the same weights (wm.method_check).
"""
import math

import torch
import torch.nn as nn

from .common import decoder_layers, text_config

CHUNK = 8  # calibration rows per layer forward
FALLBACKS = []  # _hinv_upper: layers that needed fp64 or more damping


# ---------------------------------------------------------------- calibration plumbing

class _Stop(Exception):
    pass


@torch.no_grad()
def capture_inputs(model, calib):
    """Hidden states entering layer 0 for every calibration chunk, and for EVERY layer the keyword
    arguments the model passes to it (rotary embeddings, masks). Recording them per layer, from one
    real forward pass, is what makes hybrid / sliding-window stacks (e.g. OLMo-3) correct: no layer
    is assumed to receive layer 0's mask. Shapes are identical across chunks, so chunk 0's kwargs serve all."""
    layers = decoder_layers(model)
    per_layer = [None] * len(layers)

    def rec(i):
        def f(mod, args, kwargs):
            per_layer[i] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        return f

    hooks = [l.register_forward_pre_hook(rec(i), with_kwargs=True) for i, l in enumerate(layers)]
    try:
        model(input_ids=calib[:CHUNK].to(model.device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    if any(k is None for k in per_layer):
        raise RuntimeError("some decoder layers were not called in the recording pass")
    first, store = layers[0], []

    class Catcher(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = first

        def __getattr__(self, name):  # model forwards read e.g. layer.attention_type
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.inner, name)

        def forward(self, *args, **kwargs):
            h = args[0] if args else kwargs.pop("hidden_states")
            store.append((h, {k: v for k, v in kwargs.items() if k != "hidden_states"}))
            raise _Stop

    layers[0] = Catcher()
    try:
        for i in range(0, len(calib), CHUNK):
            try:
                model(input_ids=calib[i:i + CHUNK].to(model.device), use_cache=False)
            except _Stop:
                pass
    finally:
        layers[0] = first
    return [h for h, _ in store], per_layer  # kwargs stay on the device of the layer that received them


def _run(layer, inps, kw, dev):
    outs = []
    for h in inps:
        o = layer(h.to(dev), **kw)
        outs.append(o[0] if isinstance(o, tuple) else o)
    return outs


def _linears(layer):
    return {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}


@torch.no_grad()
def _layerwise(model, calib, per_linear, need_hessian):
    """Shared driver: for each layer collect input stats of its Linear modules, compress them with
    per_linear(weight_fp32, stats), then recompute the layer outputs for the next layer.
    Runs in strict fp32 (Hessians) and restores the caller's matmul precision afterwards, so labels
    computed later in the same process keep their tf32 setting (issue)."""
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        _layerwise_fp32(model, calib, per_linear, need_hessian)
    finally:
        torch.set_float32_matmul_precision(prev)


def _layerwise_fp32(model, calib, per_linear, need_hessian):
    inps, per_layer = capture_inputs(model, calib)
    for li, layer in enumerate(decoder_layers(model)):
        dev = next(layer.parameters()).device  # each layer is processed where it lives (multi-GPU models too)
        if dev.type != "cuda":
            raise RuntimeError("layer-wise compression expects the model on GPU (device_map over GPUs for large models)")
        kw = per_layer[li]
        lins = _linears(layer)
        stats = {n: {"n": 0, "sq": None, "H": None} for n in lins}

        def hook(name):
            def f(mod, args, out):
                x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                s = stats[name]
                s["n"] += x.shape[0]
                sq = x.pow(2).sum(0)
                s["sq"] = sq if s["sq"] is None else s["sq"] + sq
                if need_hessian:
                    xtx = x.T @ x
                    s["H"] = xtx if s["H"] is None else s["H"].add_(xtx)
            return f

        handles = [m.register_forward_hook(hook(n)) for n, m in lins.items()]
        _run(layer, inps, kw, dev)
        for h in handles:
            h.remove()
        if STATS is not None and li == 0:
            STATS.update({n: s["sq"].clone() for n, s in stats.items()})
        for n, m in lins.items():
            if stats[n]["n"] == 0:
                raise RuntimeError(f"{n} saw no calibration input")
            w = m.weight.data.float()
            m.weight.data.copy_(per_linear(w, stats[n]).to(m.weight.dtype))
            stats[n] = None
        inps = _run(layer, inps, kw, dev)


# ---------------------------------------------------------------- pruning

def _nm_mask(score, n=2, m=4, stable=False):
    """True where pruned: in every group of m consecutive input columns keep the n highest scores. Among equal scores
    topk decides (no promised order); stable (the quantize-then-prune mirrors only): ties broken by position, the
    earlier column pruned first (a stable sort), so the mask repeats on any device. The default path is unchanged: every
    forward node and every rebuild uses it."""
    rows, cols = score.shape
    g = score.reshape(rows, cols // m, m)
    idx = g.argsort(dim=-1, stable=True)[..., :m - n] if stable else g.topk(m - n, dim=-1, largest=False).indices
    mask = torch.zeros_like(g, dtype=torch.bool).scatter_(-1, idx, True)
    return mask.reshape(rows, cols)


def wanda(w, st, sparsity):
    """Wanda (Sun et al. 2024): score |W| * ||X_j||, compared within each output row."""
    score = w.abs() * st["sq"].sqrt().unsqueeze(0)
    score[w == 0] = -math.inf  # earlier mask is pruned first and stays pruned
    if sparsity == "2:4":
        mask = _nm_mask(score)
    else:
        k = int(w.shape[1] * sparsity)
        mask = torch.zeros_like(w, dtype=torch.bool)
        mask.scatter_(1, score.argsort(dim=1)[:, :k], True)
    return w.masked_fill(mask, 0)


def magnitude(w, st, sparsity, ties=None):
    """Magnitude pruning (v3): |W| compared within each weight matrix, as the magnitude baseline of the Wanda and
    SparseGPT papers (Wanda reference code, prune_magnitude); 2:4 keeps the 2 largest |W| of every 4 input columns.
    Unstructured: exactly int(numel x sparsity) weights are pruned, ties broken by position (stable sort), so it is
    deterministic. 2:4: topk decides among equal scores (every forward node); ties="position" (the mirror path,
    where a quantized group of four often has its two middle scores equal) breaks them by position as well."""
    assert ties in (None, "position"), ties
    score = w.abs()
    score[w == 0] = -math.inf  # earlier mask is pruned first and stays pruned
    if sparsity == "2:4":
        mask = _nm_mask(score, stable=ties == "position")
    else:
        mask = torch.zeros(w.numel(), dtype=torch.bool, device=w.device)
        mask[score.flatten().argsort(stable=True)[:int(w.numel() * sparsity)]] = True
        mask = mask.view_as(w)
    return w.masked_fill(mask, 0)


def ria(w, st, sparsity, a=0.5):
    """RIA (Zhang et al., ICLR 2024, "Plug-and-Play"), as prune_ria of the authors' code (7bc55b0) with main.py's
    defaults: exponent a = 0.5, no channel reallocation, linear sum assignment or reconstruction, one threshold per
    weight matrix (not per row). Score = relative importance |W_ij| / sum_k |W_kj| + |W_ij| / sum_k |W_ik| (input
    channel j, output row i) times ||X_j||^a. Unstructured: every weight whose score is <= the int(numel x sparsity)-th
    smallest score is pruned (as there: one weight more than the target unless tied); 2:4: the 2 lowest scores of every
    4 input columns. ||X_j||^2 is summed over the calibration tokens here and averaged over the sequences there: a
    constant factor, so the same ranking."""
    aw = w.abs()
    score = (aw / torch.sum(aw, dim=0) + aw / torch.sum(aw, dim=1).reshape(-1, 1)) * torch.sqrt(st["sq"].reshape(1, -1)) ** a
    score[w == 0] = -math.inf  # earlier mask is pruned first and stays pruned (also the 0 / 0 of a zero row / column)
    if sparsity == "2:4":
        mask = _nm_mask(score)
    else:
        mask = score <= torch.sort(score.flatten())[0][int(w.numel() * sparsity)]
    return w.masked_fill(mask, 0)


def _hinv_upper(H, percdamp=0.01):
    """Upper Cholesky factor of the damped inverse Hessian, as in SparseGPT / GPTQ. Where the factorization fails
    (an ill-conditioned H: KL3M-003-1.7B, 11-25), the same damping in fp64, then 10x and 100x the damping (as
    GPTQModel's damp_auto_increment); every fallback goes to FALLBACKS and from there to node.json. The first try is
    the unchanged computation, so no label of a node that factorized changes."""
    assert torch.isfinite(H).all(), "non-finite Hessian"
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    for dt, d in ((H.dtype, percdamp), (torch.float64, percdamp), (torch.float64, percdamp * 10), (torch.float64, percdamp * 100)):
        Hd = H.to(dt, copy=True)
        Hd.diagonal().add_(d * Hd.diagonal().mean())
        L, info = torch.linalg.cholesky_ex(Hd)
        U, info2 = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True) if info == 0 else (None, 1)
        if info2 == 0:
            if (dt, d) != (H.dtype, percdamp):
                FALLBACKS.append({"n": H.shape[0], "dtype": str(dt).replace("torch.", ""), "percdamp": d})
            return U.to(H.dtype), dead
    raise torch.linalg.LinAlgError(f"damped Hessian not positive-definite up to percdamp {percdamp * 100}")


def sparsegpt(w, st, sparsity, blocksize=128):
    """SparseGPT (Frantar & Alistarh 2023) with adaptive per-block masks; 2:4 picks per group of 4 columns."""
    W = w.clone()
    Hinv, dead = _hinv_upper(st["H"])
    W[:, dead] = 0
    prior = W == 0
    rows, cols = W.shape
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1, Err1 = W[:, i1:i2].clone(), torch.zeros(rows, i2 - i1, device=W.device)
        Hinv1, d = Hinv[i1:i2, i1:i2], torch.diag(Hinv[i1:i2, i1:i2])
        if sparsity == "2:4":
            mask1 = torch.zeros_like(W1, dtype=torch.bool)
        else:
            tmp = W1.pow(2) / d.pow(2).unsqueeze(0)
            tmp[prior[:, i1:i2]] = -math.inf
            k = int(tmp.numel() * sparsity)
            mask1 = torch.zeros_like(W1, dtype=torch.bool)
            if k:
                mask1.view(-1)[tmp.flatten().topk(k, largest=False).indices] = True
        mask1 |= prior[:, i1:i2]  # earlier zeros are pruned weights: their error is propagated too
        for i in range(i2 - i1):
            if sparsity == "2:4" and i % 4 == 0:
                tmp = W1[:, i:i + 4].pow(2) / d[i:i + 4].pow(2).unsqueeze(0)
                tmp[prior[:, i1 + i:i1 + i + 4]] = -math.inf
                mask1[:, i:i + 4] |= _nm_mask(tmp)
            w_i = W1[:, i]
            q = w_i.masked_fill(mask1[:, i], 0)
            err = (w_i - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            W1[:, i] = q
            Err1[:, i] = err
        W[:, i1:i2] = W1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return W.masked_fill(prior, 0)


# ---------------------------------------------------------------- quantization

def _qparams(x, bits):
    """Asymmetric min-max over the last dim (one scale / zero per row of the group); 0 is exact."""
    maxq = 2 ** bits - 1
    xmin, xmax = x.min(1).values.clamp(max=0), x.max(1).values.clamp(min=0)
    flat = (xmin == 0) & (xmax == 0)
    xmin[flat], xmax[flat] = -1, 1
    scale = (xmax - xmin) / maxq
    return scale.unsqueeze(1), torch.round(-xmin / scale).unsqueeze(1), maxq


def _fake_quant(x, scale, zero, maxq):
    return scale * (torch.clamp(torch.round(x / scale) + zero, 0, maxq) - zero)


def rtn(w, st, bits, group=128):
    keep = w != 0
    out = torch.empty_like(w)
    for g in range(0, w.shape[1], group):
        x = w[:, g:g + group]
        out[:, g:g + group] = _fake_quant(x, *_qparams(x, bits))
    return out * keep


def gptq(w, st, bits, group=128, blocksize=128, act_order=True):
    """GPTQ (Frantar et al. 2023), group-wise asymmetric, lazy batch updates; pruned weights stay 0
    and their quantization error is propagated like any other.
    act_order (default, as deployed: AutoGPTQ / GPTQModel desc_act + static_groups): columns are quantized in
    decreasing Hessian-diagonal order, while every column keeps the scale / zero of its group in the ORIGINAL
    column order, computed once from the weights before any update, so standard g128 kernels still apply.
    Without it, LLaMA-7B w4g128 came out worse than RTN, as AWQ's Table 4 also shows."""
    assert group % blocksize == 0 or blocksize % group == 0
    W = w.clone()
    H = st["H"]
    dead = torch.diag(H) == 0
    W[:, dead] = 0
    keep = W != 0
    rows, cols = W.shape
    if act_order:
        static = [_qparams(W[:, g:g + group], bits) for g in range(0, cols, group)]
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H, keep = W[:, perm], H[perm][:, perm], keep[:, perm]
    Hinv, _ = _hinv_upper(H)
    Q = torch.zeros_like(W)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1, Err1 = W[:, i1:i2].clone(), torch.zeros(rows, i2 - i1, device=W.device)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            if act_order:
                scale, zero, maxq = static[perm[c].item() // group]
            elif c % group == 0:
                g_end = min(c + group, cols)
                src = W1[:, i:i + (g_end - c)] if g_end <= i2 else W[:, c:g_end]
                scale, zero, maxq = _qparams(src, bits)
            w_i = W1[:, i]
            q = _fake_quant(w_i.unsqueeze(1), scale, zero, maxq).flatten() * keep[:, c]
            err = (w_i - q) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Q[:, c] = q
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q[:, torch.argsort(perm)] if act_order else Q


def hqq(w, st, bits, group=128, iters=20, lp=0.7, beta=1e1):
    """HQQ (Badri & Shaji 2023, half-quadratic quantization), as hqq 0.2.8.post1 quantizes with
    BaseQuantizeConfig(bits, group) and its defaults (axis 1: groups of `group` consecutive weights in row-major order;
    optimize; round_zero at 4 bits; scale and zero not quantized): min-max scale (1 where the range is <= 1e-4, at
    most 2e4) and zero point, then hqq's default solver for the zero point (optimize_weights_proximal_legacy: lp 0.7,
    beta 10, at most 20 half-quadratic steps, stopped at the first one whose mean error does not fall; in fp16 on GPU,
    as there). Written back as (Q - zero) x scale with hqq's fp16 scale and zero, in fp32 (HQQLinear.dequantize with
    compute_dtype fp32). No calibration data. Pruned weights stay 0: this module's rule, the one change to hqq."""
    assert w.numel() % group == 0, f"hqq: {tuple(w.shape)} is not a whole number of groups of {group}"
    keep = w != 0
    maxq = 2 ** bits - 1
    W = w.reshape(-1, group)
    lo, hi = W.min(1, keepdim=True)[0], W.max(1, keepdim=True)[0]
    denom = hi - lo
    scale = maxq / denom
    scale = torch.where(denom.abs() <= 1e-4, torch.full_like(scale, 1.0), scale).clamp(max=2e4)
    zero = -lo * scale
    if bits == 4:
        zero = torch.round(zero)
    dt = torch.float16 if W.is_cuda else torch.float32
    Wf, scale, zero = W.to(dt), scale.to(dt), zero.to(dt)
    best = torch.tensor(torch.inf, dtype=torch.float32, device=W.device)
    for _ in range(iters):
        Wq = torch.round(Wf * scale + zero).clamp_(0, maxq)
        Wr = (Wq - zero) / scale
        x = Wf - Wr
        We = torch.abs(x)  # hqq's shrink_lp_op: the proximal step of the lp norm
        We.sub_((1.0 / beta) * We.pow(lp - 1)).clamp_min_(0.0)
        We.mul_(torch.sign(x))
        zero = torch.mean(Wq - (Wf - We) * scale, axis=1, keepdim=True)
        err = torch.abs(Wf - Wr).mean().float()
        if not err < best:
            break
        best = err
    Q = torch.round(W * scale + zero).clamp_(0, maxq)
    return ((Q - zero.float()) * (1.0 / scale).float()).reshape(w.shape) * keep


# bitsandbytes' NF4 levels (get_4bit_type("nf4")) and the split points of its CUDA kernel (dQuantizeNF4: a value above
# a split point goes up), i.e. the midpoints of the levels
NF4 = (-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
       -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
       0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0)
NF4_SPLIT = (-0.8480964004993439, -0.6106329262256622, -0.4599952697753906, -0.33967943489551544, -0.23460740596055984,
             -0.13791173323988914, -0.045525018125772476, 0.03979014977812767, 0.1202552504837513, 0.2035212516784668,
             0.2920137718319893, 0.3893125355243683, 0.5016634166240692, 0.6427869200706482, 0.8614784181118011)


def nf4(w, st, bits=4, block=64):
    """NF4 (Dettmers et al. 2023, QLoRA's 4-bit NormalFloat), as bitsandbytes 0.50.2 quantize_4bit / dequantize_4bit with
    quant_type nf4, blocksize 64 and compress_statistics False (plain fp32 absmax: no double quantization): the weights
    in row-major order in blocks of 64 (the last one shorter if need be), each value times 1 / its block's absmax, the
    NF4 level of its interval, times absmax, in fp32. No calibration data. A zero stays 0 (an NF4 level)."""
    assert bits == 4, "NF4 is a 4-bit code"
    n = w.numel()
    x = torch.nn.functional.pad(w.flatten(), (0, -n % block)).view(-1, block)
    absmax = x.abs().amax(1, keepdim=True)
    code = torch.bucketize(x * (1.0 / absmax), torch.tensor(NF4_SPLIT, dtype=torch.float32, device=w.device))
    out = (torch.tensor(NF4, dtype=torch.float32, device=w.device)[code] * absmax).masked_fill(absmax == 0, 0)
    return out.flatten()[:n].view_as(w)


def _group(action):
    """Weights per quantization group: 128 unless the action says otherwise; NF4 64 (bitsandbytes' default blocksize)."""
    return action.get("group", 64 if action["method"] == "nf4" else 128)


# ---------------------------------------------------------------- AWQ

QK = ("q_proj", "k_proj", "query_key_value", "query", "key", "qkv")  # no clipping where outputs feed attention scores
STATS = None  # wm.selftest_compress: set to a dict to keep what the calibration hooks of layer 0 collected
AWQ_RECORD = None  # wm.method_check: set to a dict to record each scaled linear's scale ("3.mlp.up_proj")


@torch.no_grad()
def awq(model, calib, bits, group=128, n_grid=20, rows=32, clip_tokens=512, max_shrink=0.5):
    """AWQ (Lin et al., MLSys 2024), the search of the authors' code llm-awq (auto_scale / auto_clip), fake-quantized.
    Per decoder layer, on 32 calibration rows (65,536 tokens, as AWQ's 128 x 512), with llm-awq's quantizer
    (pseudo_quantize_tensor: per group min-max, zero point; `_awq_q`):
    1. scales: for each group of linears that read the same input (attn_in, mlp_in; attn_out, mlp_out alone),
       s = mean|x|^a normalized by sqrt(max s x min s), a on a 20-point grid in [0, 1), chosen by the squared error of
       the output of the sub-module llm-awq inspects: the attention module for q / k / v, the MLP module for its
       input linears (the linear itself where the MLP is no module of its own, e.g. OPT's fc1), the linear itself for
       the attention and MLP outputs; every other group at its original weights while one is searched;
    2. clipping: per output row and group, the clamp max(|w|) x (1 - i / 20), i < 10, that minimizes the error of the
       group's output on 512 input tokens, every 128th of the 65,536 (llm-awq's subsample); not for q / k;
    3. W_eff = Q(clip(W x s)) / s written back: the same outputs as folding 1/s into the preceding op.
    A group is scaled only where deployment can fold s: attn_in / mlp_in when an affine norm's output is exactly the
    linears' input (checked on the data, so a non-parametric or post-norm block gets clipping only); attn_out when a
    separate v_proj has o_proj's input width (no GQA); mlp_out always (into up_proj, through ReLU, or as AutoAWQ's
    ScaledActivation after GELU). The next layer sees the full-precision outputs, as in llm-awq (scaling is lossless
    and the weights are quantized at the end). Every hook records and returns None (a pre-hook that returns a value
    replaces the module's input; wm.selftest_compress checks that every calibration chunk is used)."""
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        from .labels import slot_modules
        calib = calib[:rows]
        step = max(1, calib.numel() // clip_tokens)  # llm-awq: input_feat[0:n_token // 512]
        inps, per_layer = capture_inputs(model, calib)
        for li, layer in enumerate(decoder_layers(model)):
            dev = next(layer.parameters()).device
            kw, lins, slots = per_layer[li], _linears(layer), slot_modules(layer)
            name_of = {id(m): n for n, m in lins.items()}
            parent = {id(c): m for m in layer.modules() for c in m.children()}
            norms = [m for m in layer.modules() if "norm" in type(m).__name__.lower() and getattr(m, "weight", None) is not None]
            inspect = {slot: (parent[id(ms[0])] if slot in ("attn_in", "mlp_in") and parent[id(ms[0])] is not layer else ms[0])
                       for slot, ms in slots.items()}
            st, outs_of, got = {}, {}, {}

            def hook(m):
                def f(mod, args, out):
                    x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                    s_ = st.setdefault(id(mod), {"sum": 0, "n": 0, "sample": []})
                    s_["sample"].append(x[(-s_["n"]) % step::step])  # every step-th token of the whole calibration set
                    s_["sum"] = s_["sum"] + x.abs().sum(0)
                    s_["n"] += x.shape[0]
                return f

            def keep(store, key):
                def f(mod, args, out):
                    store.setdefault(key, []).append(out[0] if isinstance(out, tuple) else out)
                return f

            first_in = {}

            def first(mod, args):  # record only
                first_in.setdefault(id(mod), args[0])

            hs = [m.register_forward_hook(hook(m)) for m in lins.values()]
            hs += [m.register_forward_hook(keep(outs_of, id(m))) for m in norms]
            hs += [m.register_forward_pre_hook(first) for m in lins.values()]
            hs += [inspect[slot].register_forward_hook(keep(got, slot)) for slot in slots]
            ref = _run(layer, inps, kw, dev)
            for h in hs:
                h.remove()
            if STATS is not None and li == 0:
                STATS.update({name_of[id(m)]: torch.cat([st[id(m)]["sum"], torch.cat(st[id(m)]["sample"]).flatten()]) for m in lins.values()})
            ref_out = {slot: [o.detach().float() for o in v] for slot, v in got.items()}
            fed_by_norm = lambda m: any(torch.equal(o[0], first_in[id(m)]) for o in outs_of.values())
            W = {id(m): m.weight.data.float().clone() for m in lins.values()}
            scale = {}
            for slot in ("attn_in", "attn_out", "mlp_in", "mlp_out"):
                ms = slots[slot]
                if slot in ("attn_in", "mlp_in") and not fed_by_norm(ms[0]):
                    continue
                if slot == "attn_out":
                    v = getattr(getattr(layer, "self_attn", None), "v_proj", None)
                    if v is None or v.out_features != ms[0].in_features:
                        continue
                x_mean = st[id(ms[0])]["sum"] / st[id(ms[0])]["n"]
                best = (math.inf, None)
                for r in range(n_grid):
                    sc = x_mean.pow(r / n_grid).clamp(min=1e-4)
                    sc = sc / (sc.max() * sc.min()).sqrt()
                    for m in ms:
                        m.weight.data.copy_(_awq_q(W[id(m)] * sc, bits, group) / sc)
                    cur = {}
                    h = inspect[slot].register_forward_hook(keep(cur, slot))
                    _run(layer, inps, kw, dev)
                    h.remove()
                    loss = sum((o - q.float()).pow(2).sum().item() for o, q in zip(ref_out[slot], cur[slot]))
                    if loss < best[0]:
                        best = (loss, sc)
                for m in ms:
                    m.weight.data.copy_(W[id(m)])
                    scale[id(m)] = best[1]
                    if AWQ_RECORD is not None:
                        AWQ_RECORD[f"{li}.{name_of[id(m)]}"] = best[1].cpu()
            # deployment folds the attn_out scale into v_proj's output rows and the mlp_out scale into the up branch of a
            # gated MLP (or fc1 before a ReLU); those linears are clipped and quantized as folded, like llm-awq's apply_scale
            # (Q(W / s) is not Q(W) / s: rounding and the 1e-5 floor). A GELU MLP keeps the scale after its activation.
            fold = {}
            if id(slots["attn_out"][0]) in scale:  # scaled only where a v_proj of o_proj's width exists (above)
                fold[id(layer.self_attn.v_proj)] = scale[id(slots["attn_out"][0])]
            if id(slots["mlp_out"][0]) in scale:
                mi, act = slots["mlp_in"], str(getattr(text_config(model), "hidden_act", None) or getattr(text_config(model), "activation_function", ""))
                if len(mi) == 2 or act == "relu":
                    fold[id(mi[-1])] = scale[id(slots["mlp_out"][0])]
            for m in lins.values():
                sc, so = scale.get(id(m)), fold.get(id(m))
                w = W[id(m)] * sc if sc is not None else W[id(m)]
                w = w / so.view(-1, 1) if so is not None else w
                if not any(q in name_of[id(m)].split(".")[-1] for q in QK):
                    x = torch.cat(st[id(m)]["sample"])[:clip_tokens]
                    w = _awq_clip(w, x / sc if sc is not None else x, bits, group, n_grid, max_shrink)
                    if AWQ_RECORD is not None:  # the clamp per row and group, in the linear's own units (wm.method_check)
                        c = torch.stack([w[:, g:g + group].abs().amax(1) for g in range(0, w.shape[1], group)], 1)
                        AWQ_RECORD[f"clip.{li}.{name_of[id(m)]}"] = (c * so.view(-1, 1) if so is not None else c).cpu()
                q = _awq_q(w, bits, group)
                q = q * so.view(-1, 1) if so is not None else q
                m.weight.data.copy_((q / sc if sc is not None else q).to(m.weight.dtype))
            inps = ref
    finally:
        torch.set_float32_matmul_precision(prev)


def _awq_q(w, bits, group):
    """llm-awq pseudo_quantize_tensor (zero_point=True) per group of `group` input columns (a last, shorter group where
    the width is no multiple): scale (max - min).clamp(1e-5) / (2^bits - 1), zero -round(min / scale) in [0, 2^bits - 1]."""
    maxq, out = 2 ** bits - 1, torch.empty_like(w)
    for g in range(0, w.shape[1], group):
        x = w[:, g:g + group]
        mx, mn = x.amax(1, keepdim=True), x.amin(1, keepdim=True)
        s_ = (mx - mn).clamp(min=1e-5) / maxq
        z = (-torch.round(mn / s_)).clamp(0, maxq)
        out[:, g:g + group] = (torch.clamp(torch.round(x / s_) + z, 0, maxq) - z) * s_
    return out


def _awq_clip(w, x, bits, group, n_grid, max_shrink):
    """llm-awq auto_clip for one weight (rows x cols) and its input tokens x (n x cols, already divided by the scale):
    per row and group the clamp that minimizes the squared error of that group's contribution to the output."""
    rows, cols = w.shape
    out = w.clone()
    for g in range(0, cols, group):
        wg, xg = w[:, g:g + group], x[:, g:g + group]
        ref = xg @ wg.T
        org = wg.abs().amax(1, keepdim=True)
        best_err, best_max = torch.full((rows,), math.inf, device=w.device), org.clone()
        for i in range(int(max_shrink * n_grid)):
            mx = org * (1 - i / n_grid)
            q = _awq_q(torch.clamp(wg, -mx, mx), bits, group)
            err = (xg @ q.T - ref).pow(2).mean(0)
            better = err < best_err
            best_err[better], best_max[better] = err[better], mx[better]
        out[:, g:g + group] = torch.clamp(wg, -best_max, best_max)
    return out


# ---------------------------------------------------------------- entry point

def apply(model, action, calib):
    """action: {"op": "prune", "method": "wanda"|"sparsegpt"|"magnitude"|"ria", "sparsity": 0.3|0.5|"2:4"}
            or {"op": "quant", "method": "rtn"|"gptq"|"awq"|"hqq"|"nf4", "bits": 3..8, "group": 128, "act_order": True}
    (NF4: 4 bits, blocks of 64; magnitude: "ties": "position" on the mirror path only, wm.mirror)"""
    op, method = action["op"], action["method"]
    if op == "prune":
        s = action["sparsity"]
        if method == "magnitude":  # data-free: no calibration pass; "ties": "position" only on the mirror path
            for layer in decoder_layers(model):
                for m in _linears(layer).values():
                    m.weight.data.copy_(magnitude(m.weight.data.float(), None, s, action.get("ties")).to(m.weight.dtype))
            return
        fn = {"wanda": wanda, "sparsegpt": sparsegpt, "ria": ria}[method]
        _layerwise(model, calib, lambda w, st: fn(w, st, s), need_hessian=(method == "sparsegpt"))
    elif op == "quant":
        b, g = action["bits"], _group(action)
        if method == "rtn":
            for layer in decoder_layers(model):  # data-free: no calibration pass needed
                for m in _linears(layer).values():
                    m.weight.data.copy_(rtn(m.weight.data.float(), None, b, g).to(m.weight.dtype))
        elif method in ("hqq", "nf4"):  # data-free as well
            fn = hqq if method == "hqq" else nf4
            for layer in decoder_layers(model):
                for m in _linears(layer).values():
                    m.weight.data.copy_(fn(m.weight.data.float(), None, b, g).to(m.weight.dtype))
        elif method == "awq":
            awq(model, calib, b, g)
        else:
            ao = action.get("act_order", True)
            _layerwise(model, calib, lambda w, st: gptq(w, st, b, g, act_order=ao), need_hessian=True)
    else:
        raise ValueError(op)


def check(model, action):
    """Self-check after an action: realised sparsity, 2:4 pattern, levels per quantization group."""
    out = {}
    lins = [m for l in decoder_layers(model) for m in _linears(l).values()]
    zeros = sum((m.weight == 0).sum().item() for m in lins)
    total = sum(m.weight.numel() for m in lins)
    out["sparsity"] = zeros / total
    if action.get("sparsity") == "2:4":
        out["nm_ok"] = all(((m.weight.reshape(m.weight.shape[0], -1, 4) != 0).sum(-1) <= 2).all().item() for m in lins)
    if action["op"] == "quant" and action["method"] != "awq":  # AWQ stores Q(W s) / s: its levels hold for W s only
        g, w = _group(action), lins[0].weight.float()
        if action["method"] in ("hqq", "nf4"):  # groups in row-major order: one may span two rows (SmolLM2: 576 columns)
            w = w.flatten()[:min(64, w.numel() // g) * g].view(-1, g)
        else:
            w = w[:, :g]
        out["max_levels_in_group"] = max(len(torch.unique(r)) for r in w[:64])  # <= 2**bits (+ forced zeros: HQQ)
    return out


if __name__ == "__main__":  # python -m wm.compress: self-check of the _hinv_upper fallback (CPU)
    torch.manual_seed(0)
    X = torch.randn(400, 64)
    H = X.T @ X
    H[3, :] = H[:, 3] = 0  # a dead column
    Hd = H.clone()
    Hd[3, 3] = 1
    Hd.diagonal().add_(0.01 * Hd.diagonal().mean())
    ref = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True)
    U, dead = _hinv_upper(H)
    assert torch.equal(U, ref) and dead[3] and not FALLBACKS, "the first try must be the unchanged computation"
    Q, _ = torch.linalg.qr(torch.randn(64, 64, dtype=torch.float64))
    lam = torch.rand(64, dtype=torch.float64) + 0.5
    lam[0] = -0.05 * lam.mean()  # indefinite at 1% damping, positive-definite at 10%
    H2 = (Q * lam) @ Q.T
    U2, _ = _hinv_upper(H2.float())
    assert [f["percdamp"] for f in FALLBACKS] == [0.1], FALLBACKS
    H2d = H2 + 0.1 * H2.diagonal().mean() * torch.eye(64, dtype=torch.float64)
    assert torch.allclose(U2.double().T @ U2.double(), torch.linalg.inv(H2d), rtol=1e-3, atol=1e-4)
    print("hinv fallback self-check OK", FALLBACKS)
