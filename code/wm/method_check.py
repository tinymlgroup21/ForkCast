"""HQQ, NF4 and RIA of wm.compress against their authors' code on one checkpoint outside the registry, and
every existing action bit for bit before / after that edit. Weights only: no loss or label is computed.

  # 1. refcheck venv, GPU: the authors' code on MODEL's weights and CALIB's rows
  sbatch a batch job MODEL CALIB RIA_DIR OUT          # -> OUT/ref.safetensors
  sbatch a batch job MODEL CALIB RIA_DIR OUT reversed # -> OUT/ref_reversed.safetensors (RIA masks)
  # 2. project venv, GPU: wm.compress on the same weights and rows, compared with OUT/ref.safetensors
  sbatch -J llmwm_x_method_ours a batch job -m wm.method_check ours MODEL CALIB OUT
  # 3. project venv, GPU: every action of wm.selftest_compress with wm/compress.py and with OLD_PY (HEAD's copy)
  sbatch -J llmwm_x_method_same a batch job -m wm.method_check same MODEL CALIB OLD_PY

MODEL: amd/AMD-Llama-135m @ 9a224a0 (Llama, fp32, not in plan/parents.json; prune_ria's own driver only runs Llama and
OPT). CALIB: a token file of 2048-token rows with MODEL's tokenizer, its first 128 rows (TinyLlama's calib.u32: the same
tokenizer files). The references, each in fp32 on the same GPU:
- HQQ: hqq 0.2.8.post1, HQQLinear(BaseQuantizeConfig(nbits=4, group_size=128), compute_dtype fp32).dequantize;
- NF4: bitsandbytes 0.50.2, dequantize_4bit(quantize_4bit(W, blocksize=64, compress_statistics=False, quant_type="nf4"));
- RIA: prune_ria of github.com/biomedical-cybernetics/Relative-importance-and-activation-pruning @ 7bc55b0 with
  main.py's defaults, its get_loaders replaced by CALIB's rows; its WrappedGPT records the activation statistic of every
  matrix, so that our score can also be fed the authors' statistic (a check of the score and mask alone).
`ours` prints per method and layer type the elements that differ, max |diff| and ||diff|| / ||ref||; for RIA the masks
three ways (our score on the authors' statistic; our whole driver; our driver following the authors' pruned weights
layer by layer, so that earlier differences do not compound), the sparsity and the 2:4 pattern; then the two-step
test_F programs (structure only: the pruned weights stay 0).
"""
import json
import os
import sys

import numpy as np
import torch

SEQ = 2048
QUANT = {"hqq": {"op": "quant", "method": "hqq", "bits": 4}, "nf4": {"op": "quant", "method": "nf4", "bits": 4}}
PRUNE = {"ria_0.5": {"op": "prune", "method": "ria", "sparsity": 0.5},
         "ria_2:4": {"op": "prune", "method": "ria", "sparsity": "2:4"}}
SPARSEGPT50 = {"op": "prune", "method": "sparsegpt", "sparsity": 0.5}
GPTQ4 = {"op": "quant", "method": "gptq", "bits": 4, "act_order": True}
CHAINS = [(PRUNE["ria_0.5"], GPTQ4), (SPARSEGPT50, QUANT["hqq"]), (SPARSEGPT50, QUANT["nf4"])]  # the two-step test_F units


def calib_rows(path, n=128):
    """The first n rows of a token file as an int64 (n, 2048) tensor, as wm.common.rows."""
    a = np.memmap(path, dtype=np.uint32, mode="r").reshape(-1, SEQ)
    return torch.from_numpy(np.asarray(a[:n], dtype=np.int64))


def linears(layers):
    """Every nn.Linear of the decoder layers, named as in compress._linears per layer: '3.mlp.up_proj'."""
    return {n: m for n, m in layers.named_modules() if isinstance(m, torch.nn.Linear)}


def ref(model_dir, calib_path, ria_dir, out, variant="as_is"):
    """The authors' code (refcheck venv only): HQQ and NF4 of every decoder Linear, then prune_ria at 50% and 2:4, each
    from the original weights. variant "reversed": prune_ria only, on the calibration rows in reverse order, a change
    of nothing but the rounding of its statistic (a running mean over the rows): how far the authors' own masks move."""
    import argparse
    import bitsandbytes
    import bitsandbytes.functional as bnb
    import hqq
    import transformers
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
    from safetensors.torch import save_file
    calib = calib_rows(calib_path).flip(0) if variant == "reversed" else calib_rows(calib_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, device_map={"": 0},
                                                              attn_implementation="sdpa")
    model.eval()
    base = {k: v.clone() for k, v in model.state_dict().items()}
    lins = linears(model.model.layers)
    cfg = BaseQuantizeConfig(nbits=4, group_size=128)
    print(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__, "hqq": hqq.__version__,
                      "bitsandbytes": bitsandbytes.__version__, "hqq_config": cfg}, default=str), flush=True)
    res = {}
    for n, m in (lins.items() if variant == "as_is" else ()):
        res[f"hqq.{n}"] = HQQLinear(m, cfg, del_orig=False, compute_dtype=torch.float32, device="cuda").dequantize()
        q, state = bnb.quantize_4bit(m.weight.data, blocksize=64, compress_statistics=False, quant_type="nf4")
        res[f"nf4.{n}"] = bnb.dequantize_4bit(q, state)
        assert res[f"nf4.{n}"].dtype == torch.float32 and res[f"hqq.{n}"].dtype == torch.float32
    assert all(torch.equal(v, base[k]) for k, v in model.state_dict().items()), "a reference changed the weights"
    sys.path.append(ria_dir)  # after every package is imported, so nothing in the repo can shadow one
    import lib.prune as P
    assert os.path.dirname(P.__file__) == os.path.join(ria_dir, "lib"), P.__file__
    P.get_loaders = lambda *a, **k: ([(r[None], None) for r in calib], None)
    name_of, stats = {id(m): n for n, m in lins.items()}, {}

    class Rec(P.WrappedGPT):  # the authors' wrapper; records the statistic each matrix is pruned with
        def free(self):
            stats[name_of[id(self.layer)]] = self.scaler_row.clone()
            super().free()

    P.WrappedGPT = Rec
    model.seqlen = SEQ  # as main.py's get_llm
    for tag, (pn, pm) in (("ria_0.5", (0, 0)), ("ria_2:4", (2, 4))):
        model.load_state_dict(base)
        stats.clear()
        # main.py's defaults; "llama" in args.model is how prune_ria picks its Llama path
        args = argparse.Namespace(model="llama", seed=0, calib_dataset="c4", nsamples=len(calib), seqlen=SEQ,
                                  sparsity_ratio=0.5, sparsity_type="unstructured" if pn == 0 else f"{pn}:{pm}",
                                  prune_method="ria", a=0.5, reconstruction=False, reallocation=False, lsa=False,
                                  importance_score="sum", gptq=False, per_outneuron=False, semi_sparse_acc=False,
                                  fast=False)
        P.prune_ria(args, model, None, torch.device("cuda:0"), prune_n=pn, prune_m=pm)
        for n, m in lins.items():
            res[f"{tag}.mask.{n}"] = m.weight.data == 0
            res[f"{tag}.stat.{n}"] = stats[n]
            res[f"{tag}.w.{n}"] = m.weight.data.clone()
        changed = [k for k, v in model.state_dict().items() if k not in {f"model.layers.{n}.weight" for n in lins}
                   and not torch.equal(v, base[k])]
        assert not changed, changed
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "ref.safetensors" if variant == "as_is" else f"ref_{variant}.safetensors")
    save_file({k: v.contiguous().cpu() for k, v in res.items() if variant == "as_is" or ".mask." in k}, path)
    print(json.dumps({"saved": path, "tensors": len(res)}), flush=True)


def _kind(n):
    return n.split(".", 1)[1]  # '3.mlp.up_proj' -> 'mlp.up_proj'


def _diff(rows, n, ours, theirs):
    d = (ours - theirs).abs()
    r = rows.setdefault(_kind(n), {"n": 0, "differ": 0, "max_abs": 0.0, "d2": 0.0, "r2": 0.0})
    r["n"] += d.numel()
    r["differ"] += int((ours != theirs).sum())
    r["max_abs"] = max(r["max_abs"], d.max().item())
    r["d2"] += d.double().pow(2).sum().item()
    r["r2"] += theirs.double().pow(2).sum().item()


def _table(rows):
    return {k: {"n": r["n"], "differ": r["differ"], "max_abs": r["max_abs"], "rel": (r["d2"] / r["r2"]) ** 0.5}
            for k, r in rows.items()}


def _nf4_margin(w, differ):
    """For NF4 values that differ: how far w / absmax lies from the nearest split point (bitsandbytes computes
    1 / absmax with --use_fast_math, i.e. an approximate reciprocal, so a value within ~1e-7 of a split may round
    the other way)."""
    from .compress import NF4_SPLIT
    x = torch.nn.functional.pad(w.flatten(), (0, -w.numel() % 64)).view(-1, 64)
    v = (x * (1.0 / x.abs().amax(1, keepdim=True))).flatten()[:w.numel()][differ.flatten()]
    return (v[:, None] - torch.tensor(NF4_SPLIT, device=v.device)).abs().min(1).values.max().item() if v.numel() else 0.0


def _ria_margin(w, stat, mine, theirs, s, a=0.5):
    """For RIA masks that differ: how close to a tie the differing weights are in the score built from the authors'
    statistic, relative to the matrix threshold (unstructured) or to the 3rd lowest score of the group of 4 (2:4)."""
    d = mine != theirs
    if not d.any():
        return 0.0
    aw = w.abs()
    sc = (aw / aw.sum(0) + aw / aw.sum(1).reshape(-1, 1)) * torch.sqrt(stat.reshape(1, -1)) ** a
    if s == "2:4":
        g = sc.reshape(sc.shape[0], -1, 4).sort(-1).values
        return ((g[..., 2] - g[..., 1]) / g[..., 2])[d.reshape(d.shape[0], -1, 4).any(-1)].max().item()
    t = torch.sort(sc.flatten())[0][int(sc.numel() * s)]
    return ((sc[d] - t).abs() / t).max().item()


def ours(model_dir, calib_path, out):
    """wm.compress (project venv) on the same weights and rows, compared with the references."""
    from safetensors.torch import load_file
    from .common import decoder_layers, load_model
    from .compress import _layerwise, apply, check, ria
    R = load_file(os.path.join(out, "ref.safetensors"), device="cuda")
    rev = os.path.join(out, "ref_reversed.safetensors")
    R_rev = load_file(rev, device="cuda") if os.path.exists(rev) else None
    calib = calib_rows(calib_path)
    model = load_model(model_dir, torch.float32)
    model.eval()
    base = {k: v.clone() for k, v in model.state_dict().items()}
    lins = lambda: linears(decoder_layers(model))
    w0 = {n: m.weight.detach().clone() for n, m in lins().items()}
    print(json.dumps({"exact_zeros_in_model": sum(int((w == 0).sum()) for w in w0.values()),
                      "weights": sum(w.numel() for w in w0.values())}), flush=True)
    for tag, a in QUANT.items():
        model.load_state_dict(base)
        apply(model, a, calib)
        rows, margin = {}, 0.0
        for n, m in lins().items():  # hqq keeps exact zeros at 0 (this module's rule): so does the reference here
            theirs = R[f"{tag}.{n}"] * (w0[n] != 0) if tag == "hqq" else R[f"{tag}.{n}"]
            _diff(rows, n, m.weight.detach(), theirs)
            if tag == "nf4":
                margin = max(margin, _nf4_margin(w0[n], m.weight.detach() != theirs))
        print(json.dumps({"method": tag, "check": check(model, a), "vs_reference": _table(rows),
                          **({"max_split_distance_where_differ": margin} if tag == "nf4" else {})}), flush=True)
    for tag, a in PRUNE.items():
        s = a["sparsity"]
        kernel, e2e, by_layer, margin = {}, {}, {}, {}
        for n in w0:  # the authors' statistic into our score: the same mask, bit for bit
            mine = ria(w0[n].clone(), {"sq": R[f"{tag}.stat.{n}"]}, s)
            _diff(kernel, n, (mine == 0).float(), R[f"{tag}.mask.{n}"].float())
        model.load_state_dict(base)
        apply(model, a, calib)  # our layer-wise driver and statistic
        for n, m in lins().items():
            w, rw, rm = m.weight.detach(), R[f"{tag}.w.{n}"], R[f"{tag}.mask.{n}"]
            _diff(e2e, n, w, rw)
            layer = int(n.split(".")[0])
            by_layer[layer] = by_layer.get(layer, 0) + int(((w == 0) != rm).sum())
            margin[layer] = max(margin.get(layer, 0.0), _ria_margin(w0[n], R[f"{tag}.stat.{n}"], w == 0, rm, s))
        # teacher-forced: our driver and statistic, but each matrix then takes the authors' pruned weights, so every layer
        # sees the authors' inputs and only the drivers' rounding is left (no compounding of earlier differences)
        model.load_state_dict(base)
        ptr, forced, forced_margin = {m.weight.data_ptr(): n for n, m in lins().items()}, {}, {}

        def follow(w, st):
            n = ptr[w.data_ptr()]  # .float of an fp32 weight is the weight itself
            mine, rm, layer = ria(w, st, s) == 0, R[f"{tag}.mask.{n}"], int(n.split(".")[0])
            forced[layer] = forced.get(layer, 0) + int((mine != rm).sum())
            forced_margin[layer] = max(forced_margin.get(layer, 0.0), _ria_margin(w, R[f"{tag}.stat.{n}"], mine, rm, s))
            return R[f"{tag}.w.{n}"]

        _layerwise(model, calib, follow, need_hessian=False)
        assert all(torch.equal(m.weight, R[f"{tag}.w.{n}"]) for n, m in lins().items())
        nm = lambda w: bool(((w.reshape(w.shape[0], -1, 4) != 0).sum(-1) <= 2).all())
        sp = lambda ws: sum(int((w == 0).sum()) for w in ws) / sum(w.numel() for w in ws)
        per = lambda ws: [min(sp([w]) for w in ws), max(sp([w]) for w in ws)]
        ours_w, ref_w = [m.weight.detach() for m in lins().values()], [R[f"{tag}.w.{n}"] for n in w0]
        itself = {}  # the authors' masks against the authors' masks on the reversed rows
        for n in w0 if R_rev is not None else ():
            layer = int(n.split(".")[0])
            itself[layer] = itself.get(layer, 0) + int((R[f"{tag}.mask.{n}"] != R_rev[f"{tag}.mask.{n}"]).sum())
        print(json.dumps({"method": tag, "check": check(model, a),
                          "sparsity_ours": sp(ours_w), "sparsity_ref": sp(ref_w),
                          "per_matrix_sparsity_ours": per(ours_w), "per_matrix_sparsity_ref": per(ref_w),
                          **({"nm_ok_ours": all(map(nm, ours_w)), "nm_ok_ref": all(map(nm, ref_w))} if s == "2:4" else {}),
                          "kernel_masks_vs_reference": _table(kernel),
                          "end_to_end_weights_vs_reference": _table(e2e),
                          "end_to_end_mask_differences_by_layer": by_layer,
                          "end_to_end_max_tie_margin_by_layer": margin,
                          "teacher_forced_mask_differences_by_layer": forced,
                          "teacher_forced_max_tie_margin_by_layer": forced_margin,
                          **({"reference_vs_itself_rows_reversed_by_layer": itself} if itself else {})}), flush=True)
    for p, q in CHAINS:  # structure only: the quantizer after a prune keeps every pruned weight at 0
        model.load_state_dict(base)
        apply(model, p, calib)
        pruned = {n: m.weight == 0 for n, m in lins().items()}
        apply(model, q, calib)
        print(json.dumps({"program": [p, q], "check": check(model, q),
                          "pruned_still_zero": all(bool((m.weight[pruned[n]] == 0).all()) for n, m in lins().items()),
                          "finite": all(bool(torch.isfinite(m.weight).all()) for m in lins().values())}), flush=True)


def same(model_dir, calib_path, old_py):
    """Every action of wm.selftest_compress with wm/compress.py of the working tree and with old_py, on the same weights
    and rows in one process: every parameter must be equal bit for bit."""
    import importlib.util
    from . import compress as new
    from .common import load_model
    from .selftest_compress import ACTIONS
    spec = importlib.util.spec_from_file_location("wm._compress_old", old_py)  # package wm: its relative imports resolve
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    calib = calib_rows(calib_path)
    model = load_model(model_dir, torch.float32)
    model.eval()
    base = {k: v.clone() for k, v in model.state_dict().items()}
    bad = []
    for a in ACTIONS:
        got = []
        for mod in (old, new):
            model.load_state_dict(base)
            mod.apply(model, a, calib)
            got.append({k: v.clone() for k, v in model.state_dict().items()})
        differ = [k for k in base if not torch.equal(got[0][k], got[1][k])]
        changed = sum(not torch.equal(got[1][k], base[k]) for k in base)
        print(json.dumps({"action": a, "bit_identical": not differ, "tensors_changed_by_the_action": changed,
                          "differ": differ[:5]}), flush=True)
        if differ or not changed:
            bad.append(a)
    print(json.dumps({"old": old_py, "violations": bad}), flush=True)
    sys.exit(1 if bad else 0)


def awqref(model_dir, calib_path, awq_dir, out, group="64"):
    """llm-awq (the clone at awq_dir, refcheck venv) on the same weights and the first 32 calibration rows, one batch
    of 32 x 2048 (our rows in place of pileval), w4 with zero point, groups of `group`: its scales and clips
    (run_awq), applied (apply_awq) and quantized (pseudo_quantize_model_weight) on a fresh copy; saved per Linear as
    the effective weight Q(W s) / s, times s_out on the rows of a linear whose output a later scale was folded into."""
    import transformers
    from safetensors.torch import save_file
    q_config, calib = {"zero_point": True, "q_group_size": int(group)}, calib_rows(calib_path, 32)
    def load():  # no KV cache: with transformers 4.47 the layer kwargs llm-awq captures carry one, and every search
        m = transformers.AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, attn_implementation="sdpa")
        m.config.use_cache = False  # call appended to it
        return m.eval()
    import types
    sys.modules.setdefault("awq_inference_engine", types.ModuleType("awq_inference_engine"))  # its CUDA kernels: not used by
    if "datasets" not in sys.modules:  # the search; datasets only for pileval, which our rows replace
        try:
            import datasets  # noqa: F401
        except ImportError:
            sys.modules["datasets"] = types.ModuleType("datasets")
            sys.modules["datasets"].load_dataset = None
    sys.path.append(awq_dir)  # after every package is imported, so nothing in the repo can shadow one
    import awq.utils.calib_data as CD
    from awq.quantize.pre_quant import apply_awq, run_awq
    from awq.quantize.quantizer import pseudo_quantize_model_weight
    assert os.path.dirname(os.path.dirname(CD.__file__)) == os.path.join(awq_dir, "awq"), CD.__file__
    CD.get_calib_dataset = lambda **k: [calib]  # run_awq imports it at call time
    import awq.quantize.auto_clip as AC
    clip_in, orig_clip = [], AC.auto_clip_layer
    def rec_clip(w, feat, *a, **k):  # the inputs and result of its first 10 clips (layers 0 and 1: v, o, gate, up, down)
        out = orig_clip(w, feat, *a, **k)
        if len(clip_in) < 10:
            x = feat.reshape(-1, feat.shape[-1])
            clip_in.append({"w": w.detach().float().cpu().clone(), "x": x[0::x.shape[0] // 512].float().cpu().clone(),
                            "max": out.reshape(out.shape[0], -1).float().cpu().clone()})
        return out
    AC.auto_clip_layer = rec_clip  # auto_clip_block looks it up in the module at call time
    print(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__, "q_config": q_config,
                      "rows": list(calib.shape)}), flush=True)
    with torch.no_grad():
        res = run_awq(load(), None, w_bit=4, q_config=q_config, n_samples=len(calib), seqlen=SEQ)
        model = load()
        apply_awq(model, res)
        pseudo_quantize_model_weight(model, w_bit=4, q_config=q_config)
    strip = lambda n: n[len("model.layers."):]
    s_in, s_out, out_t = {}, {}, {}
    for prev, names, sc in res["scale"]:
        for n in names:
            s_in[strip(n)] = sc.float()
        if strip(prev) in linears(model.model.layers):  # a Linear before the group: its output rows were divided by s
            s_out[strip(prev)] = sc.float()
    for n, m in linears(model.model.layers).items():
        w = m.weight.data.float().cpu()
        w = w / s_in[n].view(1, -1) if n in s_in else w
        out_t[f"eff.{n}"] = w * s_out[n].view(-1, 1) if n in s_out else w
    out_t.update({f"scale.{n}": v for n, v in s_in.items()})
    for n, v in res["clip"]:  # (rows, groups), on the rows of a folded linear back in its own units (x s_out)
        v = v.reshape(v.shape[0], -1).float().cpu()
        out_t[f"clip.{strip(n)}"] = v * s_out[strip(n)].view(-1, 1) if strip(n) in s_out else v
    out_t.update({f"clipin.{i}.{k}": v for i, c in enumerate(clip_in) for k, v in c.items()})
    os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in out_t.items()}, os.path.join(out, "awq_ref.safetensors"))  # q / k / v share one scale tensor
    print(json.dumps({"saved": os.path.join(out, "awq_ref.safetensors"), "scaled": len(s_in), "folded": sorted(s_out)}), flush=True)


def awqours(model_dir, calib_path, out, group="64"):
    """wm.compress.awq (project venv) on the same weights and 32 rows, compared with awq_ref.safetensors per layer
    type: effective weights and the scale of every scaled group."""
    from safetensors.torch import load_file
    from . import compress
    from .common import decoder_layers, load_model
    R = load_file(os.path.join(out, "awq_ref.safetensors"))
    model = load_model(model_dir, torch.float32)
    compress.AWQ_RECORD = {}
    clip_in, orig_clip = [], compress._awq_clip
    def rec_clip(w, x, *a):  # the inputs of our first 10 clips, in llm-awq's order (layers 0 and 1: v, o, gate, up, down)
        if len(clip_in) < 10:
            clip_in.append((w.cpu().clone(), x.cpu().clone()))
        return orig_clip(w, x, *a)
    compress._awq_clip = rec_clip
    compress.apply(model, {"op": "quant", "method": "awq", "bits": 4, "group": int(group)}, calib_rows(calib_path, 32))
    compress._awq_clip = orig_clip
    g, rel = int(group), lambda a, b: ((a - b).double().norm() / b.double().norm()).item()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    clip_inputs = []  # the same inputs on both sides? our clip on llm-awq's inputs gives its choices?
    for i, (w, x) in enumerate(clip_in):
        rw, rx, rmax = R[f"clipin.{i}.w"], R[f"clipin.{i}.x"], R[f"clipin.{i}.max"]
        mine = orig_clip(rw.to(dev), rx.to(dev), 4, g, 20, 0.5).cpu()
        mmax = torch.stack([mine[:, j:j + g].abs().amax(1) for j in range(0, mine.shape[1], g)], 1)
        torch.manual_seed(i)  # float noise alone: their inputs x (1 + 1e-7 N(0, 1)), the size of the difference between the sides
        noisy = orig_clip((rw * (1 + 1e-7 * torch.randn_like(rw))).to(dev), (rx * (1 + 1e-7 * torch.randn_like(rx))).to(dev), 4, g, 20, 0.5).cpu()
        nmax = torch.stack([noisy[:, j:j + g].abs().amax(1) for j in range(0, noisy.shape[1], g)], 1)
        differs = lambda a: int(((a - rmax).abs() > 1e-6 * rmax.abs() + 1e-9).sum())
        clip_inputs.append({"call": i, "w_rel": rel(w, rw), "x_rel": rel(x, rx), "x_max_abs_diff": (x - rx).abs().max().item(),
                            "groups": rmax.numel(), "ours_on_their_inputs_differs": differs(mmax),
                            "ours_on_their_inputs_1e-7_noise_differs": differs(nmax)})
    lins = {f"{i}.{n}": m for i, l in enumerate(decoder_layers(model)) for n, m in compress._linears(l).items()}
    W, S = {}, {}
    for n, m in lins.items():
        _diff(W, n, m.weight.data.float().cpu(), R[f"eff.{n}"])
    C = {}
    for n, sc in compress.AWQ_RECORD.items():
        if n.startswith("clip."):  # the clamps of the clipped groups: ours are max |w| after clipping, the same where
            m = R[n]  # nothing is clipped; a choice differs when the two differ beyond float rounding
            c = C.setdefault(_kind(n[5:]), {"groups": 0, "choice_differs": 0, "by_layer": {}})
            c["groups"] += m.numel()
            k = int(((sc.float() - m).abs() > 1e-6 * m.abs().clamp(min=1e-12) + 1e-9).sum())
            c["choice_differs"] += k
            c["by_layer"][n[5:].split(".")[0]] = k
        else:
            _diff(S, n, sc.float(), R[f"scale.{n}"])
    missing = sorted(set(k[6:] for k in R if k.startswith("scale.")) ^ {k for k in compress.AWQ_RECORD if not k.startswith("clip.")})
    res = {"model": model_dir, "group": int(group), "rows": 32, "effective_weights": _table(W), "scales": _table(S),
           "scaled_groups_only_one_side": missing, "clip_choices": C, "clip_inputs_layers_0_1": clip_inputs}
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(os.path.join(out, "awq_check.json"), "w"), indent=1)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"ref": ref, "ours": ours, "same": same, "awqref": awqref, "awqours": awqours}[cmd](*rest)
