"""InternLM2 / InternLM2.5 checkpoints (`internlm2`, remote code only, which transformers 5.17 cannot
load) converted to the Llama layout.

  python -m wm.convert_internlm2 SNAPSHOT_DIR OUT_DIR        # CPU job; tensors are copied, never recomputed

The internlm2 block (modeling_internlm2.py of internlm/internlm2_5-1_8b @ d5dd991c, read in full before any use) is a
Llama block:
  model.tok_embeddings -> model.embed_tokens; layers.i.attention.wqkv (fused; its rows are grouped per KV head h as
  [the G query heads h*G .. h*G+G-1, k_h, v_h], G = heads / kv_heads: `rearrange(qkv, "b q (h gs d) -> b q h gs d",
  gs=2+G)` in InternLM2Attention.forward) -> q_proj / k_proj / v_proj; attention.wo -> o_proj; feed_forward.w1 / w3 / w2
  (`w2(silu(w1(x)) * w3(x))`) -> gate_proj / up_proj / down_proj; attention_norm / ffn_norm -> input_layernorm /
  post_attention_layernorm (RMSNorm as Llama's); model.norm -> model.norm; output -> lm_head. RoPE: rotate_half over the
  whole head (the HF convention), inv_freq = 1 / theta^(2i/d) as Llama's; the dynamic NTK scaling of the config acts only
  beyond max_position_embeddings in both implementations and is kept (rope_type dynamic). Scores are scaled by
  1/sqrt(head_dim), softmax in fp32, no biases. This is the mapping of InternLM's own tools/convert2llama.py
  (InternLM/InternLM @ 68fdc713). Anything else in the config or the tensors refuses the conversion.
The tokenizer: tokenizer.json / tokenizer.model are copied; tokenizer_config.json names PreTrainedTokenizerFast (the
tokenizer.json pipeline, no remote code) instead of the remote InternLM2Tokenizer, everything else kept.
Accepted only after wm.logit_check: per-token log-probs of the remote-code original (transformers 4.46.3) and of the
converted model (transformers 5.17) on data/logit_check_text.txt, which is no label set.
"""
import json
import os
import shutil
import sys

import torch

EXPECT = {"model_type": "internlm2", "bias": False, "hidden_act": "silu", "tie_word_embeddings": False}


def load_state(src):
    files = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
    if files:
        from safetensors.torch import load_file
        sd = {}
        for f in files:
            sd.update(load_file(os.path.join(src, f)))
        return sd, files
    files = sorted(f for f in os.listdir(src) if f.startswith("pytorch_model") and f.endswith(".bin"))
    assert files, f"no weights in {src}"
    sd = {}
    for f in files:  # weights_only: tensors and containers only, no pickled code
        sd.update(torch.load(os.path.join(src, f), map_location="cpu", weights_only=True))
    return sd, files


def convert(src, out):
    c = json.load(open(os.path.join(src, "config.json")))
    bad = {k: c.get(k) for k, v in EXPECT.items() if c.get(k) != v}
    if c.get("pretraining_tp", 1) != 1:
        bad["pretraining_tp"] = c["pretraining_tp"]
    rs = c.get("rope_scaling")
    if rs is not None and (set(rs) != {"type", "factor"} or rs["type"] not in ("dynamic", "linear")):
        bad["rope_scaling"] = rs
    assert not bad, f"not a Llama-equivalent internlm2 block: {bad}"
    d, L, H, KV = c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"]
    hd, G, ff, V = d // H, H // KV, c["intermediate_size"], c["vocab_size"]
    assert hd * H == d and G * KV == H, (d, H, KV)
    sd, files = load_state(src)
    dropped = sorted(k for k in sd if k.endswith("rotary_emb.inv_freq"))  # non-persistent buffer in this code version
    for k in dropped:
        del sd[k]
    p = "model."
    o = {"model.embed_tokens.weight": sd.pop(p + "tok_embeddings.weight"), "model.norm.weight": sd.pop(p + "norm.weight"),
         "lm_head.weight": sd.pop("output.weight")}
    assert o["model.embed_tokens.weight"].shape == (V, d) and o["lm_head.weight"].shape == (V, d)
    dtypes = {t.dtype for t in o.values()}
    for i in range(L):
        b, n = f"{p}layers.{i}.", f"model.layers.{i}."
        w = sd.pop(b + "attention.wqkv.weight")
        assert w.shape == ((H + 2 * KV) * hd, d), w.shape
        w = w.view(KV, G + 2, hd, d)
        q, k, v = w[:, :G], w[:, G], w[:, G + 1]  # (KV, G, hd, d), (KV, hd, d), (KV, hd, d)
        o.update({n + "self_attn.q_proj.weight": q.reshape(H * hd, d).clone(), n + "self_attn.k_proj.weight": k.reshape(KV * hd, d).clone(),
                  n + "self_attn.v_proj.weight": v.reshape(KV * hd, d).clone(), n + "self_attn.o_proj.weight": sd.pop(b + "attention.wo.weight"),
                  n + "mlp.gate_proj.weight": sd.pop(b + "feed_forward.w1.weight"), n + "mlp.up_proj.weight": sd.pop(b + "feed_forward.w3.weight"),
                  n + "mlp.down_proj.weight": sd.pop(b + "feed_forward.w2.weight"),
                  n + "input_layernorm.weight": sd.pop(b + "attention_norm.weight"),
                  n + "post_attention_layernorm.weight": sd.pop(b + "ffn_norm.weight")})
        assert o[n + "self_attn.o_proj.weight"].shape == (d, H * hd) and o[n + "mlp.gate_proj.weight"].shape == (ff, d)
    assert not sd, f"unexpected tensors: {sorted(sd)[:10]}"
    dtypes |= {t.dtype for t in o.values()}
    assert len(dtypes) == 1, dtypes
    dtype = str(dtypes.pop()).replace("torch.", "")
    assert dtype == c.get("torch_dtype", dtype), (dtype, c.get("torch_dtype"))
    os.makedirs(out, exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: t.contiguous() for k, t in o.items()}, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": d, "num_hidden_layers": L,
           "num_attention_heads": H, "num_key_value_heads": KV, "head_dim": hd, "intermediate_size": ff, "hidden_act": "silu",
           "rms_norm_eps": c["rms_norm_eps"], "rope_theta": float(c["rope_theta"]),
           "rope_scaling": None if rs is None else {"rope_type": rs["type"], "factor": float(rs["factor"])},
           "max_position_embeddings": c["max_position_embeddings"], "vocab_size": V, "tie_word_embeddings": False,
           "attention_bias": False, "mlp_bias": False, "bos_token_id": c.get("bos_token_id"), "eos_token_id": c.get("eos_token_id"),
           "pad_token_id": c.get("pad_token_id"), "torch_dtype": dtype,
           "converted_from": {"format": "internlm2", "snapshot": os.path.realpath(src), "weights": files, "dropped": dropped}}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    for f in ("tokenizer.json", "tokenizer.model", "special_tokens_map.json", "added_tokens.json", "generation_config.json"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
    t = json.load(open(os.path.join(src, "tokenizer_config.json")))
    t.pop("auto_map", None)
    t["tokenizer_class"] = "PreTrainedTokenizerFast"
    json.dump(t, open(os.path.join(out, "tokenizer_config.json"), "w"), indent=1)
    print(json.dumps({"out": out, "layers": L, "hidden": d, "heads": H, "kv_heads": KV, "head_dim": hd, "intermediate": ff,
                      "vocab": V, "dtype": dtype, "tensors": len(o), "dropped": len(dropped)}))


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
