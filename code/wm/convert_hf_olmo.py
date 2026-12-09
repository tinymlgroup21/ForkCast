"""batch 3b: DataDecide checkpoints (`hf_olmo`, which transformers 5.17 cannot load) converted to the Llama layout.

  python -m wm.convert_hf_olmo SNAPSHOT_DIR OUT_DIR        # CPU job; tensors are copied, never recomputed

The hf_olmo block of DataDecide (config: rms norm with affine, no bias, no QK norm, no clip_qkv, SwiGLU, RoPE theta 1e4,
untied output, pre-norm) is a Llama block:
  wte -> embed_tokens; blocks.i.att_proj (fused, rows q | k | v) -> q_proj / k_proj / v_proj; attn_out -> o_proj;
  ff_proj (rows: the first half is the value, the second the gate, as OLMo's SwiGLU `x, gate = x.chunk(2); silu(gate) * x`)
  -> up_proj / gate_proj; ff_out -> down_proj; attn_norm / ff_norm -> input_layernorm / post_attention_layernorm;
  ln_f -> norm; ff_out (top level) -> lm_head. vocab = embedding_size (50304: the padded rows exist in both).
Anything else in the config refuses the conversion. Accepted only after wm.convert_check: per-token log-probs equal to
ai2-olmo's own forward pass.
"""
import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file

EXPECT = {"activation_type": "swiglu", "alibi": False, "attention_layer_norm": False, "bias_for_layer_norm": False,
          "block_type": "sequential", "clip_qkv": None, "include_bias": False, "layer_norm_type": "rms",
          "layer_norm_with_affine": True, "multi_query_attention": None, "n_kv_heads": None, "norm_after": False,
          "rope": True, "scale_logits": False, "weight_tying": False, "embedding_layer_norm": False}


def convert(src, out):
    c = json.load(open(os.path.join(src, "config.json")))
    bad = {k: c.get(k) for k, v in EXPECT.items() if c.get(k) != v}
    assert not bad, f"not a Llama-equivalent hf_olmo block: {bad}"
    d, L, H = c["d_model"], c["n_layers"], c["n_heads"]
    sd = {}
    for f in sorted(os.listdir(src)):
        if f.endswith(".safetensors"):
            sd.update(load_file(os.path.join(src, f)))
    p = "model.transformer."
    ff = sd[f"{p}blocks.0.ff_proj.weight"].shape[0] // 2
    o = {"model.embed_tokens.weight": sd[f"{p}wte.weight"], "model.norm.weight": sd[f"{p}ln_f.weight"],
         "lm_head.weight": sd[f"{p}ff_out.weight"]}
    for i in range(L):
        b = f"{p}blocks.{i}."
        q, k, v = sd[b + "att_proj.weight"].split(d, dim=0)
        up, gate = sd[b + "ff_proj.weight"].split(ff, dim=0)
        o.update({f"model.layers.{i}.self_attn.q_proj.weight": q, f"model.layers.{i}.self_attn.k_proj.weight": k,
                  f"model.layers.{i}.self_attn.v_proj.weight": v, f"model.layers.{i}.self_attn.o_proj.weight": sd[b + "attn_out.weight"],
                  f"model.layers.{i}.mlp.up_proj.weight": up, f"model.layers.{i}.mlp.gate_proj.weight": gate,
                  f"model.layers.{i}.mlp.down_proj.weight": sd[b + "ff_out.weight"],
                  f"model.layers.{i}.input_layernorm.weight": sd[b + "attn_norm.weight"],
                  f"model.layers.{i}.post_attention_layernorm.weight": sd[b + "ff_norm.weight"]})
    used = {k for k in sd if k.startswith(p)}
    assert len(used) == len(sd) == 3 + 6 * L, f"unexpected tensors: {len(sd)} for {L} blocks"
    os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in o.items()}, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    cfg = {"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": d, "num_hidden_layers": L,
           "num_attention_heads": H, "num_key_value_heads": H, "intermediate_size": ff, "hidden_act": "silu",
           "rms_norm_eps": c["layer_norm_eps"], "rope_theta": float(c["rope_theta"]), "max_position_embeddings": c["max_sequence_length"],
           "vocab_size": c["embedding_size"], "tie_word_embeddings": False, "attention_bias": False, "mlp_bias": False,
           "bos_token_id": c.get("bos_token_id"), "eos_token_id": c["eos_token_id"], "pad_token_id": c["pad_token_id"],
           "torch_dtype": c["torch_dtype"], "converted_from": {"format": "hf_olmo", "snapshot": os.path.realpath(src)}}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "generation_config.json"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
    print(json.dumps({"out": out, "layers": L, "d_model": d, "heads": H, "intermediate": ff, "tensors": len(o)}))


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
