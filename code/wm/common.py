"""Paths, token data and model loading shared by actions and labels."""
import functools
import hashlib
import json
import os
import time

import numpy as np
import torch

DATA = os.environ.get("LLMWM_DATA", "llmwm-data")
TOKENS = os.path.join(DATA, "tokens")
T = 2048


def vocab_tag(tokenizer):
    """12-hex hash of the vocabulary: models whose tokenizers map text to the same ids share token files."""
    return hashlib.sha1(json.dumps(sorted(tokenizer.get_vocab().items())).encode()).hexdigest()[:12]


@functools.lru_cache(None)
def token_dir(model_dir):
    """Token files of a model = TOKENS/<vocab tag>/ (built by data/prepare.py with the same tokenizer)."""
    from transformers import AutoTokenizer
    v = os.environ.get("LLMWM_TOKENS_VARIANT")  # BOS check: tokens/<tag>_<variant> (wm.bos_check)
    d = os.path.join(TOKENS, vocab_tag(AutoTokenizer.from_pretrained(model_dir)) + (f"_{v}" if v else ""))
    if not os.path.exists(os.path.join(d, "manifest.json")):
        raise FileNotFoundError(f"no token files for the tokenizer of {model_dir} (expected {d}); run data/prepare.py")
    return d


def rows(tok_dir, split, start=0, n=None):
    """Packed token rows of a split as an int64 CPU tensor of shape (n, 2048)."""
    a = np.memmap(os.path.join(tok_dir, split + ".u32"), dtype=np.uint32, mode="r").reshape(-1, T)
    return torch.from_numpy(np.asarray(a[start: None if n is None else start + n], dtype=np.int64))


def load_model(path, dtype=torch.bfloat16, device="cuda", kernels=False):
    """Causal LM of any family; qwen3_5 checkpoints are vision-language, so they load their own class."""
    from transformers import AutoConfig, AutoModelForCausalLM
    if AutoConfig.from_pretrained(path).model_type == "qwen3_5":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration as cls
    else:
        cls = AutoModelForCausalLM
    try:
        return cls.from_pretrained(path, dtype=dtype, device_map={"": device}, attn_implementation="sdpa",
                                   use_kernels=kernels)
    except ValueError as e:  # BLOOM (v3) has no SDPA path in transformers: its own attention, unchanged elsewhere
        if "scaled_dot_product_attention" not in str(e):
            raise
        return cls.from_pretrained(path, dtype=dtype, device_map={"": device}, attn_implementation="eager",
                                   use_kernels=kernels)


def stored_dtype(model_dir):
    """The dtype a checkpoint is stored in, from its config.json (fp16 for Pythia, bf16 for most
    families). Children are stored in their root's dtype, so storage adds no rounding beyond the
    root's own format (issue). Fails rather than guess when the config does not say."""
    c = json.load(open(os.path.join(model_dir, "config.json")))
    tc = c.get("text_config") or {}
    name = c.get("dtype") or c.get("torch_dtype") or tc.get("dtype") or tc.get("torch_dtype")
    if name is None:  # e.g. BLOOM's intermediate checkpoints: read it from the weight files themselves
        name = weights_dtype(model_dir)
    if name not in ("float16", "bfloat16", "float32"):
        raise ValueError(f"{model_dir}: storage dtype {name!r} not stated in config.json")
    return getattr(torch, name)


def weights_dtype(model_dir):
    """The one floating dtype of a checkpoint's stored tensors (safetensors headers, else the .bin files memory-mapped),
    or None if there are several or none."""
    import glob
    import struct
    names = {"F16": "float16", "BF16": "bfloat16", "F32": "float32"}
    found = set()
    for f in glob.glob(os.path.join(model_dir, "*.safetensors")):
        with open(f, "rb") as fh:
            head = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        found |= {names.get(v["dtype"], v["dtype"]) for k, v in head.items() if k != "__metadata__"}
    if not found:
        for f in glob.glob(os.path.join(model_dir, "*.bin")):
            sd = torch.load(f, map_location="cpu", mmap=True, weights_only=True)
            found |= {str(t.dtype).replace("torch.", "") for t in sd.values() if t.is_floating_point()}
    return found.pop() if len(found) == 1 else None


def decoder_layers(model):
    """model.language_model.layers (VLM), model.layers (Llama / Qwen / OLMo), gpt_neox.layers (Pythia),
    model.decoder.layers (OPT), transformer.h (BLOOM)."""
    for path in ("model.language_model.layers", "model.layers", "gpt_neox.layers", "model.decoder.layers", "transformer.h"):
        x = model
        try:
            for a in path.split("."):
                x = getattr(x, a)
            return x
        except AttributeError:
            continue
    raise ValueError(f"no decoder-layer list in {type(model).__name__}")


def text_config(model):
    return model.config.get_text_config()


class Timer:
    """GPU-seconds per named part (wall time x GPUs), the cost unit in the evaluation protocol (docs/evaluation_spec.md)."""

    def __init__(self, gpus=1):
        self.gpus, self.parts = gpus, {}

    def __call__(self, name):
        timer = self

        class _Ctx:
            def __enter__(self):
                torch.cuda.synchronize()
                self.t = time.time()

            def __exit__(self, *exc):
                torch.cuda.synchronize()
                timer.parts[name] = round(timer.parts.get(name, 0) + (time.time() - self.t) * timer.gpus, 1)

        return _Ctx()


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
