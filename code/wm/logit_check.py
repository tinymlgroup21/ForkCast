"""accept a converted or config-patched checkpoint only if, in transformers 5.17, it computes what the
implementation it was released with computes, on a text that is no label set (data/logit_check_text.txt, four
passages written for this check: prose and a code snippet, never C4, FineWeb-Edu, WikiText or wiki26).

  python -m wm.logit_check patch SRC OUT 'OVERRIDE_JSON'        # copy as wm.convert_config: links + patched config.json
  python -m wm.logit_check tokens MODEL_DIR TOKENS.npy [N]      # one row per passage, N tokens (default 256)
  the olmo environment/bin/python -I data/hf_ref.py ORIG_DIR TOKENS.npy REF.npy DTYPE [CODE.json EXTRA]   # reference
  python -m wm.logit_check compare MODEL_DIR TOKENS.npy REF.npy OUT.json DTYPE [ATTN]   # ours (5.17), CPU
  python -m wm.logit_check diff A.npy B.npy OUT.json            # two saved outputs, e.g. both from transformers 4.46.3

Rows are tokenized by MODEL_DIR's tokenizer (transformers 5.17, as data/prepare.py); a tokenizer that adds BOS by
default gets BOS in place of the first token (the rule), so the check sees the framing of the labels. If MODEL_DIR
holds a sentencepiece tokenizer.model, its ids for the same text are compared too (tokenizer parity). fp32 passes if
every per-token log-prob is within 5e-3 nats, the mean difference below 5e-4, the mean NLL within 1e-4 and the argmax
the same at >= 99.9% of positions. The bound is set by the noise between the two stacks, measured on an unconverted
native Llama (MiniCPM5-1B-Base: up to 8.8e-4 nats), not by the conversion; a wrong head grouping in the conversion
(scratch test) moves log-probs by nats. bf16 and fp64 are reported next to it. No loss on any label set is computed.
"""
import json
import os
import sys

import numpy as np
import torch

TEXT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "logit_check_text.txt")


def patch(src, out, override):
    """The layout of wm.convert_config (symlinks to every file of SRC except config.json, patched with OVERRIDE), without
    its val_fwe check: the check of this module runs on TEXT instead."""
    over = json.loads(override)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(src):
        d = os.path.join(out, f)
        if f != "config.json" and not os.path.lexists(d):
            os.symlink(os.path.realpath(os.path.join(src, f)), d)
    cfg = json.load(open(os.path.join(src, "config.json")))
    cfg.update(over)
    cfg["converted_from"] = {"format": "config override", "override": over, "snapshot": os.path.realpath(src)}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    print(json.dumps({"patched": out, "override": over}))


def passages():
    return [p.strip("\n") + "\n" for p in open(TEXT).read().split("=====\n")]


def make_rows(tok, n):
    """One row per passage, its first n tokens; BOS in place of the first token if the tokenizer adds BOS by default."""
    probe = tok("Hello world")["input_ids"]
    adds_bos = tok.bos_token_id is not None and len(probe) > 0 and probe[0] == tok.bos_token_id
    rows = []
    for p in passages():
        ids = tok(p, add_special_tokens=False)["input_ids"]
        assert len(ids) >= n, (len(ids), n)
        ids = ids[:n]
        if adds_bos:
            ids[0] = tok.bos_token_id
        rows.append(ids)
    return np.array(rows, dtype=np.int64), adds_bos


def tokens(model_dir, out, n=256):
    from transformers import AutoTokenizer
    n = int(n)
    tok = AutoTokenizer.from_pretrained(model_dir)
    parts = passages()
    ids, adds_bos = make_rows(tok, n)
    sp_equal = None
    spm = os.path.join(model_dir, "tokenizer.model")
    if os.path.exists(spm):
        import sentencepiece
        sp = sentencepiece.SentencePieceProcessor(model_file=spm)
        sp_equal = [sp.encode(p) == tok(p, add_special_tokens=False)["input_ids"] for p in parts]
    np.save(out, ids)
    info = {"model_dir": model_dir, "tokenizer_class": type(tok).__name__, "adds_bos_by_default": adds_bos,
            "bos_token_id": tok.bos_token_id, "rows": ids.shape[0], "n": n, "max_id": int(ids.max()),
            "passage_tokens": [len(tok(p, add_special_tokens=False)["input_ids"]) for p in parts],
            "roundtrip_equal": [tok.decode(tok(p, add_special_tokens=False)["input_ids"]) == p for p in parts],
            "sentencepiece_ids_equal": sp_equal}
    json.dump(info, open(out[:-4] + ".json", "w"), indent=1)
    print(json.dumps(info))


def compare(model_dir, toks, ref, out, dtype="float32", attn="sdpa"):
    """attn sdpa = the labels' loader (wm.common.load_model); eager = the reference's attention, for the diagnosis."""
    from .common import load_model
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(max(1, len(os.sched_getaffinity(0))))
    if attn == "sdpa":
        model = load_model(model_dir, getattr(torch, dtype), device="cpu").eval()
    else:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=getattr(torch, dtype), device_map={"": "cpu"},
                                                     attn_implementation=attn).eval()
    x = torch.from_numpy(np.load(toks))
    with torch.no_grad():
        logits = model(input_ids=x).logits.float()
    lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, x[:, 1:, None])[..., 0].numpy()
    am = logits[:, :-1].argmax(-1).numpy()
    r = np.load(ref)
    d = np.abs(lp - r[0])
    res = {"model_dir": model_dir, "class": type(model).__name__, "dtype": dtype, "attn": model.config._attn_implementation,
           "rope_parameters": getattr(model.config, "rope_parameters", None), "positions": int(d.size),
           "max_abs_logprob_diff": float(d.max()), "mean_abs_logprob_diff": float(d.mean()),
           "mean_nll_ours": float(-lp.mean()), "mean_nll_ref": float(-r[0].mean()),
           "argmax_agree": float((am == r[1].astype(np.int64)).mean())}
    # fp32 bound: an unconverted native Llama (MiniCPM5-1B-Base) differs by up to 8.8e-4 nats between transformers 4.46.3 /
    # torch 2.5.1 and 5.17 / torch 2.11 on this text (wm.convert_check's 1e-4, set on DataDecide-1B, is not reachable here);
    # a wrong head grouping gives errors of order 1 nat. bf16 and fp64 (fp32 norms and softmax inside) are reported only.
    res["tolerance"] = {"max_abs": 5e-3, "mean_abs": 5e-4, "argmax_agree": 0.999, "mean_nll_abs": 1e-4} if dtype == "float32" else None
    res["pass"] = (res["max_abs_logprob_diff"] < 5e-3 and res["mean_abs_logprob_diff"] < 5e-4 and res["argmax_agree"] >= 0.999
                   and abs(res["mean_nll_ours"] - res["mean_nll_ref"]) < 1e-4) if dtype == "float32" else None
    np.save(out[:-5] + ".npy", np.stack([lp, am.astype(np.float32)]))  # ours, in the reference's format (for `diff`)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))
    sys.exit(0 if res["pass"] in (True, None) else 1)


def diff(a, b, out):
    """Two saved [log-prob, argmax] arrays (data/hf_ref.py or `compare` outputs), e.g. the remote-code original and the
    converted model in the same transformers / torch stack, which separates the conversion from the stack's rounding."""
    x, y = np.load(a), np.load(b)
    d = np.abs(x[0] - y[0])
    i = np.unravel_index(int(d.argmax()), d.shape)
    res = {"a": a, "b": b, "positions": int(d.size), "max_abs_logprob_diff": float(d.max()), "mean_abs_logprob_diff": float(d.mean()),
           "p99_abs_logprob_diff": float(np.quantile(d, 0.99)), "at_max": {"row": int(i[0]), "pos": int(i[1]), "logprob_a": float(x[0][i])},
           "mean_nll_a": float(-x[0].mean()), "mean_nll_b": float(-y[0].mean()), "argmax_agree": float((x[1] == y[1]).mean())}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    {"patch": patch, "tokens": tokens, "compare": compare, "diff": diff}[sys.argv[1]](*sys.argv[2:])
