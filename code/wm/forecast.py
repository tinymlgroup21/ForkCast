"""Choose how to compress your own checkpoint: ForkCast forecasts every recipe that reaches a compression target.

  python -m wm.forecast MODEL --target 50%+4bit --predictor CKPT   # best recipes to reach 50% sparsity and 4 bits
  python -m wm.forecast MODEL --predictor CKPT                     # overview: the best recipe for 4bit, 50%, 2:4, 50%+4bit
  python -m wm.forecast MODEL --target 4bit --dry-run              # measure the state and print a prompt only

MODEL is a Hugging Face repo id (with --revision) or a local folder; CKPT is a trained ForkCast predictor (a folder
written by `python -m wm.predictor train`, or a Hugging Face repo id).

A compression target is the final sparsity and bit width you want (the "candidate set" of the evaluation). Many recipes
reach the same target: another pruning method or quantizer, a recovery step (LoRA or full fine-tuning) before or after
pruning, continued pretraining first. They differ in how much quality they cost, and ForkCast ranks them.

What it does:
  1. Measures the checkpoint's state as the dataset does (wm.labels): the model fields and the probe state on the
     64 probe rows (FineWeb-Edu sample-10BT, file 002, rows 128-191 of packed 2048-token rows, data/prepare.py
     framing), with fp32 weights. Only the first row group of that file is streamed. --state-out saves the state and
     --state reuses it, so the probe runs once per checkpoint. Checked on Pythia-70M (seed 1, step 143000) on CPU:
     72 of the 80 stored state values agree within 0.5% (the probe NLL within 1e-5); the 8 gradient ratios came out
     7-21% lower with transformers 4.57 on CPU, so use the pinned environment (env/requirements.txt) for forecasts.
  2. Lists every valid program (wm.programs) of up to --max-actions actions that ends at the target, and writes one
     prompt per program (wm.predictor.prompt, masked: no family or checkpoint name).
  3. Samples the predictor --samples times per program at temperature 1; the median is the forecast and the 10th
     and 90th percentiles give an 80% range.
  4. Per target, prints the recipes ranked by the forecast change in held-out C4 loss (nats/token, lower is better),
     each with its estimated GPU-hours (the cost model of wm.cost), and compares ForkCast's pick with the default
     recipe (SparseGPT to the target sparsity, then GPTQ to the target bits, as in wm.decision). Every forecast goes
     to --out (CSV).

Options:
  --target T[,T...]      compression target(s): a sparsity (30%, 50% or 2:4), a bit width (4bit, 6bit or 8bit), or
                         both joined by "+", e.g. 50%+4bit. Default: 4bit,50%,2:4,50%+4bit with --max-actions 2
  --max-actions N        longest recipe to consider, 1-4 (default 3; recipes per target at 3: 4bit 24, 50% 264,
                         50%+4bit 88; at 4: 50%+4bit 528)
  --programs SPEC        instead of a target, an explicit list: anchors (12 programs), single (every single action),
                         all:N, or a JSON file with a list of programs (each a list of actions as in wm.programs, e.g.
                         [[{"op": "quant", "method": "gptq", "bits": 4, "act_order": true}]]); grouped by target
  --budget H             leave out recipes estimated to cost more than H GPU-hours
  --top K                recipes shown per target (default 10; the CSV has all)
  --revision REV         revision of MODEL on the Hub (a branch, tag or commit; Pythia steps are e.g. step64000)
  --stage-frac X         the fraction of its training schedule the checkpoint has seen (0-1), if known
  --params N             nominal parameter count (default: the measured count rounded to 2 digits, e.g. 7e7)
  --samples K            samples per program (default 32)
  --device DEV           cuda, mps or cpu (default: cuda if available, else cpu)
  --probe-rows N         probe rows (default 64, as in the dataset; fewer is faster but out of distribution)
  --state FILE / --state-out FILE   reuse / save the measured state (JSON)
  --out FILE             CSV with every forecast (default forecast.csv)
"""
import argparse
import csv
import json
import os
import statistics
import sys

import numpy as np
import torch

from .predictor import TARGETS_V2, parse, prompt, stop_ids, words
from .programs import ANCHORS, C, P, Q, R, all_programs, key, valid

T = 2048
FWE = "HuggingFaceFW/fineweb-edu"
PROBE_FILE = "sample/10BT/002_00000.parquet"
PROBE_ROWS = (128, 192)  # rows of file 002 after packing (data/prepare.py: calib 0-127, probe 128-191, calib2 192-319)
ASKED = [t for t in TARGETS_V2 if t[1] != "accloss"]  # NLL targets; accuracy loss needs the downstream labels
SPARSITIES = {"30%": 0.3, "50%": 0.5, "2:4": "2:4"}
BITS = (4, 6, 8)
OVERVIEW = "4bit,50%,2:4,50%+4bit"


# ---------------------------------------------------------------- state

def framing(tok):
    """Document framing of data/prepare.py: [BOS] text SEP, BOS also at the start of every packed row if the
    tokenizer adds it by default."""
    vocab = tok.get_vocab()
    sep = next((s for s in ("<|endoftext|>", "<|end_of_text|>") if s in vocab), tok.eos_token)
    if sep is None or sep not in vocab:
        raise ValueError("the tokenizer has no document separator")
    first = tok("a")["input_ids"][0]
    bos = tok.bos_token if tok.bos_token is not None and first == tok.bos_token_id else None
    return {"sep": vocab[sep], "bos": vocab[bos] if bos else None}


def probe_rows(tok, n=64, cache_dir=None):
    """The probe rows of the dataset for this tokenizer, as an int64 tensor (n, 2048). Cached per vocabulary."""
    from .common import vocab_tag
    cache_dir = cache_dir or os.path.join(os.path.expanduser("~"), ".cache", "forkcast")
    path = os.path.join(cache_dir, f"probe_{vocab_tag(tok)}.npy")
    if not os.path.exists(path):
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
        fr = framing(tok)
        pre = (fr["bos"],) if fr["bos"] is not None else ()
        need = PROBE_ROWS[1] * T
        ids = []
        with HfFileSystem().open(f"datasets/{FWE}/{PROBE_FILE}", "rb") as f:
            for batch in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=["text"]):
                for d in tok(batch.column(0).to_pylist(), add_special_tokens=False)["input_ids"]:
                    ids.extend((*pre, *d, fr["sep"]))
                if len(ids) >= need:
                    break
        a = np.asarray(ids[:need], dtype=np.int64).reshape(-1, T)[PROBE_ROWS[0]:PROBE_ROWS[1]]
        if fr["bos"] is not None:
            a[:, 0] = fr["bos"]
        os.makedirs(cache_dir, exist_ok=True)
        np.save(path, a)
    return torch.from_numpy(np.load(path)[:n])


def local_dir(model, revision=None):
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download
    return snapshot_download(model, revision=revision,
                             allow_patterns=["*.json", "*.safetensors", "*.bin", "tokenizer*", "*.model", "*.txt", "*.tiktoken"])


def measure_state(model_dir, device, n_rows=64):
    """The model fields and the probe state of a checkpoint (wm.labels), with fp32 weights."""
    from transformers import AutoTokenizer
    from .common import load_model
    from .labels import model_fields, probe
    tok = AutoTokenizer.from_pretrained(model_dir)
    x = probe_rows(tok, n_rows)
    model = load_model(model_dir, torch.float32, device=device)
    state, _ = probe(model, x)
    fields = model_fields(model)
    del model
    return {"model": fields, "state": state, "probe_rows": int(len(x))}


# ---------------------------------------------------------------- targets and recipes

def parse_target(spec):
    """'50%+4bit' -> (0.5, 4); '2:4' -> ('2:4', None); '4bit' -> (None, 4)."""
    sparsity, bits = None, None
    for tok in spec.lower().replace(" ", "").split("+"):
        if tok in SPARSITIES:
            sparsity = SPARSITIES[tok]
        elif tok.endswith(("bit", "bits")) and tok.rstrip("bits").isdigit() and int(tok.rstrip("bits")) in BITS:
            bits = int(tok.rstrip("bits"))
        else:
            sys.exit(f"unknown target part {tok!r} in {spec!r}: use a sparsity ({', '.join(SPARSITIES)}), "
                     f"a bit width ({', '.join(f'{b}bit' for b in BITS)}) or both, e.g. 50%+4bit")
    return sparsity, bits


def target_of(program):
    """(final sparsity or None, final bits or None) of a program: its compression target."""
    sparsity, bits = None, None
    for a in program:
        if a["op"] == "prune":
            sparsity = a["sparsity"]
        elif a["op"] == "quant":
            bits = a["bits"]
    return sparsity, bits


def target_name(target):
    sparsity, bits = target
    parts = []
    if sparsity is not None:
        parts.append("2:4 sparse" if sparsity == "2:4" else f"{int(sparsity * 100)}% sparse")
    if bits is not None:
        parts.append(f"{bits}-bit")
    return " + ".join(parts) or "no compression"


def default_recipe(target):
    """SparseGPT to the target sparsity, then GPTQ to the target bits (the defaults of wm.decision)."""
    sparsity, bits = target
    prog = []
    if sparsity is not None:
        prog.append({"op": "prune", "method": "sparsegpt", "sparsity": sparsity})
    if bits is not None:
        prog.append({"op": "quant", "method": "gptq", "bits": bits, "act_order": True})
    return tuple(prog)


def recipes(target, max_actions):
    return [p for p in all_programs(max_actions) if target_of(p) == target]


def candidates(spec):
    if spec.endswith(".json") and os.path.exists(spec):
        progs = [tuple(p) for p in json.load(open(spec))]
        bad = [p for p in progs if not valid(p)]
        if bad:
            sys.exit(f"not a valid program (see wm.programs): {bad[0]}")
        return progs
    out = []
    for part in spec.split("+"):
        if part == "anchors":
            out += list(ANCHORS)
        elif part == "single":
            out += [(a,) for a in P + Q + R + C]
        elif part.startswith("all:"):
            out += all_programs(int(part[4:]))
        else:
            sys.exit(f"unknown program set {part!r}")
    seen, uniq = set(), []
    for p in out:
        k = tuple(map(key, p))
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    return uniq


def gpu_hours(program, n):
    """Estimated GPU-hours to run a program on a model of n parameters (the cost model of wm.cost: training at the
    measured MFU of its size, LoRA costed like full fine-tuning; 35 s per compression step at 0.6B, linear in n)."""
    from .cost import PEAK_FLOPS, TOKENS_B, lin, mfu
    train = sum(a["budget"] * TOKENS_B * 6 * n / (PEAK_FLOPS * mfu(n)) for a in program if a["op"] == "train")
    compress = sum(lin(35, n) for a in program if a["op"] in ("prune", "quant"))
    return (train + compress) / 3600


def describe(program):
    return " then ".join(words(a) for a in program)


# ---------------------------------------------------------------- predictor

def sample(ckpt, prompts, samples, device, batch=8):
    """Sampled answers per prompt, parsed into {split: value}."""
    from transformers import AutoTokenizer
    from .common import load_model
    tok = AutoTokenizer.from_pretrained(ckpt)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pad = tok.pad_token_id
    model = load_model(ckpt, torch.bfloat16 if device == "cuda" else torch.float32, device=device)
    model.eval()
    stop = stop_ids(tok, ckpt)
    out = []
    for i in range(0, len(prompts), batch):
        chunk = prompts[i:i + batch]
        enc = tok([p + "\n" for p in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, num_return_sequences=samples,
                                 max_new_tokens=64, eos_token_id=stop, pad_token_id=pad)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for k in range(len(chunk)):
            out.append([parse(t.split("\n")[0]) for t in texts[k * samples:(k + 1) * samples]])
        print(f"  {min(i + batch, len(prompts))}/{len(prompts)} programs", file=sys.stderr, flush=True)
    return out


def summarize(preds):
    row = {}
    for short, split in ASKED:
        v = sorted(p[split] for p in preds if split in p)
        row[f"{short}_parsed"] = len(v)
        if v:
            row[short] = statistics.median(v)
            row[f"{short}_lo"] = float(np.quantile(v, 0.1))
            row[f"{short}_hi"] = float(np.quantile(v, 0.9))
    return row


# ---------------------------------------------------------------- report

def report(groups, rows, top):
    """Per target: the recipes ranked by forecast C4 change, then ForkCast's pick against the default recipe."""
    by_target = {}
    for r in rows:
        by_target.setdefault(r["target"], []).append(r)
    summary = []
    print("\nForecast change in held-out C4 loss (nats/token, lower is better; median and 80% range).")
    for target in groups:
        name = target_name(target)
        rs = sorted(by_target.get(name, []), key=lambda r: r.get("c4", float("inf")))
        print(f"\n== {name}: {len(rs)} recipes\n")
        print(f"  {'forecast':>8}  {'80% range':^17}  {'GPU-h':>6}  recipe")
        for r in rs[:top]:
            mark = "   <- default" if r["is_default"] else ""
            if "c4" in r:
                print(f"  {r['c4']:+8.3f}  [{r['c4_lo']:+.3f}, {r['c4_hi']:+.3f}]  {r['gpu_hours']:6.2f}  {r['program']}{mark}")
            else:
                print(f"  {'n/a':>8}  {'':17}  {r['gpu_hours']:6.2f}  {r['program']}{mark}  (no parsable sample)")
        if len(rs) > top:
            print(f"  ... {len(rs) - top} more in the CSV")
        best = next((r for r in rs if "c4" in r), None)
        dflt = next((r for r in rs if r["is_default"]), None)
        if best and best is dflt:
            print(f"\n  ForkCast's pick is the default recipe ({best['c4']:+.3f}): no other recipe is forecast to do better")
        elif best and dflt and "c4" in dflt:
            gain = dflt["c4"] - best["c4"]
            print(f"\n  ForkCast's pick: {best['program']} ({best['c4']:+.3f}, {best['gpu_hours']:.2f} GPU-h)")
            print(f"  Default recipe:  {dflt['program']} ({dflt['c4']:+.3f}, {dflt['gpu_hours']:.2f} GPU-h)"
                  + (f": the pick is forecast {gain:.3f} nats/token better" if gain > 0 else ""))
        summary.append((name, best, dflt))
    if len(summary) > 1:
        print("\n== Summary: the best recipe per target\n")
        for name, best, dflt in summary:
            if best:
                d = f"{dflt['c4']:+.3f}" if dflt and "c4" in dflt else "n/a"
                print(f"  {name:<22} {best['c4']:+.3f} (default {d})  {best['program']}")


# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description="Forecast compression recipes for a checkpoint with ForkCast.",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("model")
    ap.add_argument("--revision")
    ap.add_argument("--predictor")
    ap.add_argument("--target")
    ap.add_argument("--max-actions", type=int)
    ap.add_argument("--programs")
    ap.add_argument("--budget", type=float)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--stage-frac", type=float)
    ap.add_argument("--params", type=float)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--probe-rows", type=int, default=64)
    ap.add_argument("--state")
    ap.add_argument("--state-out")
    ap.add_argument("--out", default="forecast.csv")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if not a.dry_run and not a.predictor:
        ap.error("--predictor is required (or --dry-run to stop after the prompts)")
    if a.programs and a.target:
        ap.error("give --target or --programs, not both")
    if a.max_actions is not None and not 1 <= a.max_actions <= 4:
        ap.error("--max-actions must be 1 to 4")

    # the candidates, grouped by compression target
    groups = {}
    if a.programs:
        for p in candidates(a.programs):
            groups.setdefault(target_of(p), []).append(p)
        groups.pop((None, None), None)  # training only: no compression target
    else:
        max_actions = a.max_actions or (3 if a.target else 2)
        for spec in (a.target or OVERVIEW).split(","):
            t = parse_target(spec)
            groups[t] = recipes(t, max_actions)
        if not a.target:
            print(f"no --target: the best recipe for {OVERVIEW} (up to {max_actions} actions each)", file=sys.stderr)
    if not groups:
        sys.exit("no candidate reaches a compression target")

    if a.state:
        meas = json.load(open(a.state))
    else:
        print(f"measuring the state of {a.model} on {a.device} ({a.probe_rows} probe rows)", file=sys.stderr, flush=True)
        if a.probe_rows != 64:
            print("note: the dataset uses 64 probe rows; other counts shift the probe statistics", file=sys.stderr)
        meas = measure_state(local_dir(a.model, a.revision), a.device, a.probe_rows)
        meas.update(source=a.model, revision=a.revision)
        if a.state_out:
            json.dump(meas, open(a.state_out, "w"), indent=1)

    n_exact = meas["model"]["params"]
    if a.budget is not None:
        groups = {t: [p for p in ps if gpu_hours(p, n_exact) <= a.budget] for t, ps in groups.items()}
    progs = [(t, p) for t, ps in groups.items() for p in ps]
    if not progs:
        sys.exit("no recipe fits the budget")

    # the dataset's registry gives each parent its nominal size (70M, 160M, ...): the count rounded to 2 digits
    params = a.params or float(f"{n_exact:.2g}")
    parent = {"params": params, "stage": a.revision or "final", "stage_frac": a.stage_frac}
    prompts = [prompt({"root_model": meas["model"], "root_state": meas["state"], "program": list(p)}, parent,
                      masked=True, state="full", asked=ASKED) for _, p in progs]
    if a.dry_run:
        for t, ps in groups.items():
            print(f"{target_name(t)}: {len(ps)} recipes, default: {describe(default_recipe(t))}")
        print(f"\n{len(progs)} prompts in all; the first:\n\n{prompts[0]}")
        return 0

    print(f"sampling {a.predictor}: {len(progs)} programs x {a.samples} samples", file=sys.stderr, flush=True)
    preds = sample(a.predictor, prompts, a.samples, a.device)
    rows = []
    for (t, p), q in zip(progs, preds):
        rows.append({"target": target_name(t), "program": describe(p), "actions": len(p),
                     "gpu_hours": round(gpu_hours(p, n_exact), 4),
                     "is_default": tuple(map(key, p)) == tuple(map(key, default_recipe(t))),
                     **summarize(q), "program_json": json.dumps(list(p))})
    rows.sort(key=lambda r: (r["target"], r.get("c4", float("inf"))))
    cols = ["target", "program", "actions", "gpu_hours", "is_default"] + \
        [c for s, _ in ASKED for c in (s, f"{s}_lo", f"{s}_hi", f"{s}_parsed")] + ["program_json"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    report(groups, rows, a.top)
    print(f"\nall recipes and targets: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
