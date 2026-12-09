"""LLM predictor: text-encoded (parent state, program) -> effects, decoded as numbers (OmniPred-style).

  python -m wm.predictor text ROWS.jsonl OUT_DIR [v1]     # CPU: OUT_DIR/<view>/{train,score,calib}.jsonl (val, dev splits)
  torchrun --nproc_per_node N -m wm.predictor train MODEL_DIR OUT_DIR/<view>/train.jsonl CKPT [--epochs 3 --lr 1e-5 --val ...]
  python -m wm.predictor eval CKPT OUT_DIR/<view>/score.jsonl --calib OUT_DIR/<view>/calib.jsonl   # 1 GPU: 32 samples, T = 1

Prompt: model card, the root's probe state (rounded), the program in words. Target: "c4=+0.540 fwe=+0.517 wiki=+0.580".
LLMWM_PROMPT=prompt_masked uses the masked prompt (no family or checkpoint name); the text files hold both.
Loss on target tokens only. Prediction = median of the sampled values; the 10th / 90th percentiles give the 80% interval.
"""
import json
import math
import os
import re
import sys

REPO = "."
TARGETS = (("c4", "heldout_c4"), ("fwe", "heldout_fwe"), ("wiki", "wikitext_val"))  # v1
TARGETS_V2 = TARGETS + (("w26", "heldout_wiki26"), ("accloss", "accloss"))  # accuracy loss from 160M up
CHANCE = {"arc_easy": 0.25, "arc_challenge": 0.25, "piqa": 0.5, "hellaswag": 0.25, "winogrande": 0.5, "lambada_openai": 0.0,
          "sciq": 0.25, "blimp": 0.5}  # sciq, blimp: v3 labels only
STATES = ("none", "probe", "full")  # state ablation: model fields only; + probe quality; + per-block statistics


def accloss(row, parent):
    """minus the mean accuracy change over the tasks where the root is above chance (root accuracy more than
    2 SE above chance), for parents of >= 160M parameters; None otherwise. Lower is better, like an NLL change."""
    ds, rs = row.get("downstream"), row.get("root_downstream")
    if parent["params"] < 1.6e8 or not ds or not rs:
        return None
    acc = lambda t, x: (t.get("acc_norm", t.get("acc")), t.get("acc_norm_stderr", t.get("acc_stderr")) or 0.0)
    ch = []
    for task, c in CHANCE.items():
        if task in rs and task in ds:
            a0, se0 = acc(rs[task], task)
            a1, _ = acc(ds[task], task)
            if a0 is not None and a1 is not None and a0 - c >= 2 * se0:
                ch.append(a1 - a0)
    return -sum(ch) / len(ch) if ch else None
STATE_KEYS = ("probe_nll", "probe_nll_q0.1", "probe_nll_q0.5", "probe_nll_q0.9", "probe_nll_q0.99", "logit_entropy",
              "logit_margin", "attn_entropy")
SLOT_KEYS = ("w_rms", "w_max_over_rms", "w_kurtosis", "w_outlier_frac", "w_top_sv_ratio", "act_rms", "act_outlier_ch_frac", "grad_ratio")


METHOD_TEXT = {  # one sentence per compression method, in every prompt whose program uses it (AWQ is test_F only,
    # magnitude is held out by the `method` dev split, so both must be understandable from text alone)
    "wanda": "Wanda prunes the weights with the smallest product of magnitude and input-activation norm within each output row.",
    "sparsegpt": "SparseGPT prunes by an approximate second-order criterion and updates each row's remaining weights to compensate.",
    "magnitude": "Magnitude pruning removes the weights with the smallest absolute value in each weight matrix.",
    "rtn": "RTN rounds each group of 128 weights to the nearest of 2^bits evenly spaced levels between the group's min and max.",
    "gptq": "GPTQ quantizes the columns one at a time and updates the columns not yet quantized to compensate, using second-order "
            "statistics of the inputs on calibration data.",
    "awq": "AWQ scales each input channel by a power of its mean activation magnitude and clips the weights, both chosen per layer "
           "on calibration data, before round-to-nearest group quantization, so the salient channels lose less precision.",
    # HQQ, NF4 and RIA are test_F only, like AWQ
    "hqq": "HQQ (half-quadratic quantization) rounds each group of 128 weights to 2^bits evenly spaced levels from the group's "
           "min-max range, with the zero point fitted without calibration data by a half-quadratic solver that minimizes an "
           "outlier-robust lp (p < 1) norm of the weight error.",
    "nf4": "NF4 (4-bit NormalFloat, from QLoRA) scales each block of 64 weights by its largest absolute value and rounds each "
           "weight to the nearest of 16 fixed levels placed at quantiles of a standard normal distribution, without calibration data.",
    "ria": "RIA prunes the weights with the lowest relative importance, the weight's magnitude divided by the summed magnitudes of "
           "its input channel plus that divided by the summed magnitudes of its output channel, times the square root of the "
           "input channel's activation norm on calibration data, compared within each weight matrix.",
}


def method_line(program):
    if os.environ.get("LLMWM_METHOD_TEXT", "1") == "0":  # off only for v2 comparisons against prompts made without it
        return None
    seen = [a["method"] for a in program if a["op"] in ("prune", "quant")]
    return "Methods: " + " ".join(METHOD_TEXT[m] for m in dict.fromkeys(seen)) if seen else None


def words(a):
    if a["op"] == "prune":
        s = "2:4 semi-structured" if a["sparsity"] == "2:4" else f"{int(a['sparsity'] * 100)}% unstructured"
        return f"prune with {a['method']} to {s}"
    if a["op"] == "quant":
        unit = "block 64" if a["method"] == "nf4" else "group 128"  # NF4's blocksize (wm.compress._group)
        return f"quantize weights with {a['method']} to {a['bits']}-bit, {unit}" + (", act-order" if a.get("act_order") else "")
    if a["kind"] == "lora":
        return f"recover with LoRA rank {a['rank']} for {a['budget']} B"
    if a["kind"] == "cpt":
        return f"continue pretraining for {a['budget']} B"
    return f"recover with full fine-tuning at r={a['r']} for {a['budget']} B"


def ask(asked):
    """the last prompt line names the row's targets, accloss only where it is measured (known before
    the program runs: parent size, tasks above chance at the root, the downstream run); asked = [(short, split)]."""
    if asked is None:  # v1 / v2 texts as built before 11-25
        return "Predict the change in held-out NLL (nats/token):"
    nll = [s for s, sp in asked if sp != "accloss"]
    return (f"Predict {', '.join(nll)} (change in held-out NLL, nats/token)"
            + (" and accloss (mean accuracy loss)" if any(sp == "accloss" for _, sp in asked) else "") + ":")


def prompt(row, parent, masked=False, state="full", strong=False, asked=None):
    """masked: no family or checkpoint name, only numbers (size, shape, vocab, fraction of the schedule).
    strong: also no vocab and no layer shapes, the size rounded to one significant digit.
    state: "none" = model fields only, "probe" = + the probe quality line, "full" = + per-block statistics."""
    m, st = row.get("root_model") or {}, row.get("root_state") or {}
    who = "a decoder-only transformer" if masked or strong else m.get("family")
    ck = "checkpoint" if masked or strong else f"checkpoint {parent['stage']}"
    frac = f" at {parent['stage_frac']:.3g} of its schedule" if parent.get("stage_frac") else ""
    if strong:
        size = float("%.1g" % (parent["params"] / 1e9))
        model = f"Model: {who} with about {size:g}B parameters; {ck}{frac}."
    else:
        model = (f"Model: {who} with {parent['params'] / 1e9:.3g}B parameters, {m.get('layers')} layers, width {m.get('width')}, "
                 f"{m.get('heads')} heads ({m.get('kv_heads')} KV), vocab {m.get('vocab')}; {ck}{frac}.")
    lines = [model,
             "Probe: " + ", ".join(f"{k}={st[k]:.4g}" for k in STATE_KEYS if isinstance(st.get(k), (int, float)) and not math.isnan(st[k])) + ".",
             "Blocks (mean over blocks): " + ", ".join(
                 f"{slot}.{k}={st[f'{slot}.{k}.mean']:.3g}" for slot in ("attn_in", "attn_out", "mlp_in", "mlp_out") for k in SLOT_KEYS
                 if isinstance(st.get(f"{slot}.{k}.mean"), (int, float))) + ".",
             "Program: " + " then ".join(words(a) for a in row["program"]) + "."] + \
        ([method_line(row["program"])] if method_line(row["program"]) else []) + [ask(asked)]
    if state != "full":
        lines = [l for l in lines if not l.startswith("Blocks")]
    if state == "none":
        lines = [l for l in lines if not l.startswith("Probe")]
    return "\n".join(lines)


def values(row, parent, targets):
    """split -> effect for every target of the row (d vs root; accloss)."""
    return {split: (accloss(row, parent) if split == "accloss" else (row["d_root"].get(split) or {}).get("d")) for _, split in targets}


def target(vals, targets, pp=False):
    """The target text. pp: accloss in percentage points with two decimals (as a fraction it is of order 1e-3 to
    1e-2, so three decimals leave many ties); the NLL targets in nats with three decimals either way."""
    return " ".join(f"{short}={100 * vals[split]:+.2f}" if pp and split == "accloss" else f"{short}={vals[split]:+.3f}"
                    for short, split in targets)


ASK = "\nPredict "  # where the stacking, law and zero-shot lines go: before the last line, whatever it asks
ZS_FORMAT = "Answer in the form " + " ".join(f"{s}=+0.000" for s, _ in TARGETS) + "."  # zero-shot probe


def fields(row, parent, asked=None):
    """Every prompt variant: prompt[_masked][_probe|_none], prompt_strong (strong mask, full state) and
    prompt_masked_zs (the masked prompt with the answer format, for the base model with no fine-tuning)."""
    out = {}
    for masked in (False, True):
        for st in STATES:
            out["prompt" + ("_masked" if masked else "") + ("" if st == "full" else f"_{st}")] = prompt(row, parent, masked, st, asked=asked)
    out["prompt_strong"] = prompt(row, parent, strong=True, asked=asked)
    out["prompt_masked_zs"] = out["prompt_masked"].replace(ASK, f"\n{ZS_FORMAT}{ASK}")
    return out


def parse(text, targets=TARGETS_V2, pp=False):
    out = {}
    for short, split in targets:
        m = re.search(rf"{short}=([+-]?\d+\.\d+)", text)
        if m:
            out[split] = float(m.group(1)) / (100 if pp and split == "accloss" else 1)
    return out


def law_fits(train, reg, splits):
    """residual variant: per NLL target, the law-style fit of wm.laws on a view's training rows (law-clamp, the
    variant selected on the v2 dev mean); accloss has no law and keeps its value."""
    from .laws import fit
    out = {}
    for sp in splits:
        rs = [{**r, "y": r["d_root"][sp]["d"]} for r in train if (r["d_root"].get(sp) or {}).get("d") is not None]
        out[sp] = fit(rs, reg) if rs else None
    return out


def step_rows(rs, part, scored=(), prev=None, rows_in=None):
    """the stepwise arm: every edge whose previous node has a state (prev_state, d_step; a first step's are the
    root's state and d), with that state in place of the root's and the step alone as the program, NLL targets only;
    score and calib rows: the single-action units, where the stepwise and the one-shot predictor read the same input.
    No edge starts from a scored node of the view (review 27 Nov: its state, e.g. the probe loss, is close to its label;
    small-programs, where training programs pass through held-out ones) or from one of its calibration units (
    the calib rows choose the epoch and set the CQR margin, so they are kept out like score rows);
    `scored` holds both. rows_in (review of 28 Nov): the view's training rows; an edge whose previous node is not
    among them (a node reached by a held-out program in small-programs) is dropped too. prev: node -> previous node."""
    out = []
    for r in rs:
        first = r["depth"] == 1
        if (part != "train" and not first) or not (first or (r.get("prev_state") and r.get("d_step"))):
            continue
        if not first and (prev[r["node"]] in scored or (rows_in is not None and part == "train" and prev[r["node"]] not in rows_in)):
            STEP_DROPPED[part] = STEP_DROPPED.get(part, 0) + 1
            continue
        # the root's state and the previous node (its change against the root, measured in training; its
        # sparsity and bit width from the program) for the input variants v57a / v57b
        prev_d = {s: 0.0 if first else (r["d_root"].get(s) or {}).get("d", math.nan) - (r["d_step"].get(s) or {}).get("d", math.nan)
                  for _, s in TARGETS_V2 if s != "accloss"}
        out.append({**r, "root_state": r["root_state"] if first else r["prev_state"], "program": r["program"][-1:],
                    "d_root": r["d_root"] if first else r["d_step"], "downstream": None,  # no downstream: no accloss
                    "root_state0": r["root_state"], "prev_d": prev_d, "prev_program": r["program"][:-1]})
    return out


def v57_lines(r, tg, with_prev=False):
    """(a) the root's probe line and the previous node's NLL change against the root on each asked target;
    (b) with_prev: also the previous node's sparsity and bit width in words (both follow from the program)."""
    st = r.get("root_state0") or {}
    lines = ["Root probe: " + ", ".join(f"{k}={st[k]:.4g}" for k in STATE_KEYS if isinstance(st.get(k), (int, float)) and not math.isnan(st[k])) + ".",
             "Change so far (previous node against the root): " + " ".join(f"{a}={r['prev_d'][b]:+.3f}" for a, b in tg if b in r.get("prev_d", {})) + "."]
    if with_prev:
        pp = r.get("prev_program") or []
        sp = next((a["sparsity"] for a in pp if a["op"] == "prune"), None)
        bits = next((a["bits"] for a in pp if a["op"] == "quant"), None)
        lines.append("Previous node: " + ("no weights pruned" if sp is None else "2:4 semi-structured sparsity" if sp == "2:4" else f"{round(sp * 100)}% of the weights pruned")
                     + ", " + ("weights not quantized" if bits is None else f"weights quantized to {bits} bits") + ".")
    return "\n".join(lines)


STEP_DROPPED = {}  # part -> edges dropped by step_rows because they start from a scored node


def nearest_rows(train, score, reg, k=32):
    """Per score row (node) the indices of its k nearest training rows in tiers (same family and program, same family
    and step kinds, same family and last step, then the same three across families, then any), within a tier the
    nearest in log size and schedule fraction: the retrieval of the in-context baseline and of the nearest lookup
    and its median."""
    import collections
    import math
    kinds = lambda r: tuple((a["op"], a.get("method") or a.get("kind")) for a in r["program"])
    keys = (lambda r: (reg[r["parent"]]["family"], json.dumps(r["program"], sort_keys=True)), lambda r: (reg[r["parent"]]["family"], kinds(r)),
            lambda r: (reg[r["parent"]]["family"], kinds(r)[-1]), lambda r: json.dumps(r["program"], sort_keys=True), kinds,
            lambda r: kinds(r)[-1], lambda r: 0)
    idx = [collections.defaultdict(list) for _ in keys]
    for i, r in enumerate(train):
        for d, f in zip(idx, keys):
            d[f(r)].append(i)
    where = lambda r: (math.log10(reg[r["parent"]]["params"]), reg[r["parent"]].get("stage_frac") or 1.0)
    pos = [where(r) for r in train]
    out = {}
    for r in score:
        x, got = where(r), []
        for d, f in zip(idx, keys):
            seen = set(got)
            new = [i for i in d.get(f(r), []) if i not in seen]
            new.sort(key=lambda i: (abs(pos[i][0] - x[0]), abs(pos[i][1] - x[1]), train[i]["node"]))  # node id breaks ties
            got += new[:k - len(got)]
            if len(got) >= k:
                break
        out[r["node"]] = got
    return out


def nearest_effect(train, rs, reg):
    """per row (node) the training rows its nearest-lookup effect averages, and their distance:
    every training row of the same program at the smallest (|log10 size difference|, |schedule-fraction difference|);
    for a program with no training row, the same in the first tier of nearest_rows that has one. Ties are all taken
    (no file order), so with an exact match this is the plain lookup. A training row is never its own neighbour."""
    import collections
    import math
    kinds = lambda r: tuple((a["op"], a.get("method") or a.get("kind")) for a in r["program"])
    fam = lambda r: reg[r["parent"]]["family"]
    prog = lambda r: json.dumps(r["program"], sort_keys=True)
    keys = (prog, lambda r: (fam(r), kinds(r)), lambda r: (fam(r), kinds(r)[-1]), kinds, lambda r: kinds(r)[-1], lambda r: 0)
    idx = [collections.defaultdict(list) for _ in keys]
    for i, r in enumerate(train):
        for d, f in zip(idx, keys):
            d[f(r)].append(i)
    where = lambda r: (math.log10(reg[r["parent"]]["params"]), reg[r["parent"]].get("stage_frac") or 1.0)
    pos = [where(r) for r in train]
    out = {}
    for r in rs:
        x = where(r)
        for d, f in zip(idx, keys):
            cand = [i for i in d.get(f(r), []) if train[i]["node"] != r["node"]]
            if cand:
                dist = {i: (round(abs(pos[i][0] - x[0]), 12), round(abs(pos[i][1] - x[1]), 12)) for i in cand}
                m = min(dist.values())
                out[r["node"]] = ([i for i in cand if dist[i] == m], m)
                break
    return out


def near_lines(parts, reg, tg):
    """per (part, node) the line with its nearest-lookup effect (nearest_effect: the mean over the training
    rows of the same program at the smallest distance) and that distance in log10 size and schedule fraction."""
    import math
    train, out = parts[0], {}
    for part, rs in zip(("train", "score", "calib"), parts):
        near = nearest_effect(train, rs, reg)
        for r in rs:
            ids, (ds, df) = near[r["node"]]
            mean = lambda b: sum((train[i]["d_root"].get(b) or {}).get("d", math.nan) for i in ids) / len(ids)
            vals = " ".join(f"{a}={mean(b):+.3f}" for a, b in tg)
            out[(part, r["node"])] = (f"Nearest training rows ({len(ids)}; {' then '.join(words(a) for a in train[ids[0]]['program'])}): "
                                      f"{vals}; distance in log10 size {ds:.3f}, in schedule fraction {df:.2f}.")
    return out


def icl_prompts(train, score, reg, k=32):
    """the base LLM in context. Per score row its k nearest training rows (nearest_rows); their masked
    prompts with targets, then its own."""
    return {n: "\n\n".join(train[i]["_text"] for i in reversed(got)) + "\n\n"  # the farthest first, the nearest last
            for n, got in nearest_rows(train, score, reg, k).items()}


def make_text(rows_path, out_dir, version="v1", resid=False, gbdt=None, stepwise=False, icl=0):
    """OUT_DIR/<view>/{train,score,calib}.jsonl for val and every dev split (wm.dataset.views: no val endpoints or
    calib units in training, v1 without cpt programs). Sealed nodes never reach these files.
    resid: each row also carries `law` (the law-style fit of the view's training rows), `target_resid` (the
    residual over it; LLMWM_TARGET=target_resid trains on it and wm.predictor.evaluate adds the law back) and
    `prompt_masked_law` (the masked prompt with the law's values, raw target); `d` stays the measured effect."""
    from .dataset import usable, views
    from .laws import program_effect
    reg = {p["id"]: p for p in json.load(open(os.path.join(REPO, "plan", "parents.json")))}
    tg_all = TARGETS if version == "v1" else TARGETS_V2
    prior = {}  # gbdt ( stacking arm): wm.baselines --oof; each row gets prompt_masked_gbdt (raw target)
    import glob
    for x in (json.loads(l) for g in ([gbdt] + sorted(x for x in glob.glob(glob.escape(gbdt) + ".shard*") if not x.endswith(".done"))
                                      if gbdt else []) if os.path.exists(g) for l in open(g)):  # + LLMWM_SHARD outputs; a repeated block: the last line wins
        prior[(x["view"], x["node"], x["target"])] = x["gbdt"]
    rows = [json.loads(l) for l in open(rows_path)]
    rows = [r for r in rows if usable(r) and all(r["d_root"].get(s) is not None for _, s in TARGETS)]
    n = {}
    prev = {n: u["path"][i - 1] for f in ("units.jsonl", "units_new_programs.jsonl") if os.path.exists(os.path.join(REPO, "splits", f))
            for u in map(json.loads, open(os.path.join(REPO, "splits", f))) for i, n in enumerate(u["path"]) if i} if stepwise else None  # test_G too
    for name, parts in views(rows, version).items():
        if stepwise:
            STEP_DROPPED.clear()
            scored, calib = {r["node"] for r in parts[1]}, {r["node"] for r in parts[2]}
            n[f"{name}/train_edges_from_calib_units"] = sum(r["depth"] > 1 and prev.get(r["node"]) in calib for r in parts[0])
            # an edge also needs its previous node among the view's training rows: a node reached by
            # a held-out program (small-programs) leaves every training row, internal nodes included (eval_plan section 2)
            rows_in = {r["node"] for r in parts[0]}
            n[f"{name}/train_edges_from_nodes_out_of_training"] = sum(r["depth"] > 1 and prev.get(r["node"]) not in rows_in
                                                                      and prev.get(r["node"]) not in scored | calib for r in parts[0])
            parts = tuple(step_rows(rs, part, scored | calib, prev, rows_in) for rs, part in zip(parts, ("train", "score", "calib")))
            n[f"{name}/dropped_edges"] = dict(STEP_DROPPED)
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)
        if icl:  # the score rows only, each with its k nearest training rows as examples (prompt_icl)
            for r in parts[0]:
                tg0 = [t for t in tg_all if values(r, reg[r['parent']], tg_all)[t[1]] is not None]
                r['_text'] = fields(r, reg[r['parent']], asked=tg0)['prompt_masked'] + '\n' + target(values(r, reg[r['parent']], tg_all), tg0)
            pre = icl_prompts(parts[0], parts[1], reg, icl)
        laws = law_fits(parts[0], reg, [s for _, s in tg_all if s != "accloss"]) if resid else {}
        near = near_lines(parts, reg, [t for t in tg_all if t[1] != "accloss"]) if version != "v1" else None
        if icl:  # the training means a unit without a parsed sample falls back to (evaluate), from
            # values as the text rows take their d (the built rows carry d_root, not d); written whole, then renamed
            vs, mean = [values(r, reg[r["parent"]], tg_all) for r in parts[0]], {}
            for _, sp in tg_all:
                xs = [x[sp] for x in vs if x[sp] is not None]
                if xs:
                    mean[sp] = sum(xs) / len(xs)
            tmp = os.path.join(out_dir, name, ".train_mean.json.tmp")
            with open(tmp, "w") as f:
                json.dump(mean, f, indent=1)
            os.replace(tmp, os.path.join(out_dir, name, "train_mean.json"))
        for part, rs in zip(("train", "score", "calib"), parts):
            if icl and part != "score":
                continue
            with open(os.path.join(out_dir, name, f"{part}.jsonl"), "w") as f:
                for r in rs:
                    p = reg[r["parent"]]
                    vals = values(r, p, tg_all)
                    tg = [t for t in tg_all if vals[t[1]] is not None]  # accloss only where defined
                    law = {s: program_effect(laws[s], r, reg, clamp=True)[0] for _, s in tg if laws.get(s)}
                    res = {s: vals[s] - law.get(s, 0.0) for _, s in tg}
                    fl = fields(r, p, asked=None if version == "v1" else tg)  # the asked targets
                    if stepwise:  # the two input variants of the tuning
                        for k, wp in (("prompt_masked_v57a", False), ("prompt_masked_v57b", True)):
                            fl[k] = fl["prompt_masked"].replace(ASK, "\n" + v57_lines(r, [t for t in tg if t[1] != "accloss"], wp) + ASK)
                    if near is not None:  # the nearest training row's effect and its distance, one line
                        fl["prompt_masked_near"] = fl["prompt_masked"].replace(ASK, "\n" + near[(part, r["node"])] + ASK)
                    if icl:
                        fl["prompt_icl"] = pre[r["node"]] + fl["prompt_masked"]
                    if gbdt:  # the row's asked NLL targets (MiniCPM5 has heldout_wiki26 masked), not tg_all
                        nll = [t for t in tg if t[1] != "accloss"]
                        est = [(a, prior.get((name, r["node"], b))) for a, b in nll]
                        assert all(v is not None for _, v in est), (name, r["node"])
                        line = " ".join(f"{a}={v[1]:+.3f} [{v[0]:+.3f}, {v[2]:+.3f}]" for a, v in est)  # median [10%, 90%]
                        fl["prompt_masked_gbdt"] = fl["prompt_masked"].replace(
                            ASK, "\nTabular model estimate, median [10%, 90%]: " + line + "." + ASK)
                        # resid-tab: the residual over the tabular median (accloss has no estimate and keeps its value)
                        tab = {b: v[1] for (_, b), (_, v) in zip(nll, est)}
                        fl["tab"] = tab
                        fl["target_resid_tab"] = target({b: vals[b] - tab.get(b, 0.0) for _, b in tg}, tg)
                    extra = {"law": law, "target_resid": target(res, tg), "prompt_masked_law": fl["prompt_masked"].replace(
                        ASK, "\nLaw-style fit: " + " ".join(f"{a}={law[b]:+.3f}" for a, b in tg if b in law) + "." + ASK)} if resid else {}
                    f.write(json.dumps({"node": r["node"], "parent": r["parent"], "program": r["program"],
                                        "stratum": r.get("stratum"), **fl, "targets": tg, "target": target(vals, tg),
                                        "target_pp": target(vals, tg, pp=True),
                                        "d": {s: vals[s] for _, s in tg}, **extra}) + "\n")
            n[f"{name}/{part}"] = len(rs)
    print(json.dumps(n))


FIELD = os.environ.get("LLMWM_PROMPT", "prompt")  # prompt[_masked][_probe|_none]
EVAL_SEED = 54  # the registered evaluation seed
START = os.environ.get("LLMWM_ANSWER_START", "")  # the base model's answer started with "c4"


def prefill_shared(model, ids, samples):
    """the cache of ids[: :-1] from one prefill, repeated for `samples` sequences by hand: the KV of the
    attention layers and the linear-attention states of Qwen3.5 (no batch_repeat_interleave there)."""
    cache = model(input_ids=ids[:, :-1], use_cache=True).past_key_values
    for layer in cache.layers:
        for d in (getattr(layer, "conv_states", None), getattr(layer, "recurrent_states", None)):
            for i, v in (d or {}).items():
                if v is not None:
                    d[i] = v.repeat_interleave(samples, dim=0)
        if torch_is_tensor(getattr(layer, "keys", None)) and layer.keys.numel():
            layer.keys, layer.values = layer.keys.repeat_interleave(samples, dim=0), layer.values.repeat_interleave(samples, dim=0)
    return cache


def torch_is_tensor(x):
    import torch
    return torch.is_tensor(x)


def icl_check(ckpt, text_dir, n=20, samples=32):
    """on n prompts per view, the true first four answer tokens fed in; at each of the
    four positions the logits of three paths, a plain forward over prompt + answer, the shared prefill repeated for
    `samples` sequences (its first and last copy) and the same prefill not repeated, compared as the largest absolute
    logit difference against the plain forward; and the smallest probability of the true token. Written to
    results/icl_cache_check.json."""
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from .common import load_model
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = load_model(ckpt, torch.bfloat16)
    model.eval()
    out = {"ckpt": ckpt, "prompt": FIELD, "answer_start": START, "n": n, "samples": samples, "views": {}}
    for v in sorted(os.listdir(text_dir)):
        f = os.path.join(text_dir, v, "score.jsonl")
        if not os.path.exists(f):
            continue
        rows = [json.loads(l) for _, l in zip(range(n), open(f))]
        worst = {"max_abs_logit_diff_repeat_first": [0.0] * 4, "max_abs_logit_diff_repeat_last": [0.0] * 4,
                 "max_abs_logit_diff_single": [0.0] * 4, "min_p_true_plain": [1.0] * 4, "min_p_true_repeat": [1.0] * 4}
        for r in rows:
            ids = tok(r[FIELD] + "\n" + START, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            ans = tok(r[TARGET_FIELD][len(START):], add_special_tokens=False).input_ids[:4]
            a = torch.tensor([ans], device="cuda")
            with torch.no_grad():
                plain = model(input_ids=torch.cat([ids, a[:, :-1]], 1)).logits[0, -4:].float()
                for rep, key in ((samples, "repeat"), (1, "single")):
                    cache = prefill_shared(model, ids, rep)
                    cur, steps = ids[:, -1:].repeat(rep, 1), []
                    for k in range(4):
                        lg = model(input_ids=cur, past_key_values=cache, use_cache=True).logits[:, -1].float()
                        steps.append(lg)
                        cur = a[:, k:k + 1].repeat(rep, 1)
                    L = torch.stack(steps, 1)  # (rep, 4, vocab)
                    for k in range(4):
                        if key == "repeat":
                            worst["max_abs_logit_diff_repeat_first"][k] = max(worst["max_abs_logit_diff_repeat_first"][k], (L[0, k] - plain[k]).abs().max().item())
                            worst["max_abs_logit_diff_repeat_last"][k] = max(worst["max_abs_logit_diff_repeat_last"][k], (L[-1, k] - plain[k]).abs().max().item())
                            worst["min_p_true_repeat"][k] = min(worst["min_p_true_repeat"][k], torch.softmax(L[0, k], -1)[ans[k]].item())
                        else:
                            worst["max_abs_logit_diff_single"][k] = max(worst["max_abs_logit_diff_single"][k], (L[0, k] - plain[k]).abs().max().item())
                for k in range(4):
                    worst["min_p_true_plain"][k] = min(worst["min_p_true_plain"][k], torch.softmax(plain[k], -1)[ans[k]].item())
        out["views"][v] = {k: [round(x, 6) for x in xs] for k, xs in worst.items()}
        print(json.dumps({v: out["views"][v]}), flush=True)
    json.dump(out, open(os.path.join(REPO, "results", "icl_cache_check.json"), "w"), indent=1)


def unit_seed(node, k):
    """The sampling stream of sample k of a unit: fixed by (EVAL_SEED, node, k), so batch size, row order and the other
    units of a batch do not change it."""
    import hashlib
    return int(hashlib.sha256(f"{EVAL_SEED}|{node}|{k}".encode()).hexdigest()[:15], 16)


def gumbel_next(logits, gens, temperature):
    """One sampling step at temperature T for rows with their own generators: argmax(logits / T + Gumbel noise) is a
    draw from softmax(logits / T) (the Gumbel-max trick), each row's noise from its own stream."""
    import torch
    u = torch.stack([torch.rand(logits.shape[-1], generator=g, device=logits.device) for g in gens])
    return (logits.float() / temperature - torch.log(-torch.log(u))).argmax(-1, keepdim=True)
TARGET_FIELD = os.environ.get("LLMWM_TARGET", "target")  # target_resid: over the law; target_pp: accloss in pp


def _encode(tok, ex, max_len):
    p = tok(ex[FIELD] + "\n", add_special_tokens=False)["input_ids"]
    t = tok(ex[TARGET_FIELD], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    assert len(p) + len(t) <= max_len, f"row {ex.get('node')} is {len(p) + len(t)} tokens > max_len {max_len} (#38: never cut)"
    return p + t, [-100] * len(p) + t


def stop_ids(tok, ckpt):
    """training ends every target with tok.eos_token_id (Qwen3.5: <|im_end|>), but the checkpoint's
    generation_config stops only at <|endoftext|>, so generation went on past the answer (into a second answer line
    or a chat turn) until the cap; stop at both."""
    from transformers import GenerationConfig
    try:
        g = GenerationConfig.from_pretrained(ckpt).eos_token_id
    except OSError:
        g = None
    g = [] if g is None else [g] if isinstance(g, int) else list(g)
    return sorted({tok.eos_token_id, *g})


def until_stop(ids, stop):
    """The generated ids up to the first stop id: only the answer is parsed, never what follows it."""
    k = next((i for i, t in enumerate(ids) if t in stop), len(ids))
    return ids[:k]


def gen_cap(tok, paths):
    """max_new_tokens = the longest tokenized target (+ EOS) of these files + 8, never a constant (40 cut accloss
    off on v2: the five targets take 45 tokens)."""
    return 8 + max(len(tok(json.loads(l)[TARGET_FIELD], add_special_tokens=False)["input_ids"]) + 1
                   for f in paths if f and os.path.exists(f) for l in open(f))


def train(model_dir, train_path, ckpt, epochs=3, lr=1e-5, global_batch=64, micro=8, max_len=1024, val_path=None, seed=0,
          save_epochs=(), lora=0):
    """Full fine-tune with FSDP2 (bf16 compute, fp32 master); loss on target tokens only. With val_path, the
    teacher-forced target loss on val is logged after every epoch, to see whether training has converged.
    save_epochs: save CKPT/ep<k> after those epochs (the LR is constant after warm-up, so one long run gives the
    shorter runs' checkpoints too); otherwise the final model is saved to CKPT.
    lora (the stepwise arm): LoRA of this rank, alpha 2 x rank, no dropout, every linear layer of the language
    model; saved merged into the base weights, so wm.predictor.evaluate reads it like any checkpoint."""
    import random
    import torch
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from transformers import AutoTokenizer
    from .common import decoder_layers, load_model
    dist.init_process_group("nccl")
    rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    tok = AutoTokenizer.from_pretrained(model_dir)
    data = [_encode(tok, json.loads(l), max_len) for l in open(train_path)]
    data_val = [_encode(tok, json.loads(l), max_len) for l in open(val_path)] if val_path else []
    model = hf = load_model(model_dir, torch.float32, device=f"cuda:{local}")
    if hasattr(model.model, "visual"):
        model.model.visual.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if lora:
        from peft import LoraConfig, get_peft_model
        torch.manual_seed(seed)  # the same LoRA init on every rank
        hf.enable_input_require_grads()
        model = get_peft_model(hf, LoraConfig(r=lora, lora_alpha=2 * lora, lora_dropout=0.0, target_modules="all-linear",
                                              exclude_modules=r".*visual.*"))
    model.train()
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for layer in decoder_layers(hf):
        fully_shard(layer, mp_policy=mp)
    fully_shard(model, mp_policy=mp)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    accum = max(1, global_batch // (world * micro))
    steps = epochs * len(data) // global_batch
    warm = max(1, steps // 30)
    rng = random.Random(seed)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def batch(mb):
        L = max(len(x) for x, _ in mb)
        ids = torch.tensor([x + [pad] * (L - len(x)) for x, _ in mb]).cuda()
        lab = torch.tensor([y + [-100] * (L - len(y)) for _, y in mb]).cuda()
        att = (torch.arange(L)[None, :] < torch.tensor([len(x) for x, _ in mb])[:, None]).long().cuda()
        return ids, att, lab

    def val_loss():
        """Mean target-token loss on val. Every rank runs the same number of forwards (FSDP collectives), so the
        list is padded with copies whose labels are all masked."""
        per = math.ceil(len(data_val) / (world * micro)) * micro
        mine = [data_val[i] if i < len(data_val) else (data_val[0][0], [-100] * len(data_val[0][1]))
                for i in range(rank, per * world, world)]
        s = torch.zeros(2, device="cuda")
        model.eval()
        with torch.no_grad():
            for j in range(0, per, micro):
                ids, att, lab = batch(mine[j:j + micro])
                n = (lab[:, 1:] != -100).sum()
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
                if n > 0:
                    s += torch.stack([loss * n, n.float()])
        model.train()
        dist.all_reduce(s)
        return (s[0] / s[1]).item()

    skel = load_model(model_dir, torch.bfloat16, device="cpu") if rank == 0 else None

    def save(path):
        full = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))  # all ranks
        if rank == 0:
            if lora:
                from .train import merge_lora
                full = merge_lora(full, 2.0)  # alpha / r
            res = skel.load_state_dict({k: v.to(torch.bfloat16) for k, v in full.items()}, strict=False)
            assert not res.missing_keys and not res.unexpected_keys, res  # a silent mismatch would save the base model
            skel.save_pretrained(path, safe_serialization=True)
            tok.save_pretrained(path)
            print(json.dumps({"saved": path, "steps": step}), flush=True)
        dist.barrier()

    step = 0
    for ep in range(epochs):
        order = list(range(len(data)))
        rng.shuffle(order)
        for b0 in range(0, len(order) - global_batch + 1, global_batch):
            mine = order[b0:b0 + global_batch][rank::world]
            for g in opt.param_groups:
                g["lr"] = lr * min(1.0, (step + 1) / warm)
            tot = 0.0
            for j in range(accum):
                ids, att, lab = batch([data[i] for i in mine[j * micro:(j + 1) * micro]])
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / accum
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if rank == 0 and step % 10 == 0:
                print(json.dumps({"epoch": ep, "step": step, "of": steps, "loss": round(tot, 5)}), flush=True)
            step += 1
        if data_val:
            v = val_loss()
            if rank == 0:
                print(json.dumps({"epoch": ep, "step": step, "val_loss": round(v, 5)}), flush=True)
        if ep + 1 in save_epochs:
            save(os.path.join(ckpt, f"ep{ep + 1}"))
    if not save_epochs:
        save(ckpt)
    dist.destroy_process_group()


def evaluate(ckpt, score_path, calib_path=None, samples=32, temperature=1.0, bs=None, kernels=False, boot=1000, name=None,
             out_dir=None, min_rate=0.99, shared=False):
    """Sampled predictions -> median (mu) and 10th / 90th percentiles (raw 80% interval) per target split, scored
    with wm.metrics (compression-target groups, bootstrap CIs). With calib_path: split-conformal widening of
    the intervals on the calibration rows, reported next to the raw coverage. Written to
    OUT_DIR (default CKPT)/eval_<name>_T<temperature>_n<samples>.json; OUT_DIR for a checkpoint that must stay
    untouched, e.g. the base model of the zero-shot probe. Prompts per batch: bs = 128 // samples, so every generate call
    holds 128 sequences. Left padding matches one unpadded prompt at a time
    within bf16 noise.
    max_new_tokens from the view's train, score and calib targets (gen_cap); per target the share of units with a
    parsed sample, of samples that parse and of samples that end with EOS; below min_rate (0.99 for a fine-tuned
    predictor, 0 for the zero-shot probe) the run fails before writing any file."""
    bs = bs or max(1, 128 // samples)
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from .common import load_model
    from .metrics import comp_target, conformal, cov_width, summary, widen
    tok = AutoTokenizer.from_pretrained(ckpt)
    tok.padding_side = "left"
    model = load_model(ckpt, torch.bfloat16, kernels=kernels)
    model.eval()
    cap = gen_cap(tok, [os.path.join(os.path.dirname(score_path), "train.jsonl"), score_path, calib_path])
    stop = stop_ids(tok, ckpt)

    from transformers import LogitsProcessor, LogitsProcessorList

    class Gumbel(LogitsProcessor):  # with greedy decoding, the T-sampling of gumbel_next per row
        def __init__(self, gens):
            self.gens = gens

        def __call__(self, input_ids, scores):
            out = torch.full_like(scores, -math.inf)
            return out.scatter_(1, gumbel_next(scores, self.gens, temperature), 0.0)

    gens = lambda chunk: [torch.Generator(device="cuda").manual_seed(unit_seed(r["node"], k)) for r in chunk for k in range(samples)]

    def sample(rows):
        preds = []
        for i in range(0, len(rows), bs):
            chunk = rows[i:i + bs]
            enc = tok([r[FIELD] + "\n" + START for r in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            enc = {k: v.repeat_interleave(samples, 0) for k, v in enc.items()}  # unit-major, as num_return_sequences
            with torch.no_grad():
                out = model.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None,
                                     logits_processor=LogitsProcessorList([Gumbel(gens(chunk))]), max_new_tokens=cap,
                                     eos_token_id=stop, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            gen = out[:, enc["input_ids"].shape[1]:]
            eos = (gen == tok.eos_token_id).any(1).tolist()  # a sample without the training EOS ran into the cap
            texts = [START + t for t in tok.batch_decode([until_stop(g, stop) for g in gen.tolist()], skip_special_tokens=True)]
            preds += [[dict(parse(t, pp=TARGET_FIELD == "target_pp"), _eos=e, _text=t) for t, e in
                       zip(texts[k * samples:(k + 1) * samples], eos[k * samples:(k + 1) * samples])] for k in range(len(chunk))]
        return preds

    def sample_shared(rows):
        """long in-context prompts, one prefill per prompt and its cache repeated for the samples (generate
        would prefill every copy), then the same sampling: T, no top-k / top-p, the cap and stop ids above."""
        preds, stop_t, pad = [], torch.tensor(stop, device="cuda"), tok.pad_token_id or tok.eos_token_id
        for r in rows:
            g_ = gens([r])
            ids = tok(r[FIELD] + "\n" + START, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            plen.append(ids.shape[1])  # prompt lengths against the model's limit
            with torch.no_grad():
                cache = prefill_shared(model, ids, samples)
                cur, gen, done = ids[:, -1:].repeat(samples, 1), [], torch.zeros(samples, dtype=torch.bool, device="cuda")
                for _ in range(cap):
                    logits = model(input_ids=cur, past_key_values=cache, use_cache=True).logits[:, -1].float()
                    nxt = gumbel_next(logits, g_, temperature)  # each sample its own stream
                    nxt[done] = pad
                    gen.append(nxt)
                    done |= torch.isin(nxt[:, 0], stop_t)
                    if done.all():
                        break
                    cur = nxt
            g = torch.cat(gen, 1)
            eos = (g == tok.eos_token_id).any(1).tolist()
            texts = [START + t for t in tok.batch_decode([until_stop(x, stop) for x in g.tolist()], skip_special_tokens=True)]
            preds.append([dict(parse(t, pp=TARGET_FIELD == "target_pp"), _eos=e, _text=t) for t, e in zip(texts, eos)])
        return preds

    def rates(rows, preds, split):
        ps = [p for r, q in zip(rows, preds) if split in r["d"] for p in q]
        n = sum(split in r["d"] for r in rows)
        return {"units": n, "fallback_units": sum(not any(split in p for p in q) for r, q in zip(rows, preds) if split in r["d"]),
                "parse_units": sum(any(split in p for p in q) for r, q in zip(rows, preds) if split in r["d"]) / n,
                "parse_samples": sum(split in p for p in ps) / len(ps), "eos_samples": sum(p["_eos"] for p in ps) / len(ps),
                "unparsed_examples": [p["_text"][:200] for p in ps if split not in p][:5],
                "na_samples": sum(f"{dict((b, a) for a, b in TARGETS_V2)[split]}=na" in p["_text"] for p in ps) / len(ps)}  # marker of the fixed generation (wm.accloss_check)

    def recs(rows, preds, split):
        out = []
        for r, ps in zip(rows, preds):
            add = (r["law"].get(split, 0.0) if TARGET_FIELD == "target_resid" else  # + the law for the residual
                   r["tab"].get(split, 0.0) if TARGET_FIELD == "target_resid_tab" else 0.0)  # + the tabular median
            v = [p[split] + add for p in ps if split in p]
            if split in r["d"] and not v and split not in train_mean:  # never dropped in silence
                raise SystemExit(f"{r['node']}: no parsed sample for {split} and no training mean to fall back on")
            if split in r["d"]:  # no parsed sample -> the view's training mean, counted
                fb = not v
                v = v or [train_mean[split]]
                out.append({"node": r["node"], "parent": r["parent"], "d": r["d"][split], "target": comp_target(r["program"]),
                            "stratum": r.get("stratum"), "mu": float(np.median(v)), "lo": float(np.quantile(v, 0.1)),
                            "hi": float(np.quantile(v, 0.9)), "samples": [round(float(x), 5) for x in v], **({"fallback": True} if fb else {})})  # CRPS
        return out

    rows = [json.loads(l) for l in open(score_path)]
    cal = [json.loads(l) for l in open(calib_path)] if calib_path else []
    tf = os.path.join(os.path.dirname(score_path), "train.jsonl")
    tr = [json.loads(l)["d"] for l in open(tf)] if os.path.exists(tf) else []
    train_mean = {sp: float(np.mean([d[sp] for d in tr if sp in d])) for _, sp in TARGETS_V2 if any(sp in d for d in tr)}
    mf = os.path.join(os.path.dirname(score_path), "train_mean.json")  # an in-context text directory has no train.jsonl
    if not tr and os.path.exists(mf):
        train_mean = json.load(open(mf))
    run = sample_shared if shared else sample
    part_dir = out_dir or ckpt
    os.makedirs(part_dir, exist_ok=True)

    def resumable(rs, tag):
        """The samples of every unit, appended to a partial file as each batch ends; a restarted job (gpu-low preempts)
        samples only the rest. With the per-unit streams of EVAL_SEED the result is the same either way."""
        f = os.path.join(part_dir, f"partial_{name or 'score'}_{tag}_T{temperature}_n{samples}.jsonl")
        done = read_partial(f)
        todo = [r for r in rs if r["node"] not in done]
        with open(f, "a") as fh:
            step = 1 if shared else bs
            for i in range(0, len(todo), step):
                for r, q in zip(todo[i:i + step], run(todo[i:i + step])):
                    done[r["node"]] = q
                    fh.write(json.dumps({"node": r["node"], "preds": q}) + "\n")
                fh.flush()
        return [done[r["node"]] for r in rs], f

    plen = []
    (ps, f1), (pc, f2) = resumable(rows, "score"), resumable(cal, "calib") if cal else ([], None)
    res = {"score_rows": len(rows), "calib_rows": len(cal), "samples": samples, "temperature": temperature,
           "max_new_tokens": cap, "min_rate": min_rate, "answer_start": START,
           "prompt_tokens": {"median": float(np.median(plen)), "max": max(plen), "limit": getattr(model.config.get_text_config(), "max_position_embeddings", None)} if plen else None}
    splits = [sp for _, sp in TARGETS_V2 if any(sp in r["d"] for r in rows)]
    res["rates"] = {sp: rates(rows, ps, sp) for sp in splits}
    low = {sp: v for sp, v in res["rates"].items() if min(v["parse_units"], v["parse_samples"], v["eos_samples"]) < min_rate}
    failed = bool(low)  # the run fails, but its files are kept under a _FAILED name for the diagnosis
    if failed:
        print(json.dumps(res, indent=1))
        name = (name or os.path.basename(os.path.dirname(score_path)) or "score") + "_FAILED"
    for split in splits:
        rs = recs(rows, ps, split)
        if not rs:  # e.g. the zero-shot probe is asked for c4 / fwe / wiki only: nothing to score on this target
            res[split] = {"parsed": 0}
            continue
        r = {"parsed": len(rs), "raw": summary(rs, boot=boot)}
        if cal and recs(cal, pc, split):
            q = conformal(recs(cal, pc, split))
            w = widen(rs, q)
            r["conformal_margin"] = q
            r["coverage80_conformal"] = cov_width(w)[0]  # per parent, then over parents
            for st in ("seen", "new"):
                sub = [x for x in w if x["stratum"] == st]
                if sub:
                    r[f"@{st}"] = summary(sub, boot=boot)
        res[split] = r
    print(json.dumps(res, indent=1))
    name = name or os.path.basename(os.path.dirname(score_path)) or "score"
    out_dir = out_dir or ckpt
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"eval_{name}_T{temperature}_n{samples}.json"), "w") as f:
        json.dump({"kernels": kernels, "prompt": FIELD, "target_field": TARGET_FIELD, **res}, f, indent=1)
    with open(os.path.join(out_dir, f"preds_{name}_T{temperature}_n{samples}.jsonl"), "w") as f:  # per unit, for wm.compare
        for split in splits:
            if not res[split].get("parsed"):
                continue
            q = res[split].get("conformal_margin", 0.0)
            for x in recs(rows, ps, split):
                f.write(json.dumps({**x, "split": split, "lo_conformal": x["lo"] - q, "hi_conformal": x["hi"] + q}) + "\n")
    for f in (f1, f2):  # the final files are written: the partial ones go
        if f and os.path.exists(f):
            os.remove(f)
    if cal:  # the calib rows' predictions too, so that seeds are merged before the interval is calibrated
        with open(os.path.join(out_dir, f"preds_{name}_calib_T{temperature}_n{samples}.jsonl"), "w") as f:
            for split in splits:
                f.writelines(json.dumps({**x, "split": split}) + "\n" for x in recs(cal, pc, split))
    if failed:
        sys.exit(f"#38: parse or EOS rate below {min_rate}: { {k: {a: b for a, b in v.items() if a != 'unparsed_examples'} for k, v in low.items()} }")


def lencheck(text_dir, tok_dir, pairs, max_len=1024):
    """before a training is submitted, the longest prompt + target (+ EOS) per view, file and (field, target)
    pair, and the rows over max_len (training would refuse them) and the generation cap of each view."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_dir)
    for v in sorted(os.listdir(text_dir)):
        for f in ("train", "score", "calib"):
            path = os.path.join(text_dir, v, f + ".jsonl")
            if not os.path.exists(path):
                continue
            rows = [json.loads(l) for l in open(path)]
            for field, target in pairs:
                if not rows or field not in rows[0] or target not in rows[0]:
                    continue
                n = [len(tok(r[field] + "\n", add_special_tokens=False)["input_ids"]) +
                     len(tok(r[target], add_special_tokens=False)["input_ids"]) + 1 for r in rows]
                print(json.dumps({"view": v, "file": f, "field": field, "target": target, "rows": len(n), "max": max(n),
                                  "over": sum(x > max_len for x in n)}), flush=True)


def check_kernels(ckpt, val_path, n=32):
    """Hub kernels vs the reference path on the forward pass: target-token log-probs of n val examples
    (no padding) and seconds per sampled prediction."""
    import time
    import torch
    from transformers import AutoTokenizer
    from .common import load_model
    tok = AutoTokenizer.from_pretrained(ckpt)
    exs = [_encode(tok, json.loads(l), 1024) for l, _ in zip(open(val_path), range(n))]
    out = {}
    for k in (False, True):
        model = load_model(ckpt, torch.bfloat16, kernels=k)
        model.eval()
        lp, t0 = [], time.time()
        with torch.no_grad():
            for ids, lab in exs:
                x = torch.tensor([ids]).cuda()
                logp = torch.log_softmax(model(input_ids=x).logits[0, :-1].float(), -1)
                y = torch.tensor(lab[1:]).cuda()
                keep = y != -100
                lp.append(logp[keep].gather(1, y[keep][:, None])[:, 0].cpu())
            fwd = (time.time() - t0) / n
            enc = tok(json.loads(open(val_path).readline())["prompt"] + "\n", return_tensors="pt", add_special_tokens=False).to("cuda")
            torch.cuda.synchronize()
            t0 = time.time()
            model.generate(**enc, do_sample=True, temperature=0.7, num_return_sequences=8, max_new_tokens=gen_cap(tok, [val_path]),
                           eos_token_id=stop_ids(tok, ckpt), pad_token_id=tok.pad_token_id or tok.eos_token_id)
            torch.cuda.synchronize()
        out[k] = {"logp": torch.cat(lp), "sec_per_forward": round(fwd, 4), "sec_per_prediction_8_samples": round(time.time() - t0, 3)}
        del model
        torch.cuda.empty_cache()
    d = (out[True]["logp"] - out[False]["logp"]).abs()
    print(json.dumps({"tokens": d.numel(), "max_abs_logp_diff": d.max().item(), "mean_abs_logp_diff": d.mean().item(),
                      "reference": {k: v for k, v in out[False].items() if k != "logp"},
                      "kernels": {k: v for k, v in out[True].items() if k != "logp"}}, indent=1))


def check_batch(ckpt, val_path, n=32, bs=16):
    """Left-padded batches vs one unpadded example at a time (reference kernels): target-token log-probs of n val
    examples, and seconds per prediction (8 samples) when bs prompts are sampled together."""
    import time
    import torch
    from transformers import AutoTokenizer
    from .common import load_model
    tok = AutoTokenizer.from_pretrained(ckpt)
    exs = [_encode(tok, json.loads(l), 1024) for l, _ in zip(open(val_path), range(n))]
    model = load_model(ckpt, torch.bfloat16)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    single, batched = [], []
    with torch.no_grad():
        for ids, lab in exs:
            logp = torch.log_softmax(model(input_ids=torch.tensor([ids]).cuda()).logits[0, :-1].float(), -1)
            y = torch.tensor(lab[1:]).cuda()
            single.append(logp[y != -100].gather(1, y[y != -100][:, None])[:, 0].cpu())
        for i in range(0, n, bs):
            mb = exs[i:i + bs]
            L = max(len(x) for x, _ in mb)
            ids = torch.tensor([[pad] * (L - len(x)) + x for x, _ in mb]).cuda()
            att = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x, _ in mb]).cuda()
            logits = model(input_ids=ids, attention_mask=att).logits.float()
            for k, (x, lab) in enumerate(mb):
                logp = torch.log_softmax(logits[k, L - len(x):-1], -1)
                y = torch.tensor(lab[1:]).cuda()
                batched.append(logp[y != -100].gather(1, y[y != -100][:, None])[:, 0].cpu())
        prompts = [json.loads(l)["prompt"] + "\n" for l, _ in zip(open(val_path), range(bs))]
        tok.padding_side = "left"
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        torch.cuda.synchronize()
        t0 = time.time()
        model.generate(**enc, do_sample=True, temperature=0.7, num_return_sequences=8, max_new_tokens=gen_cap(tok, [val_path]),
                       eos_token_id=stop_ids(tok, ckpt), pad_token_id=pad)
        torch.cuda.synchronize()
    d = (torch.cat(batched) - torch.cat(single)).abs()
    print(json.dumps({"tokens": d.numel(), "max_abs_logp_diff": d.max().item(), "mean_abs_logp_diff": d.mean().item(),
                      "sec_per_prediction_8_samples_batched": round((time.time() - t0) / bs, 3)}, indent=1))


def read_partial(f):
    """The units of a partial evaluation file. the file is cut back to its last whole line, so a line
    cut by a preemption does not hide what is appended after it at the next resume."""
    done, good = {}, 0
    if os.path.exists(f):
        with open(f, "rb") as fh:
            for line in fh:
                try:
                    x = json.loads(line)
                except json.JSONDecodeError:
                    break
                if not line.endswith(b"\n"):
                    break
                done[x["node"]] = x["preds"]
                good += len(line)
        os.truncate(f, good)
    return done


def _check_partial():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "p.jsonl")
        open(f, "w").write('{"node": "a", "preds": [1]}\n{"node": "b", "preds": [2]}\n{"node": "c", "pr')
        assert set(read_partial(f)) == {"a", "b"}
        open(f, "a").write('{"node": "c", "preds": [3]}\n')
        assert set(read_partial(f)) == {"a", "b", "c"}  # the resumed line is read on the next resume
    print("read_partial ok")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "text":
        make_text(sys.argv[2], sys.argv[3], version=sys.argv[4] if len(sys.argv) > 4 else "v1", resid="--resid" in sys.argv,
                  gbdt=sys.argv[sys.argv.index("--gbdt") + 1] if "--gbdt" in sys.argv else None, stepwise="--stepwise" in sys.argv,
                  icl=int(sys.argv[sys.argv.index("--icl") + 1]) if "--icl" in sys.argv else 0)
    elif cmd == "train":
        kw = dict(zip(sys.argv[5::2], sys.argv[6::2]))
        train(sys.argv[2], sys.argv[3], sys.argv[4], epochs=int(kw.get("--epochs", 3)), lr=float(kw.get("--lr", 1e-5)),
              val_path=kw.get("--val"), seed=int(kw.get("--seed", 0)),
              save_epochs={int(e) for e in kw.get("--save-epochs", "").split(",") if e}, lora=int(kw.get("--lora", 0)))
    elif cmd == "eval":
        kw = dict(zip(sys.argv[4::2], sys.argv[5::2]))
        evaluate(sys.argv[2], sys.argv[3], calib_path=kw.get("--calib"), samples=int(kw.get("--samples", 32)),
                 temperature=float(kw.get("--temperature", 1.0)), kernels=kw.get("--kernels") == "1", name=kw.get("--name"),
                 out_dir=kw.get("--out"), min_rate=float(kw.get("--min-rate", 0.99)), shared=kw.get("--shared") == "1")
    elif cmd == "check-partial":  # python -m wm.predictor check-partial (CPU)
        _check_partial()
    elif cmd == "icl-check":  # python -m wm.predictor icl-check BASE_CKPT TEXT_DIR (one GPU; LLMWM_PROMPT=prompt_icl)
        icl_check(sys.argv[2], sys.argv[3])
    elif cmd == "lencheck":  # python -m wm.predictor lencheck TEXT_DIR TOKENIZER FIELD:TARGET ... (CPU job)
        lencheck(sys.argv[2], sys.argv[3], [x.split(":") for x in sys.argv[4:]])
    elif cmd == "checkkernels":
        check_kernels(sys.argv[2], sys.argv[3])
    elif cmd == "checkbatch":
        check_batch(sys.argv[2], sys.argv[3])
