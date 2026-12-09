"""Build the synthetic fixture of spec section 10.2.

Run from the repo root:

    python tests/fixtures/make_synthetic.py [output_dir]

The default output is tests/fixtures/synthetic/. The fixture is committed, so
the tests do not depend on this generator at run time. Every value is a
deterministic function of the parent and the program (hash based, no random
state), so the tests can recompute the expected numbers from the functions in
this module.

Layout, identical to the real dataset:

    plan/parents.json
    splits/units.jsonl, splits/nodes.jsonl, splits/SHA256
    v2/nodes/<parent>/root/, <node_id>/, <node_id>r/
    sealed/manifest.csv, sealed/v2/nodes/<parent>/<node_id>/   (unseal tests)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "synthetic"

FAMILY = "fakeia"
OTHER_FAMILY = "otherfam"
OTHER_PARENT = "otherfam-135m@final"

# Schedule constants of the fake family (spec section 3.4).
SCHEDULE = {"tokens_per_step": 1000, "total_steps": 200, "warmup_steps": 10, "min_lr_ratio": 0.1}

SIZES = {"10m": 1.0e7, "20m": 2.0e7, "135m": 1.35e8}
MODEL = {
    "10m": {"family": "gpt_neox", "params": 10_123_456, "layers": 2, "width": 64, "heads": 4,
            "kv_heads": 4, "mlp_type": "gelu-plain", "vocab": 1000, "linear_attn_layers": 0},
    "20m": {"family": "gpt_neox", "params": 20_456_789, "layers": 4, "width": 96, "heads": 4,
            "kv_heads": 4, "mlp_type": "gelu-plain", "vocab": 1000, "linear_attn_layers": 0},
    "135m": {"family": "llama", "params": 135_000_001, "layers": 3, "width": 128, "heads": 4,
             "kv_heads": 2, "mlp_type": "silu-gated", "vocab": 2000, "linear_attn_layers": 0},
}
ETA0 = {"10m": 1.0e-3, "20m": 5.0e-4, "135m": 2.0e-3}
ETA0_SOURCE = "published"
STAGES = {"step100": 100, "step200": 200}

TEXT_SETS = {"c4": "heldout_c4", "fwe": "heldout_fwe", "wiki26": "heldout_wiki26", "wikitext": "wikitext_val"}
TASKS = ["arc_easy", "arc_challenge", "piqa", "hellaswag", "winogrande", "lambada_openai"]
N_ROWS = 8
TOKENS_PER_ROW = 2047

ACTIONS = {
    "wanda50": {"method": "wanda", "op": "prune", "sparsity": 0.5},
    "sgpt24": {"method": "sparsegpt", "op": "prune", "sparsity": "2:4"},
    "sgpt50": {"method": "sparsegpt", "op": "prune", "sparsity": 0.5},
    "rtn4": {"bits": 4, "method": "rtn", "op": "quant"},
    "gptq4": {"act_order": True, "bits": 4, "method": "gptq", "op": "quant"},
    "gptq3": {"act_order": True, "bits": 3, "method": "gptq", "op": "quant"},
    "lora16": {"budget": 1, "kind": "lora", "op": "train", "rank": 16},
    "ft01": {"budget": 1, "kind": "ft", "op": "train", "r": 0.1},
    "cpt": {"budget": 1, "kind": "cpt", "op": "train"},
    "mag50": {"method": "magnitude", "op": "prune", "sparsity": 0.5},
}
# Effect of each action on the C4 loss, in nats per token, before the size,
# stage and position factors.
BASE_EFFECT = {
    "wanda50": 0.50, "sgpt24": 0.80, "sgpt50": 0.45, "rtn4": 0.30, "gptq4": 0.20, "gptq3": 0.90,
    "lora16": -0.05, "ft01": -0.03, "cpt": -0.02, "mag50": 0.60,
}
SIZE_FACTOR = {"10m": 1.2, "20m": 1.0, "135m": 0.8}
STAGE_FACTOR = {"step100": 0.9, "step200": 1.0, "final": 1.0}
TEXT_SET_TRANSFORM = {"c4": (1.0, 0.0), "fwe": (0.9, 0.0), "wiki26": (1.1, 0.0), "wikitext": (1.2, 0.01)}
REPLICATE_DELTA = 0.004
TIE_DELTA = 0.002

# The 12 anchor programs of spec Appendix A.4, as keys into ACTIONS.
ANCHORS = [
    ["wanda50"], ["sgpt24"], ["rtn4"], ["gptq4"], ["lora16"], ["ft01"], ["cpt"],
    ["sgpt50", "gptq4"], ["wanda50", "lora16"], ["lora16", "gptq4"], ["cpt", "wanda50"],
    ["sgpt50", "lora16", "gptq4"],
]
# Extra programs on every parent: (program, split rule). "dev" is train on
# seed-1 and otherfam parents and val on seed-2 parents. "val" is val everywhere.
EXTRAS = [
    (["rtn4", "wanda50"], "dev"),      # quantize then prune
    (["lora16", "wanda50"], "val"),    # swapped pair with the anchor wanda50 then lora16
    (["cpt", "gptq4"], "dev"),         # a cpt program
    (["mag50"], "dev"),                # magnitude pruning, no labels
    (["sgpt50"], "test_A"),            # sealed endpoint with a folder (visible false)
    (["gptq3"], "test_E"),             # sealed, no folder anywhere
]
# One parent carries a candidate set of size 4 (target 0|4) with a measured tie
# and a candidate set of size 2 (target 2:4|16).
SET_PARENT = "fakeia-10m-seed1@step100"
SET_EXTRAS = [(["ft01", "gptq4"], "dev"), (["sgpt24", "lora16"], "dev")]
# The otherfam parent has one val unit, so that the split that scores val units
# of the non-fakeia parents is not empty. Its program is a train unit on
# SET_PARENT, so it falls in the seen stratum.
OTHER_VAL_EXTRA = (["ft01", "gptq4"], "val")
# On SET_PARENT the gptq4 effect is the rtn4 effect plus TIE_DELTA.
TIE_PROGRAMS = (("rtn4",), ("gptq4",))

# Parents whose sealed test_A folder is in the visible copy (leftovers) rather
# than in sealed/.
LEFTOVER_SEALED_SEEDS = {1}


# ---------------------------------------------------------------------------
# Parents, programs, ids
# ---------------------------------------------------------------------------

def parent_records() -> list[dict]:
    out = []
    for size in ("10m", "20m"):
        for seed in (1, 2):
            for stage, step in STAGES.items():
                out.append({
                    "id": f"{FAMILY}-{size}-seed{seed}@{stage}",
                    "family": FAMILY,
                    "repo": f"FakeOrg/{FAMILY}-{size}-seed{seed}",
                    "revision": stage,
                    "params": SIZES[size],
                    "stage": stage,
                    "stage_frac": step / SCHEDULE["total_steps"],
                    "seed": seed,
                    "compress_only": False,
                    "data_cutoff": "2020-01",
                    "cutoff_type": "synthetic",
                    "fineweb_edu": "no",
                    "c4": "no",
                    "wikipedia": "no",
                    "data_sources": "synthetic fixture",
                })
    out.append({
        "id": OTHER_PARENT,
        "family": OTHER_FAMILY,
        "repo": "FakeOrg/otherfam-135m",
        "revision": "main",
        "params": SIZES["135m"],
        "stage": "final",
        "stage_frac": None,
        "seed": None,
        "compress_only": False,
        "data_cutoff": "2021-01",
        "cutoff_type": "synthetic",
        "fineweb_edu": "no",
        "c4": "no",
        "wikipedia": "no",
        "data_sources": "synthetic fixture",
    })
    return out


def parent_size(parent: str) -> str:
    if parent == OTHER_PARENT:
        return "135m"
    return parent.split("-")[1]


def parent_seed(parent: str) -> int | None:
    if parent == OTHER_PARENT:
        return None
    return int(parent.split("seed")[1].split("@")[0])


def parent_stage(parent: str) -> str:
    return parent.split("@")[1]


def dev_split(parent: str) -> str:
    seed = parent_seed(parent)
    return "val" if seed == 2 else "train"


def programs_for(parent: str) -> list[tuple[list[str], str]]:
    """(program keys, split) for every unit of the parent.

    The otherfam parent carries the anchors, the magnitude program and the two
    sealed programs only, so that exactly the 12 anchors are present on every
    parent, as in the real data.
    """
    out = [(p, dev_split(parent)) for p in ANCHORS]
    extras = list(EXTRAS) + (list(SET_EXTRAS) if parent == SET_PARENT else [])
    if parent == OTHER_PARENT:
        extras = [(keys, rule) for keys, rule in extras if keys[0] in ("mag50", "sgpt50", "gptq3")]
        extras.append(OTHER_VAL_EXTRA)
    for keys, rule in extras:
        split = dev_split(parent) if rule == "dev" else rule
        out.append((keys, split))
    return out


def program_json(keys: list[str]) -> str:
    return json.dumps([ACTIONS[k] for k in keys], sort_keys=True)


def node_id(parent: str, keys: list[str]) -> str:
    return hashlib.sha1(f"{parent}|{program_json(keys)}".encode()).hexdigest()[:16]


def _hash_int(text: str) -> int:
    return int(hashlib.sha1(text.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------------------
# Generative rule for the labels
# ---------------------------------------------------------------------------

def root_nll(parent: str) -> dict[str, float]:
    size = parent_size(parent)
    frac = STAGES.get(parent_stage(parent), 200) / SCHEDULE["total_steps"]
    c4 = 4.0 - 0.3 * math.log2(SIZES[size] / 1e7) - 0.2 * frac
    return {"c4": c4, "fwe": c4 - 0.2, "wiki26": c4 - 0.3, "wikitext": c4 + 0.2}


def noise(parent: str, keys: list[str]) -> float:
    seed = parent_seed(parent)
    if seed is None:
        return 0.0
    h = _hash_int(f"{seed}|{'/'.join(keys)}")
    return 0.01 * ((h % 5) - 2) / 2.0


def effect_c4(parent: str, keys: list[str]) -> float:
    """The C4 effect of a program on a parent. Closed form used by the tests."""
    if parent == SET_PARENT and tuple(keys) == TIE_PROGRAMS[1]:
        return effect_c4(parent, list(TIE_PROGRAMS[0])) + TIE_DELTA
    size = parent_size(parent)
    stage = parent_stage(parent)
    total = sum(BASE_EFFECT[k] * (1.0 + 0.1 * i) for i, k in enumerate(keys))
    return SIZE_FACTOR[size] * STAGE_FACTOR[stage] * total + noise(parent, keys)


def effect(parent: str, keys: list[str], text_set: str) -> float:
    a, b = TEXT_SET_TRANSFORM[text_set]
    return a * effect_c4(parent, keys) + b


def replicate_sign(parent: str, keys: list[str]) -> int:
    return 1 if _hash_int(f"rep|{parent}|{'/'.join(keys)}") % 2 else -1


def replicate_effect(parent: str, keys: list[str], text_set: str) -> float:
    a, b = TEXT_SET_TRANSFORM[text_set]
    return a * (effect_c4(parent, keys) + REPLICATE_DELTA * replicate_sign(parent, keys)) + b


def rows_for(mean: float, jitter_scale: float) -> np.ndarray:
    """8 aligned rows with the given mean. Spread is fixed, jitter alternates."""
    spread = 0.4 * np.array([-0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35])
    jitter = jitter_scale * np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=float)
    return mean + spread + jitter


def jitter_scale(parent: str, keys: list[str], replicate: bool) -> float:
    if not keys:
        return 0.0
    h = _hash_int(f"jit|{parent}|{'/'.join(keys)}|{int(replicate)}")
    return 0.01 * (1 + h % 3)


# State ---------------------------------------------------------------------

GLOBAL_FIELDS = ["probe_nll", "probe_nll_q0.1", "probe_nll_q0.5", "probe_nll_q0.9", "probe_nll_q0.99",
                 "logit_entropy", "logit_margin", "attn_entropy"]
SLOTS = ["attn_in", "attn_out", "mlp_in", "mlp_out"]
STATS = ["w_rms", "w_max_over_rms", "w_kurtosis", "w_outlier_frac", "w_top_sv_ratio",
         "sparsity", "act_rms", "act_outlier_ch_frac", "grad_ratio"]
BLOCK_KEYS = [f"{s}.{st}" for s in SLOTS for st in STATS]
N_BLOCKS = {"10m": 2, "20m": 4, "135m": 3}


def cur_sparsity(keys: list[str]) -> float:
    s = 0.0
    for k in keys:
        a = ACTIONS[k]
        if a["op"] == "prune":
            s = 0.5 if a["sparsity"] == "2:4" else float(a["sparsity"])
    return s


def cur_bits(keys: list[str]) -> int:
    b = 16
    for k in keys:
        a = ACTIONS[k]
        if a["op"] == "quant":
            b = int(a["bits"])
    return b


def global_state(parent: str, keys: list[str], y_c4: float) -> dict[str, float]:
    size = parent_size(parent)
    d = y_c4 - root_nll(parent)["c4"]
    probe = y_c4 + 0.1
    return {
        "probe_nll": probe,
        "probe_nll_q0.1": probe - 1.0,
        "probe_nll_q0.5": probe,
        "probe_nll_q0.9": probe + 1.0,
        "probe_nll_q0.99": probe + 2.0,
        "logit_entropy": 3.0 - 0.1 * math.log2(SIZES[size] / 1e7) + 0.1 * d,
        "logit_margin": 2.0 - 0.1 * d,
        "attn_entropy": 1.5 + 0.05 * d,
    }


def block_values(parent: str, keys: list[str]) -> list[dict[str, float]]:
    """Per-block values. The state block fields are their mean and population SD."""
    size = parent_size(parent)
    n = N_BLOCKS[size]
    base_shift = 0.01 * math.log2(SIZES[size] / 1e7)
    delta = 0.0
    for k in keys:
        a = ACTIONS[k]
        if a["op"] == "prune":
            delta += 0.05 * BASE_EFFECT[k]
        elif a["op"] == "quant":
            delta += 0.02
        else:
            delta -= 0.01 * abs(BASE_EFFECT[k])
    sparsity = cur_sparsity(keys)
    blocks = []
    for b in range(n):
        row = {}
        for i, key in enumerate(BLOCK_KEYS):
            base = 1.0 + 0.1 * i + base_shift + delta
            if key.endswith(".sparsity"):
                base = sparsity
            row[key] = base + 0.1 * (b - (n - 1) / 2.0) * (1.0 + 0.05 * i)
        blocks.append(row)
    return blocks


def state_from_blocks(parent: str, keys: list[str], y_c4: float) -> dict[str, float]:
    state = dict(global_state(parent, keys, y_c4))
    blocks = block_values(parent, keys)
    for key in BLOCK_KEYS:
        col = np.array([b[key] for b in blocks], dtype=float)
        state[f"{key}.mean"] = float(col.mean())
        state[f"{key}.sd"] = float(col.std(ddof=0))
    return state


def downstream(y_c4: float, d: float) -> dict:
    out: dict = {}
    for i, task in enumerate(TASKS):
        acc = min(0.95, max(0.05, 0.6 - 0.05 * i - 0.1 * d))
        entry = {"acc": acc, "acc_stderr": 0.01}
        if task in ("arc_easy", "arc_challenge", "piqa", "hellaswag"):
            entry["acc_norm"] = acc + 0.01
            entry["acc_norm_stderr"] = 0.01
        if task == "lambada_openai":
            entry["perplexity"] = math.exp(y_c4)
        out[task] = entry
    out["_versions"] = {t: 1.0 for t in TASKS}
    return out


def runtime(parent: str, keys: list[str]) -> dict[str, float]:
    size = parent_size(parent)
    thr = 1000.0 * (1.0 + 0.5 * cur_sparsity(keys) + (16 - cur_bits(keys)) / 16.0)
    return {
        "throughput_tok_s": thr,
        "latency_ms_tok": 1000.0 / thr,
        "peak_mem_gb": SIZES[size] * cur_bits(keys) / 8.0 / 1e9,
    }


def lr_integral_constant(steps: int) -> float:
    warm = sum(t / 16 for t in range(1, 17))
    rest = steps - 16
    decay = sum((1 + math.cos(math.pi * (i + 0.5) / rest)) / 2 for i in range(rest))
    return (warm + decay) / steps


# ---------------------------------------------------------------------------
# Folder writers
# ---------------------------------------------------------------------------

def write_json(path: Path, obj) -> None:
    """Write JSON in insertion order, so the state keys keep the file order of
    spec section 2.2."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")


def nll_block(means: dict[str, float]) -> dict:
    return {TEXT_SETS[t]: {"mean": float(means[t]), "tokens": N_ROWS * TOKENS_PER_ROW} for t in TEXT_SETS}


def write_rows(folder: Path, means: dict[str, float], parent: str, keys: list[str], replicate: bool,
               root_rows: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
    rows = {}
    for t in TEXT_SETS:
        if root_rows is None:
            r = rows_for(means[t], 0.0)
        else:
            d = means[t] - float(root_rows[t].mean())
            r = root_rows[t] + d + jitter_scale(parent, keys, replicate) * np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=float)
        rows[t] = r
        np.save(folder / f"nll_rows_{TEXT_SETS[t]}.npy", r.astype(np.float32))
    return rows


def gpu_seconds(kind: str, has_downstream: bool, budget: float = 1.0) -> dict[str, float]:
    out = {"load": 0.5}
    if kind == "root":
        out["probe"] = 1.0
    elif kind == "prune":
        out.update({"action": 2.0, "save": 0.3, "probe": 1.0})
    elif kind == "quant":
        out["action"] = 0.5
    elif kind == "train":
        out.update({"train": 100.0 * budget, "save": 0.3, "probe": 1.0})
    if has_downstream:
        out["downstream"] = 50.0
    for t in TEXT_SETS.values():
        out[f"nll_{t}"] = 0.5
    return out


def write_root(folder: Path, parent: str) -> dict[str, np.ndarray]:
    folder.mkdir(parents=True, exist_ok=True)
    size = parent_size(parent)
    y0 = root_nll(parent)
    labels = {
        "model_dir": f"/fake/hf_cache/{parent}",
        "token_dir": "/fake/tokens/abc",
        "model": MODEL[size],
        "state": state_from_blocks(parent, [], y0["c4"]),
        "downstream": downstream(y0["c4"], 0.0),
        "nll": nll_block(y0),
        "gpu_seconds": gpu_seconds("root", True),
        "runtime": runtime(parent, []),
    }
    write_json(folder / "labels.json", labels)
    write_json(folder / "probe_per_block.json", block_values(parent, []))
    return write_rows(folder, y0, parent, [], False, None)


def write_node(folder: Path, parent: str, keys: list[str], is_endpoint: bool, replicate: bool,
               root_rows: dict[str, np.ndarray]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    size = parent_size(parent)
    y0 = root_nll(parent)
    eff = {t: (replicate_effect if replicate else effect)(parent, keys, t) for t in TEXT_SETS}
    y = {t: y0[t] + eff[t] for t in TEXT_SETS}
    last = ACTIONS[keys[-1]]
    op = last["op"]
    budget = float(last.get("budget", 1.0))
    labels = {
        "model_dir": f"/fake/nodes_v2/{parent}/{node_id(parent, keys)}",
        "token_dir": "/fake/tokens/abc",
        "model": MODEL[size],
        "state": state_from_blocks(parent, keys, y["c4"]),
        "nll": nll_block(y),
        "gpu_seconds": gpu_seconds(op, is_endpoint, budget),
        "runtime": runtime(parent, keys),
    }
    if is_endpoint:
        labels["downstream"] = downstream(y["c4"], eff["c4"])
    write_json(folder / "labels.json", labels)
    write_json(folder / "probe_per_block.json", block_values(parent, keys))
    write_rows(folder, y, parent, keys, replicate, root_rows)

    k = len(keys)
    src = "root" if k == 1 else node_id(parent, keys[:-1])
    if k == 1:
        declared_parent = f"/fake/hf_cache/hub/models--FakeOrg--{parent.split('@')[0]}/snapshots/0123abcd"
    else:
        declared_parent = f"/fake/nodes_v2/{parent}/{src}/ckpt"
    action = dict(last)
    node = {"parent": declared_parent, "action": action, "gpu_seconds": labels["gpu_seconds"]}
    eta0 = ETA0[size]
    if op == "prune":
        if replicate:
            action["calib"] = "calib2"
        node["check"] = {"sparsity": cur_sparsity(keys)}
        if last["sparsity"] == "2:4":
            node["check"]["nm_ok"] = True
        node["stored_dtype"] = "float16"
        node["ckpt"] = f"/fake/nodes_v2/{parent}/{node_id(parent, keys)}/ckpt"
    elif op == "quant":
        if replicate:
            action["calib"] = "calib2"
        node["check"] = {"sparsity": cur_sparsity(keys[:-1]), "max_levels_in_group": 2 ** int(last["bits"])}
        node["stored_dtype"] = None
    else:
        steps = int(256 * budget)
        lr = eta0 * float(last["r"]) if last["kind"] == "ft" else eta0
        action.update({
            "slot": (3 if replicate else 0) + (k - 1),
            "lr": lr,
            "schedule": "cosine",
            "keep_mask": any(ACTIONS[kk]["op"] == "prune" for kk in keys[:-1]),
            "micro_batch": 16,
            "eta0": eta0,
            "eta0_source": ETA0_SOURCE,
        })
        if "r" in action:
            del action["r"]
        node.update({
            "ckpt": f"/fake/nodes_v2/{parent}/{node_id(parent, keys)}/ckpt",
            "stored_dtype": "float16",
            "steps": steps,
            "tokens": steps * 524_288,
            "lr_integral": lr_integral_constant(steps) * lr * steps,
            "world_size": 1,
            "accum": 16,
            "final_loss": y["c4"] - 0.2,
            "train_kernels": False,
            "train_fast": [],
            "check": {"zero_fraction_parent": cur_sparsity(keys[:-1]), "zero_fraction": cur_sparsity(keys[:-1])},
            "labelled": True,
            "nll": {TEXT_SETS[t]: y[t] for t in TEXT_SETS},
        })
    write_json(folder / "node.json", node)


# ---------------------------------------------------------------------------
# The whole fixture
# ---------------------------------------------------------------------------

def build(out: Path) -> dict:
    if out.exists():
        shutil.rmtree(out)
    (out / "plan").mkdir(parents=True)
    (out / "splits").mkdir(parents=True)
    parents = parent_records()
    write_json(out / "plan" / "parents.json", parents)

    units = []
    nodes: dict[str, dict] = {}
    passes_dev: dict[str, bool] = {}
    test_endpoints: set[str] = set()
    per_parent_programs: dict[str, list[tuple[list[str], str]]] = {}
    for p in parents:
        parent = p["id"]
        programs = programs_for(parent)
        per_parent_programs[parent] = programs
        for keys, split in programs:
            path = [node_id(parent, keys[: i + 1]) for i in range(len(keys))]
            units.append({
                "parent": parent,
                "path": path,
                "program": [ACTIONS[k] for k in keys],
                "split": split,
                "unit": path[-1],
            })
            for n in path:
                nodes.setdefault(n, {"node": n, "parent": parent})
                if split in ("train", "val"):
                    passes_dev[n] = True
            if split not in ("train", "val"):
                test_endpoints.add(path[-1])
    for n, rec in nodes.items():
        rec["visible"] = bool(passes_dev.get(n, False)) and n not in test_endpoints

    with open(out / "splits" / "units.jsonl", "w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    with open(out / "splits" / "nodes.jsonl", "w") as f:
        for n in sorted(nodes):
            f.write(json.dumps(nodes[n]) + "\n")
    with open(out / "splits" / "SHA256", "w") as f:
        for name in ("units.jsonl", "nodes.jsonl"):
            digest = hashlib.sha256((out / "splits" / name).read_bytes()).hexdigest()
            f.write(f"{digest}  {name}\n")

    # Folders
    manifest_rows = []
    endpoint_ids = {u["unit"] for u in units}
    for p in parents:
        parent = p["id"]
        pdir = out / "v2" / "nodes" / parent
        root_rows = write_root(pdir / "root", parent)
        seed = parent_seed(parent)
        seen_nodes: set[str] = set()
        for keys, split in per_parent_programs[parent]:
            for i in range(len(keys)):
                prefix = keys[: i + 1]
                nid = node_id(parent, prefix)
                if nid in seen_nodes:
                    continue
                seen_nodes.add(nid)
                if prefix[-1] == "mag50":
                    continue  # magnitude pruning: registered, no labels
                if prefix[-1] == "gptq3":
                    continue  # test_E endpoint: no folder anywhere
                is_endpoint = nid in endpoint_ids
                visible = nodes[nid]["visible"]
                if visible or seed in LEFTOVER_SEALED_SEEDS:
                    write_node(pdir / nid, parent, prefix, is_endpoint, False, root_rows)
                    if seed == 1:
                        write_node(pdir / (nid + "r"), parent, prefix, is_endpoint, True, root_rows)
                else:
                    sdir = out / "sealed" / "v2" / "nodes" / parent / nid
                    write_node(sdir, parent, prefix, is_endpoint, False, root_rows)
                    manifest_rows.append({"parent": parent, "node": nid, "split": split, "has_labels": "true"})
                if not visible and nid in endpoint_ids and seed in LEFTOVER_SEALED_SEEDS:
                    manifest_rows.append({"parent": parent, "node": nid, "split": split, "has_labels": "visible_copy"})

    (out / "sealed").mkdir(parents=True, exist_ok=True)
    with open(out / "sealed" / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["parent", "node", "split", "has_labels"])
        w.writeheader()
        for row in manifest_rows:
            w.writerow(row)

    summary = {
        "parents": len(parents),
        "units": len(units),
        "nodes": len(nodes),
        "visible_nodes": sum(1 for n in nodes.values() if n["visible"]),
        "units_by_split": {s: sum(1 for u in units if u["split"] == s) for s in sorted({u["split"] for u in units})},
    }
    write_json(out / "FIXTURE_SUMMARY.json", summary)
    return summary


def main(argv: list[str]) -> int:
    out = Path(argv[1]).resolve() if len(argv) > 1 else DEFAULT_OUT
    summary = build(out)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
