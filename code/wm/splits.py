"""Splits, fixed before collection, and the sealed loader.

  python -m wm.splits plan/parents.json splits/      # writes splits/units.jsonl, splits/nodes.jsonl, splits/SHA256

A unit is (parent, program). Assignment is a deterministic function of the registry and the program sets:
  test_D  size extrapolation: Qwen3-14B, Olmo 3 32B (both stages), Llama-3.1-70B
  test_C  unseen family: llama3 and granite33 (sealed whole; Llama's 70B counts as test_D)
  test_F  unseen method: every unit with an AWQ step, on every parent (decided before any AWQ label)
  test_B  unseen seeds / stages: Pythia seeds 7-9 (all stages); OLMo-2 1B stage 1 at ~25%; DataDecide-1B large-aux-3
  val     model selection: Pythia seed 6 (all stages); DataDecide-1B large-aux-2
  then, on every remaining (training) parent:
  test_E  the test-only programs (GPTQ 3 / 5 bit, 2B budget, Wanda / SparseGPT 40% / 60% alone and + GPTQ 4-bit)
  test_A  20% of the non-anchor programs, stratified by length
  val     10% of the non-anchor programs
  train   the rest (anchors always stay in train)
A node's label is visible for training iff some train or val program passes through it and it is not the endpoint of
a test unit (11-23: such an endpoint is sealed even on a train or val path); every other node is sealed. Labels of sealed units / nodes are read only through `load(..., unseal=True)` with
LLMWM_UNSEAL=1 set, and every unseal is appended to splits/unseal_log.txt.
the quantize-then-prune mirrors are a registry of their own (`python -m wm.splits order plan/parents.json splits`:
splits/units_order.jsonl, splits/nodes_order.jsonl), split order_train / order_val / order_test by their forward unit;
order_test is sealed like the test splits.
"""
import datetime
import collections
import hashlib
import json
import os
import sys

from .programs import ANCHORS, awq_set, broad_set, dense_set, key, magnitude_set, node_id, test_f47_set, test_only_set, test_only_v3

DENSE = {  # dense-tier parents (cost_estimate.md); the Llama ones give full candidate sets on an unseen family
    "pythia-410m-seed1@step143000", "SmolLM2-360M@main", "Qwen3-0.6B-Base@main", "pythia-1.4b@step143000",
    "Llama-3.2-1B@main", "pythia-2.8b@step143000", "Llama-3.2-3B@main", "Qwen3-1.7B-Base@main",
    "Qwen3-4B-Base@main", "Qwen3-8B-Base@main", "OLMo-2-0425-1B@main"}
ANCHOR_KEYS = {tuple(map(key, p)) for p in ANCHORS}


def h(*parts):
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12], 16)


SEALED42_FAMILIES = ("ernie45", "sarashina22", "tri", "tucano", "llammlein", "gpt3fi", "opencalm",
                     "rakuten2", "danube3", "croissant", "kl3m", "timecapsule", "lfm25", "violet",  # Hunyuan left (review 11-25)
                     "internlm25", "minicpm5", "kanana15", "stablelm2")  # batch 9b (eighteenth pass)


def parent_split(e, olmo2_heldout):
    if e["repo"] in ("Qwen/Qwen3-14B-Base", "allenai/Olmo-3-1125-32B", "meta-llama/Llama-3.1-70B"):
        return "test_D"
    if e["family"] in ("llama3", "granite33") or e["family"] in SEALED42_FAMILIES:  # Granite 3.3: (11-23); (11-25)
        return "test_C"
    if (e["family"] == "pythia" and e["seed"] in (7, 8, 9)) or e["id"] == olmo2_heldout:
        return "test_B"
    if e["family"] == "datadecide" and e["seed"] == "large-aux-3":  # seed axis
        return "test_B"
    if e["family"] == "pythia" and e["seed"] == 6:
        return "val"
    if e["family"] == "datadecide" and e["seed"] == "large-aux-2":
        return "val"
    return None  # a training parent: split per program


def programs_of(e):
    if e["compress_only"]:  # v3: magnitude joins the prunes and AWQ 4-bit the quantizers, after the v2 units
        from .programs import P, P_MAG, Q, Q_AWQ
        return [(p,) for p in P] + [(q,) for q in Q] + [(p, q) for p in P for q in Q] + \
            [(p,) for p in P_MAG] + [(p, q) for p in P_MAG for q in Q] + \
            [(q,) for q in Q_AWQ] + [(p, q) for p in P + P_MAG for q in Q_AWQ]
    large = e["params_nominal"] >= 1e9  # one 8-bit program (GPTQ 8-bit alone) on parents >= 1B (by name)
    progs = dense_set(e["id"], large=large) if e["id"] in DENSE else broad_set(e["id"], large=large)
    seen = {tuple(map(key, p)) for p in progs}
    return progs + [a for a in ANCHORS if tuple(map(key, a)) not in seen]


UNSEEN_METHODS = ("awq", "hqq", "nf4", "ria")  # test_F


def unit_split(e, ps, p):
    k = tuple(map(key, p))
    if any(a.get("method") in UNSEEN_METHODS for a in p):  # / held out of training entirely, on every parent
        return "test_F"
    if ps is not None:
        return ps
    if any(a in str(k) for a in ('"bits": 3', '"bits": 5', '"budget": 2', '"sparsity": 0.4', '"sparsity": 0.6')):
        return "test_E"
    if k in ANCHOR_KEYS:
        return "train"
    r = h(e["id"], *k) % 100  # stratification by length: the hash is drawn per (parent, program)
    return "test_A" if r < 20 else ("val" if r < 30 else "train")


def build(reg):
    olmo2 = sorted((e for e in reg if e["family"] == "olmo2" and e["stage"] == "stage1"), key=lambda e: e["stage_frac"])
    olmo2_heldout = olmo2[1]["id"]  # the ~25% stage-1 checkpoint
    units = []
    for e in reg:
        ps = parent_split(e, olmo2_heldout)
        progs = programs_of(e)
        if ps is None:
            progs = progs + test_only_set()
        if not e["compress_only"]:  # v3: magnitude programs never pass through a node only test programs reach,
            path = lambda p: [node_id(e["id"], p[:i]) for i in range(1, len(p) + 1)]  # so no v2 node changes visibility
            vis = {n for p in progs if unit_split(e, ps, p) in ("train", "val") for n in path(p)}
            reach = {n for p in progs for n in path(p)}
            progs = progs + magnitude_set(e["id"], programs_of(e), large=e["params_nominal"] >= 1e9, dense=e["id"] in DENSE,
                                          ok=lambda p: all(n in vis or n not in reach for n in path(p)))
            if ps is None:
                progs = progs + test_only_v3()  # AWQ 3-bit
            progs = progs + awq_set(e["id"], programs_of(e), dense=e["id"] in DENSE)  # all test_F: no visibility to protect
        progs = progs + test_f47_set()  # on every parent: test_F, new endpoints only (shared prefix: SparseGPT 50%)
        for p in progs:
            nodes = [node_id(e["id"], p[:i]) for i in range(1, len(p) + 1)]
            units.append({"unit": node_id(e["id"], p), "parent": e["id"], "program": list(p), "split": unit_split(e, ps, p),
                          "path": nodes})
    sealed_ends = {u["unit"] for u in units if u["split"].startswith("test")}  # even on a train / val path
    visible = {n for u in units if u["split"] in ("train", "val") for n in u["path"]} - sealed_ends
    node_rows = {}
    for u in units:
        for n in u["path"]:
            node_rows.setdefault(n, {"node": n, "parent": u["parent"], "visible": n in visible})
    return units, list(node_rows.values())


def write(reg_path, out_dir):
    reg = json.load(open(reg_path))
    units, nodes = build(reg)
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in (("units.jsonl", units), ("nodes.jsonl", nodes)):
        with open(os.path.join(out_dir, name), "w") as f:
            f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    digest = {n: hashlib.sha256(open(os.path.join(out_dir, n), "rb").read()).hexdigest() for n in ("units.jsonl", "nodes.jsonl")}
    with open(os.path.join(out_dir, "SHA256"), "w") as f:
        f.writelines(f"{v}  {k}\n" for k, v in digest.items())
    return units, nodes, digest


def load(split_dir, split, unseal=False):
    """Units of one split. Test splits need unseal=True AND LLMWM_UNSEAL=1; each unseal is logged. the order splits
    are read from units_order.jsonl; order_test is sealed like the test splits (opened with them, under the same log)."""
    if split.startswith("test") or split == "order_test":
        if not (unseal and os.environ.get("LLMWM_UNSEAL") == "1"):
            raise PermissionError(f"{split} is sealed: pass unseal=True with LLMWM_UNSEAL=1 (final evaluation only)")
        with open(os.path.join(split_dir, "unseal_log.txt"), "a") as f:
            f.write(f"{datetime.datetime.now(datetime.timezone.utc).isoformat()} {split} pid={os.getpid()}\n")
    with open(os.path.join(split_dir, "units_order.jsonl" if split.startswith("order_") else "units.jsonl")) as f:
        return [u for u in map(json.loads, f) if u["split"] == split]


def strata(reg, units):
    """every test_A and val unit is `seen` (its program is a train unit on some parent) or `new`;
    same_size: a train unit with this program exists on a parent of the same size."""
    size = {e["id"]: e["params_nominal"] for e in reg}
    prog = lambda u: tuple(map(key, u["program"]))
    seen, seen_size = set(), set()
    for u in units:
        if u["split"] == "train":
            seen.add(prog(u))
            seen_size.add((prog(u), size[u["parent"]]))
    return [{"unit": u["unit"], "parent": u["parent"], "split": u["split"],
             "stratum": "seen" if prog(u) in seen else "new", "same_size": (prog(u), size[u["parent"]]) in seen_size}
            for u in units if u["split"] in ("test_A", "val")]


def dev_splits(reg, units, st):
    """dev splits inside the visible data, one per test axis; settings are selected on their mean, val is a
    check only. Each split: score_units (scored) and train_parents (whose visible nodes may be training rows).
    Training rows never include val endpoints or calib units, on any split. calib: 10% of the train units of
    the training parents, drawn by hash, kept out of every training set, used only to calibrate intervals; a split's
    calibration uses calib minus its own score units."""
    P = {e["id"]: e for e in reg}
    training = sorted({u["parent"] for u in units if u["split"] == "train"})  # parents split per program
    pyth = lambda pid: P[pid]["family"] == "pythia"
    visible = lambda pids: sorted(u["unit"] for u in units if u["parent"] in pids and u["split"] in ("train", "val"))
    seed6 = sorted({u["parent"] for u in units if pyth(u["parent"]) and P[u["parent"]]["seed"] == 6})
    final_py = [p for p in training if pyth(p) and P[p]["stage"] == "step143000"]
    stage = [p for p in final_py if P[p]["seed"] in (1, 2, 3, 4, 5)]
    size410 = [p for p in training if pyth(p) and P[p]["params_nominal"] == 4.05e8]
    small_py = [p for p in training if pyth(p) and P[p]["params_nominal"] in (7.0e7, 1.62e8)]
    other = [p for p in training if not pyth(p)]
    new = sorted(x["unit"] for x in st if x["split"] == "val" and x["stratum"] == "new" and x["parent"] in training)
    calib = sorted(u["unit"] for u in units if u["split"] == "train" and u["parent"] in training and h("calib", u["unit"]) % 10 == 0)
    return {
        "seed": {"rule": "score Pythia seed 6 (all stages); train on the training parents",
                 "score_units": visible(seed6), "train_parents": training},
        "stage": {"rule": "score Pythia seeds 1-5 at step 143000; train on the training parents except every Pythia step 143000",
                  "score_units": visible(stage), "train_parents": [p for p in training if p not in final_py]},
        "size": {"rule": "train on Pythia 70M and 160M; score Pythia 410M (seeds 1-5)",
                 "score_units": visible(size410), "train_parents": small_py},
        "family": {"rule": "train on Pythia; score the other training families (SmolLM2, Qwen3-0.6B; later OLMo-2, Qwen3 1.7B-8B)",
                   "score_units": visible(other), "train_parents": [p for p in training if pyth(p)]},
        "programs": {"rule": "score the val units whose program is in no training parent (#19 `new`); train on the training parents",
                     "score_units": new, "train_parents": training},
        "calib": {"rule": "10% of the training parents' train units by hash; in no training set", "units": calib},
    }


V3_SETTINGS = {  # / / held-out steps; a row with one never trains in that split (units and internal nodes)
    "settings-interp": [{"op": "quant", "bits": 6}],  # between seen settings: the analog of 40% and 5-bit
    "settings-extrap": [{"op": "prune", "sparsity": 0.5}, {"op": "quant", "bits": 4}],  # beyond them: 60% and 3-bit
    # leave one method out, five folds (each method once; the dev split `method` is their mean): the analog of test_F
    **{f"method-{m}": [{"method": m}] for m in ("wanda", "sparsegpt", "magnitude", "rtn", "gptq")},
}


def dev_splits_v3(reg, units):
    """The v3 dev splits, from visible units only (train / val splits). Families are the
    leave-family-out lineages of splits/clusters.json; folds go by hash. Entries: score_units, train_parents and, for
    the settings and method splits, held_out_steps (wm.dataset.views drops every row with such a step from training).
    Fold entries (family-<lineage>, programs-<k>) are scored together as one dev split."""
    from .clusters import load
    from .dataset import has_step
    P, lin = {e["id"]: e for e in reg}, load("lineage")
    training = sorted({u["parent"] for u in units if u["split"] == "train"})
    tset = set(training)
    vis = [u for u in units if u["split"] in ("train", "val")]
    pyth = lambda pid: P[pid]["family"] == "pythia"
    step = lambda pid: int(P[pid]["stage"][4:]) if P[pid]["stage"].startswith("step") else None
    calib = sorted(u["unit"] for u in units if u["split"] == "train" and u["parent"] in training and h("calib", u["unit"]) % 10 == 0)
    cset = set(calib)
    def on(pids):
        S = set(pids)  # once: pids may be a generator
        return sorted(u["unit"] for u in vis if u["parent"] in S)
    seed = sorted({u["parent"] for u in units if (pyth(u["parent"]) and P[u["parent"]]["seed"] == 6)
                   or (P[u["parent"]]["family"] == "datadecide" and P[u["parent"]]["seed"] == "large-aux-2")})
    # stage: every run with at least three registered checkpoints among the training parents; Pythia scored after
    # step 120000, the other runs at their last checkpoint (stage_frac 1 or the release), all of them out of training
    run, by_run = load("run"), collections.defaultdict(list)
    for p in training:
        by_run[run[p]].append(p)
    frac = lambda p: P[p]["stage_frac"] if P[p]["stage_frac"] is not None else 1.0
    late = sorted(p for ps in by_run.values() if len(ps) >= 3 for p in ps
                  if (pyth(p) and step(p) > 120000) or (not pyth(p) and frac(p) == max(map(frac, ps))))
    out = {"calib": {"rule": "10% of the training parents' train units by hash; in no training set", "units": calib},
           "seed": {"rule": "score Pythia seed 6 and DataDecide-1B large-aux-2 (whole-val parents); train on the training parents",
                    "score_units": on(seed), "train_parents": training},
           "stage": {"rule": "every run with >= 3 checkpoints: Pythia after step 120000, the others at their last checkpoint, "
                             "scored; train on the training parents except those (#44)",
                     "score_units": on(late), "train_parents": [p for p in training if p not in set(late)]},
           "size": {"rule": "train on every training parent below 0.7B; score every training parent of 1B and more (#44)",
                    "score_units": on(p for p in training if P[p]["params_nominal"] >= 1e9),
                    "train_parents": [p for p in training if P[p]["params_nominal"] < 7e8]},
           "size-pythia": {"rule": "train on Pythia 70M and 160M; score Pythia 410M (training parents); reported, not in the dev mean",
                           "score_units": on(p for p in training if pyth(p) and P[p]["params_nominal"] == 4.05e8),
                           "train_parents": [p for p in training if pyth(p) and P[p]["params_nominal"] in (7.0e7, 1.62e8)],
                           "dev_mean": False}}
    for L in sorted({lin[p] for p in training if not pyth(p)}):
        out[f"family-{L}"] = {"rule": f"leave-family-out: score lineage {L}; train on every other training parent",
                              "score_units": on(p for p in training if lin[p] == L),
                              "train_parents": [p for p in training if lin[p] != L]}
    pk = lambda u: json.dumps(u["program"], sort_keys=True)
    for k in range(5):  # a held-out program leaves every training and calib row, internal nodes included (views)
        fold = sorted(u["unit"] for u in vis if u["parent"] in tset and u["unit"] not in cset and h("programs", pk(u)) % 5 == k)
        U_ = {u["unit"]: u for u in vis}
        out[f"programs-{k}"] = {"rule": f"5-fold leave-programs-out by program hash: fold {k} out of every training and calib row, "
                                        "scored on the training parents",
                                "score_units": fold, "train_parents": training,
                                "held_out_programs": sorted({pk(U_[x]) for x in fold})}
    for name, held in V3_SETTINGS.items():
        out[name] = {"rule": f"hold out every program with a step matching {held}, in units and internal nodes; score those on the training parents",
                     "score_units": sorted(u["unit"] for u in vis if u["parent"] in tset and u["unit"] not in cset
                                           and has_step(u["program"], held)),
                     "train_parents": training, "held_out_steps": held}
    folds = [set(out[f"programs-{k}"]["score_units"]) for k in range(5)]  # self-checks
    assert sum(map(len, folds)) == len(set().union(*folds)) == sum(u["parent"] in tset and u["unit"] not in cset for u in vis)
    U = {u["unit"]: u for u in units}
    for name, held in V3_SETTINGS.items():
        assert all(has_step(U[x]["program"], held) for x in out[name]["score_units"]), name
    for k, v in out.items():
        if k.startswith("family-"):
            assert {lin[U[x]["parent"]] for x in v["score_units"]} == {k[7:]} and not any(lin[p] == k[7:] for p in v["train_parents"]), k
    return out


def small_views_v3(reg, units, calib):
    """five small-model views on visible data (train / val units, calib out): Pythia 70M / 160M / 410M seeds 1-6,
    SmolLM2-135M / 360M and Qwen3-0.6B. Not dev splits: outside the dev mean and section 9b. Same entries as dev_v3.json,
    so wm.dataset.views(version="small") keeps every score unit and held-out program out of training, internal nodes
    included."""
    P = {e["id"]: e for e in reg}
    py = lambda p: P[p]["family"] == "pythia" and P[p]["params_nominal"] < 5e8 and 1 <= P[p]["seed"] <= 6
    other = {"SmolLM2-135M@main", "SmolLM2-360M@main", "Qwen3-0.6B-Base@main"}
    scope = {p for p in P if py(p)} | other
    vis = [u for u in units if u["split"] in ("train", "val") and u["parent"] in scope and u["unit"] not in calib]
    U = {u["unit"]: u for u in vis}
    pars = lambda f: sorted(p for p in scope if f(p))
    on = lambda ps: sorted(u["unit"] for u in vis if u["parent"] in set(ps))
    step = lambda p: int(P[p]["stage"][4:])
    s15 = pars(lambda p: py(p) and P[p]["seed"] <= 5)
    pk = lambda u: json.dumps(u["program"], sort_keys=True)
    held = sorted(u["unit"] for u in vis if u["parent"] in set(s15) and h("small-programs", pk(u)) % 10 == 0)
    out = {"small-seed": {"rule": "train on Pythia seeds 1-5, score Pythia seed 6", "train_parents": s15,
                          "score_units": on(pars(lambda p: py(p) and P[p]["seed"] == 6))},
           "small-programs": {"rule": "score 10% of the programs of the seed 1-5 parents (by a hash of the program), every row "
                                      "with such a program out of training; train on the other programs", "train_parents": s15,
                              "score_units": held, "held_out_programs": sorted({pk(U[x]) for x in held})},
           "small-stage": {"rule": "train on Pythia steps 4000, 16000, 64000; score step 143000 (other steps not in this view)",
                           "train_parents": pars(lambda p: py(p) and step(p) in (4000, 16000, 64000)),
                           "score_units": on(pars(lambda p: py(p) and step(p) == 143000))},
           "small-size": {"rule": "train on Pythia 70M and 160M, score Pythia 410M", "train_parents": pars(lambda p: py(p) and P[p]["params_nominal"] < 3e8),
                          "score_units": on(pars(lambda p: py(p) and P[p]["params_nominal"] > 3e8))},
           "small-family": {"rule": "train on Pythia, score SmolLM2-135M / 360M and Qwen3-0.6B", "train_parents": pars(py),
                            "score_units": on(other)}}
    for k, v in out.items():  # self-checks: score parents never train (but small-programs), calib out, visible units only
        assert v["score_units"] and not set(v["score_units"]) & calib, k
        assert k == "small-programs" or not {U[x]["parent"] for x in v["score_units"]} & set(v["train_parents"]), k
    return {"rule": "#50 (owner 27 Nov): small-model views on visible data, outside the dev mean and section 9b", **out}


def write_small_v3(reg_path, out_dir):
    f = os.path.join(out_dir, "small_v3_views.json")
    if os.path.exists(f):
        raise SystemExit(f"{f} exists and is fixed")
    calib = set(json.load(open(os.path.join(out_dir, "dev_v3.json")))["calib"]["units"])
    v = small_views_v3(json.load(open(reg_path)), [json.loads(l) for l in open(os.path.join(out_dir, "units.jsonl"))], calib)
    with open(f, "w") as fh:
        json.dump(v, fh, indent=1, sort_keys=True)
    return {k: {"score_units": len(x["score_units"]), "train_parents": len(x["train_parents"])} for k, x in v.items() if k != "rule"}, rehash(out_dir)


def new_programs(reg, units, small, run):
    """test_G, the 12 programs of `programs.unseen_programs` on the earliest and the latest
    checkpoint (by stage_frac, a missing value read as 1, ties by id) of every run (`run`: parent -> run) among the
    stage-1 training parents (in `small`, with a train unit). A file of its own; units.jsonl and nodes.jsonl unchanged.
    Sealed like every test split: its endpoints, and every node that no train or val program passes through."""
    from .programs import unseen_programs
    registered = {tuple(map(key, u["program"][:i + 1])) for u in units for i in range(len(u["program"]))}
    progs = [p for _, _, p in unseen_programs(registered)]
    assert not {tuple(map(key, p)) for p in progs} & registered and len(progs) == 12
    sf = {e["id"]: (1.0 if e.get("stage_frac") is None else e["stage_frac"]) for e in reg}
    by = collections.defaultdict(list)
    for pid in sorted({u["parent"] for u in units if u["split"] == "train" and u["parent"] in small}):
        by[run[pid]].append(pid)
    parents = sorted({x for ps in by.values() for x in (min(ps, key=lambda q: (sf[q], q)), max(ps, key=lambda q: (sf[q], q)))})
    return [{"parent": pid, "path": [node_id(pid, p[:i + 1]) for i in range(len(p))], "program": list(p), "split": "test_G",
             "unit": node_id(pid, p)} for pid in parents for p in progs]


def write_new_programs(reg_path, out_dir):
    f = os.path.join(out_dir, "units_new_programs.jsonl")
    if os.path.exists(f):
        raise SystemExit(f"{f} exists and is fixed")
    units = [json.loads(l) for l in open(os.path.join(out_dir, "units.jsonl"))]
    small = set(open(os.path.join(os.path.dirname(os.path.abspath(reg_path)), "small_v3.txt")).read().split())
    run = json.load(open(os.path.join(out_dir, "clusters.json")))["run"]
    g = new_programs(json.load(open(reg_path)), units, small, run)
    assert not {u["unit"] for u in g} & {n for u in units for n in u["path"]}  # every endpoint is a new node
    with open(f, "w") as fh:
        fh.writelines(json.dumps(u, sort_keys=True) + "\n" for u in g)
    return {"units": len(g), "parents": len({u["parent"] for u in g})}, rehash(out_dir)


ORDER_SPLIT = {"train": "order_train", "val": "order_val"}  # every test split of a forward unit -> order_test


def order_units(units, nodes, other=()):
    """the quantize-then-prune mirrors of `programs.mirror_set` as a registry of their own, next to
    units.jsonl (no arm of the primary comparison trains on a mirror row). A mirror takes the split of its forward unit
    under its own name (train -> order_train, val -> order_val, any test split -> order_test: a pair is never divided
    between training and test) and carries the forward unit's id and split. Visibility by the rule of `build`, with
    order_train / order_val as the train / val programs: a node is visible iff a visible mirror passes through it and it is
    not the endpoint of a test unit, i.e. a leaf iff its forward unit is train or val, a new prefix (Q) iff a visible
    mirror passes through it; a prefix registered as the single-action unit (Q) of its parent keeps its visibility of
    nodes.jsonl (a test unit stays sealed when a visible mirror passes through it). other: the units of the other
    registry files (test_G), which no mirror node may meet. Returns (rows of units_order.jsonl, rows of nodes_order.jsonl:
    node, parent, visible, registered)."""
    from .programs import mirror_set
    vis = {n["node"]: n["visible"] for n in nodes}
    single = {u["unit"]: u["split"] for u in units if len(u["program"]) == 1}
    rows = []
    for u, m in mirror_set(units):
        assert u["split"] in ("train", "val", "test_A", "test_B", "test_C", "test_D"), u  # test_E / F: settings, methods
        path = [node_id(u["parent"], m[:i + 1]) for i in range(len(m))]
        rows.append({"unit": path[-1], "parent": u["parent"], "program": list(m), "path": path,
                     "split": ORDER_SPLIT.get(u["split"], "order_test"), "forward_unit": u["unit"], "forward_split": u["split"]})
    assert len({r["unit"] for r in rows}) == len(rows) and not {r["unit"] for r in rows} & vis.keys(), "a leaf is registered"
    assert not {n for r in rows for n in r["path"]} & {n for u in other for n in u["path"]}, "a mirror node is in another file"
    through = {n for r in rows if r["split"] != "order_test" for n in r["path"]}
    out = {}
    for r in rows:
        pre = r["path"][0]
        if pre in vis:  # registered: only as the single-action unit (Q) of this parent, visible iff that unit is train / val
            assert pre in single and vis[pre] == (single[pre] in ("train", "val")), pre
        for n in r["path"]:
            out.setdefault(n, {"node": n, "parent": r["parent"], "registered": n in vis, "visible": vis.get(n, n in through)})
    return rows, list(out.values())


def order_counts(rows, nrows, units):
    """The counts of's table (no label read) and the visibility of the mirror nodes."""
    C = lambda it: dict(sorted(collections.Counter(it).items()))
    single = {u["unit"]: u["split"] for u in units if len(u["program"]) == 1}
    nv = {n["node"]: n for n in nrows}
    pre = sorted({r["path"][0] for r in rows})
    reg = [p for p in pre if nv[p]["registered"]]
    return {"pairs": len(rows), "parents": len({r["parent"] for r in rows}),
            "by_forward_split": C(r["forward_split"] for r in rows), "by_split": C(r["split"] for r in rows),
            "by_pruner": C(r["program"][1]["method"] for r in rows), "by_bits": C(r["program"][0]["bits"] for r in rows),
            "prefixes": len(pre), "prefixes_registered": len(reg),
            "prefixes_registered_in_a_test_split": sum(single[p].startswith("test") for p in reg), "prefixes_new": len(pre) - len(reg),
            "visible": {"leaves": sum(nv[r["unit"]]["visible"] for r in rows),
                        "registered_prefixes": sum(nv[p]["visible"] for p in reg),
                        "new_prefixes": sum(nv[p]["visible"] for p in pre if not nv[p]["registered"]),
                        "visible_leaves_behind_a_sealed_prefix": sum(nv[r["unit"]]["visible"] and not nv[r["path"][0]]["visible"] for r in rows)},
            "nodes": len(nrows)}


def write_order(reg_path, out_dir):
    """splits/units_order.jsonl and splits/nodes_order.jsonl (`order_units`), hashed in SHA256.aux; written once.
    units.jsonl, nodes.jsonl, units_new_programs.jsonl and every split stay as they are."""
    for n in ("units_order.jsonl", "nodes_order.jsonl"):
        if os.path.exists(os.path.join(out_dir, n)):
            raise SystemExit(f"{out_dir}/{n} exists and is fixed")
    reg = {e["id"] for e in json.load(open(reg_path))}
    rd = lambda n: [json.loads(l) for l in open(os.path.join(out_dir, n))] if os.path.exists(os.path.join(out_dir, n)) else []
    units = rd("units.jsonl")
    rows, nrows = order_units(units, rd("nodes.jsonl"), rd("units_new_programs.jsonl"))
    assert {r["parent"] for r in rows} <= reg
    for n, rs in (("units_order.jsonl", rows), ("nodes_order.jsonl", nrows)):
        with open(os.path.join(out_dir, n), "w") as fh:
            fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rs)
    return order_counts(rows, nrows, units), rehash(out_dir)


def strata_v3(reg, units, nodes, scope=None, calib=()):
    """/ every test_A and val unit is `seen` if its program is in a training row of some training parent (a
    train unit or a visible internal node: a visible node that is no unit's endpoint), else `new`; same_size likewise.
   , per stage: scope = the stage's parents (its training rows and the units listed; None: every parent),
    calib = units in no training set (stage 1: plan/small_v3.txt and the calib units of dev_v3.json)."""
    size, vis = {e["id"]: e["params_nominal"] for e in reg}, {n["node"]: n["visible"] for n in nodes}
    inside = lambda pid: scope is None or pid in scope
    training = {u["parent"] for u in units if u["split"] == "train" and inside(u["parent"])}
    prog = lambda p: tuple(map(key, p))
    ends = {u["unit"] for u in units}
    seen, seen_size = set(), set()
    for u in units:
        if u["parent"] not in training:
            continue
        rows = [(u["program"], u["unit"])] if u["split"] == "train" and u["unit"] not in calib else []
        rows += [(u["program"][:i + 1], n) for i, n in enumerate(u["path"][:-1]) if vis.get(n) and n not in ends]
        for p, _ in rows:
            seen.add(prog(p))
            seen_size.add((prog(p), size[u["parent"]]))
    return [{"unit": u["unit"], "parent": u["parent"], "split": u["split"],
             "stratum": "seen" if prog(u["program"]) in seen else "new",
             "same_size": (prog(u["program"]), size[u["parent"]]) in seen_size}
            for u in units if u["split"] in ("test_A", "val") and inside(u["parent"])]


def write_strata_stage1(reg_path, out_dir):
    """strata_v3_stage1.jsonl, the strata of the test_A and val units of stage 1 from the rows stage 1 trains
    on. Written once; strata_v3.jsonl stays as it is. Stage 2's
    file follows from the rows of the final predictor once phase 2 has them."""
    f = os.path.join(out_dir, "strata_v3_stage1.jsonl")
    if os.path.exists(f):
        raise SystemExit(f"{f} exists and is fixed")
    reg = json.load(open(reg_path))
    units = [json.loads(l) for l in open(os.path.join(out_dir, "units.jsonl"))]
    nodes = [json.loads(l) for l in open(os.path.join(out_dir, "nodes.jsonl"))]
    scope = set(open(os.path.join(os.path.dirname(os.path.abspath(reg_path)), "small_v3.txt")).read().split())
    calib = set(json.load(open(os.path.join(out_dir, "dev_v3.json")))["calib"]["units"])
    st = strata_v3(reg, units, nodes, scope, calib)
    with open(f, "w") as fh:
        fh.writelines(json.dumps(r, sort_keys=True) + "\n" for r in st)
    return dict(collections.Counter(f"{x['split']}/{x['stratum']}" for x in st)), rehash(out_dir)


def rewrite_dev_v3(reg_path, out_dir, reason):
    """dev_v3.json written again, once, with `method` as five leave-one-method-out folds: every entry other than the
    method ones must come out identical; the old and new hash and the reason go to splits/CHANGES.md."""
    f = os.path.join(out_dir, "dev_v3.json")
    old_raw = open(f, "rb").read()
    old, reg = json.loads(old_raw), json.load(open(reg_path))
    new = dev_splits_v3(reg, [json.loads(l) for l in open(os.path.join(out_dir, "units.jsonl"))])
    same = lambda k: k != "method" and not k.startswith("method-")
    assert {k: v for k, v in old.items() if same(k)} == {k: v for k, v in new.items() if same(k)}, "an entry other than method changed"
    with open(f, "w") as fh:
        json.dump(new, fh, indent=1, sort_keys=True)
    h_old, h_new = hashlib.sha256(old_raw).hexdigest(), hashlib.sha256(open(f, "rb").read()).hexdigest()
    with open(os.path.join(out_dir, "CHANGES.md"), "a") as fh:
        fh.write(f"\n## dev_v3.json rewritten ({reason})\n\nold sha256 {h_old}\nnew sha256 {h_new}\n"
                 + "".join(f"- {k}: {len(v['score_units'])} score units, held out {v['held_out_steps']}\n"
                           for k, v in sorted(new.items()) if k.startswith("method-")))
    return {k: len(v["score_units"]) for k, v in new.items() if k.startswith("method")}, rehash(out_dir)


def write_dev_v3(reg_path, out_dir):
    """splits/dev_v3.json and strata_v3.jsonl for the v3 registry, hashed in SHA256.aux; written once, when the
    visible registry is final (the fixed v2 files stay as they are)."""
    for n in ("dev_v3.json", "strata_v3.jsonl"):
        if os.path.exists(os.path.join(out_dir, n)):
            raise SystemExit(f"{out_dir}/{n} exists and is fixed")
    reg = json.load(open(reg_path))
    units = [json.loads(l) for l in open(os.path.join(out_dir, "units.jsonl"))]
    nodes = [json.loads(l) for l in open(os.path.join(out_dir, "nodes.jsonl"))]
    with open(os.path.join(out_dir, "strata_v3.jsonl"), "w") as f:
        f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in strata_v3(reg, units, nodes))
    dev = dev_splits_v3(reg, units)
    with open(os.path.join(out_dir, "dev_v3.json"), "w") as f:
        json.dump(dev, f, indent=1, sort_keys=True)
    return dev, rehash(out_dir)


AUX = ("strata.jsonl", "dev.json", "strata_v3.jsonl", "dev_v3.json", "exposed.jsonl", "clusters.json",
       "../eval_plan.md", "small_v3_views.json", "units_new_programs.jsonl", "strata_v3_stage1.jsonl",
       "units_order.jsonl", "nodes_order.jsonl")


def rehash(out_dir):
    """SHA256.aux from the files as they are."""
    digest = {n: hashlib.sha256(open(os.path.join(out_dir, n), "rb").read()).hexdigest() for n in AUX if os.path.exists(os.path.join(out_dir, n))}
    with open(os.path.join(out_dir, "SHA256.aux"), "w") as f:
        f.writelines(f"{v}  {k}\n" for k, v in digest.items())
    return digest


def write_aux(reg_path, out_dir):
    """strata.jsonl and dev.json, with their own hashes in SHA256.aux (splits/SHA256 is unchanged).
    Written once (11-22, the 195 parents of v2) and fixed since: the v3 dev splits go into their own files."""
    if os.path.exists(os.path.join(out_dir, "dev.json")):
        raise SystemExit(f"{out_dir}/dev.json exists and is fixed; `rehash` only recomputes SHA256.aux")
    reg = json.load(open(reg_path))
    units = [json.loads(l) for l in open(os.path.join(out_dir, "units.jsonl"))]
    st = strata(reg, units)
    with open(os.path.join(out_dir, "strata.jsonl"), "w") as f:
        f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in st)
    with open(os.path.join(out_dir, "dev.json"), "w") as f:
        json.dump(dev_splits(reg, units, st), f, indent=1, sort_keys=True)
    return st, rehash(out_dir)


if __name__ == "__main__" and sys.argv[1] == "dev-v3":  # python -m wm.splits dev-v3 plan/parents.json splits [--dry OUT]
    if "--dry" in sys.argv:  # a preview into another directory, never the fixed one
        import shutil
        d = sys.argv[sys.argv.index("--dry") + 1]
        os.makedirs(d, exist_ok=True)
        for f in ("units.jsonl", "nodes.jsonl"):
            shutil.copy(os.path.join(sys.argv[3], f), d)
        dev, digest = write_dev_v3(sys.argv[2], d)
    else:
        dev, digest = write_dev_v3(sys.argv[2], sys.argv[3])
    print(json.dumps({k: {"score_units": len(v.get("score_units", v.get("units", []))), "train_parents": len(v.get("train_parents", []))}
                      for k, v in dev.items()}, indent=1))
elif __name__ == "__main__" and sys.argv[1] == "dev-v3-rewrite":  # python -m wm.splits dev-v3-rewrite plan/parents.json splits REASON
    print(json.dumps(rewrite_dev_v3(sys.argv[2], sys.argv[3], sys.argv[4]), indent=1))
elif __name__ == "__main__" and sys.argv[1] == "small-v3":  # python -m wm.splits small-v3 plan/parents.json splits
    print(json.dumps(write_small_v3(sys.argv[2], sys.argv[3]), indent=1))
elif __name__ == "__main__" and sys.argv[1] == "new-programs":  # python -m wm.splits new-programs plan/parents.json splits
    print(json.dumps(write_new_programs(sys.argv[2], sys.argv[3]), indent=1))
elif __name__ == "__main__" and sys.argv[1] == "strata-stage1":  # python -m wm.splits strata-stage1 plan/parents.json splits
    print(json.dumps(write_strata_stage1(sys.argv[2], sys.argv[3]), indent=1))
elif __name__ == "__main__" and sys.argv[1] == "order":  # python -m wm.splits order plan/parents.json splits
    print(json.dumps(write_order(sys.argv[2], sys.argv[3]), indent=1))
elif __name__ == "__main__" and sys.argv[1] == "rehash":
    print(json.dumps(rehash(sys.argv[2]), indent=1))
elif __name__ == "__main__" and sys.argv[1] == "aux":
    st, digest = write_aux(sys.argv[2], sys.argv[3])
    dev = json.load(open(os.path.join(sys.argv[3], "dev.json")))
    by = {}
    for x in st:
        by[f"{x['split']}/{x['stratum']}"] = by.get(f"{x['split']}/{x['stratum']}", 0) + 1
    print(json.dumps({"strata": by, "dev": {k: len(v.get("score_units", v.get("units", []))) for k, v in dev.items()},
                      "sha256": digest}))
elif __name__ == "__main__":
    units, nodes, digest = write(sys.argv[1], sys.argv[2])
    by = {}
    for u in units:
        by[u["split"]] = by.get(u["split"], 0) + 1
    assert len({u["unit"] for u in units}) == len(units), "duplicate units"
    try:
        load(sys.argv[2], "test_A")
        raise AssertionError("a sealed split was readable")
    except PermissionError:
        pass
    print(json.dumps({"units": len(units), "nodes": len(nodes), "visible_nodes": sum(n["visible"] for n in nodes),
                      "by_split": by, "sha256": digest}))
