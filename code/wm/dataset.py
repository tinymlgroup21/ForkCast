"""Assemble labelled nodes into predictor rows.

  [LLMWM_NODES=nodes_v2] python -m wm.dataset build OUT.jsonl   # visible nodes only (train / val programs pass through them)
  python -m wm.dataset build OUT.jsonl --unseal [--scope plan/small_v3.txt]   # + the stage's test units; LLMWM_UNSEAL=1
  LLMWM_STAGE1=rehearse python -m wm.dataset build OUT.jsonl --synthetic [--scope ...]   #, the rehearsal
  python -m wm.dataset selfcheck   # build --unseal / --synthetic on a synthetic registry and node tree (a temporary dir)

--unseal: every visible row, and the test units of the stage's parents (--scope, default stage 1's
plan/small_v3.txt) of every test split, test_G included; each split read is logged first (wm.splits.load). A
test_G row on a replicate parent also gets d_replicate, the d of its replicate (test_G's own
ceiling, section 5).
--synthetic: the same rows, the test units' labels made up (`synthetic`) instead of read; nothing is
unsealed or logged. With LLMWM_STAGE1=rehearse, and with LLMWM_STAGE1=dry (twenty-third pass), no process opens a
file of a sealed node (`rehearsal_guard`).

One row per labelled node: parent, program, depth, the root's and the previous node's state, and effects
  d_root[split] = NLL(node) - NLL(root)        d_step[split] = NLL(node) - NLL(previous node)
each with a paired standard error from the per-token NLL files (row means, 256 rows of 2048 tokens).
"""
import json
import os
import sys

import numpy as np

REPO = "."
DATA = os.environ.get("LLMWM_DATA", "llmwm-data")
NODES = os.path.join(DATA, os.environ.get("LLMWM_NODES", "nodes"))  # v1 = nodes (read-only), v2 = nodes_v2
SPLITS = ("heldout_fwe", "heldout_c4", "wikitext_val", "heldout_wiki26")  # heldout_wiki26 from v2 on
# Stage-1 scoring: LLMWM_STAGE1=1 adds one view per test split to
# wm.dataset.views, from the rows of an unsealed build: the val view's training and calib rows, the split's test units on
# the small-model parents as score rows (exposed units out). LLMWM_STAGE1=dry: val units stand in for the test
# splits (dry-test_A: on training parents, dry-test_B: whole-val parents), to run the code without any test label.
# LLMWM_STAGE1=rehearse: as 1, on a row file whose test units carry synthetic labels (build --synthetic).
STAGE1 = os.environ.get("LLMWM_STAGE1")
UNIT_FILES = ("units.jsonl", "units_new_programs.jsonl")  # test_G, the designed unseen programs, has a file of its own


def registry(repo=REPO):
    """Every registered unit, from both registry files (wm.sched.Plan reads the same two)."""
    return [json.loads(l) for f in UNIT_FILES if os.path.exists(os.path.join(repo, "splits", f))
            for l in open(os.path.join(repo, "splits", f))]


def usable(r):
    """A row the analyses may read: a visible row, or in stage-1 mode any row (sealed rows are then only ever score rows
    of the test views; wm.dataset.views keeps them out of every training and calib set)."""
    return r["visible"] or STAGE1 in ("1", "rehearse")


def rehearsal_guard(repo=REPO, nodes=os.path.join(DATA, "nodes_v3")):
    """in the rehearsal (and the dry run) no process opens a file of a sealed node, whose labels there are synthetic: an
    audit hook raising PermissionError on any open under the dir of a node that splits/nodes.jsonl does not list as
    visible (test_G's new nodes and the replicates of sealed nodes included); roots and visible nodes stay readable."""
    vis = {x["node"]: x["visible"] for x in map(json.loads, open(os.path.join(repo, "splits", "nodes.jsonl")))}
    bases = tuple({os.path.abspath(nodes) + os.sep, os.path.realpath(nodes) + os.sep})

    def hook(event, args):
        if event == "open" and args and isinstance(args[0], (str, bytes)):
            f = os.path.abspath(os.fsdecode(args[0]))
            for b in bases:
                n = f[len(b):].split(os.sep) if f.startswith(b) else []  # [parent, node, file]
                if len(n) > 2 and n[1] != "root" and not vis.get(n[1][:-1] if n[1].endswith("r") else n[1]):
                    raise PermissionError(f"rehearsal (#54 part C): {f} belongs to a sealed node")
    sys.addaudithook(hook)


if STAGE1 in ("rehearse", "dry"):  # the dry run promises that nothing sealed is read, too
    rehearsal_guard()


def _rows_nll(d, split):
    f = os.path.join(d, f"nll_{split}.npy")
    return np.load(f).mean(axis=1) if os.path.exists(f) else None  # per-row mean NLL


def prefix_rebuilt(pid, path, nodes=NODES):
    """kinds of the rebuilt prefixes a node starts from ("compress": resave.json, "train": resave_node.json): a
    prefix computed again (wm.sched resave) before the next node of the path was computed, so that node and every node
    after it descend from the rebuilt checkpoint. Metadata only (file times), no label is read.
    ponytail: one resave per prefix so far (the marker keeps the first resave's time)."""
    kinds = set()
    for a, b in zip(path, path[1:]):
        nb = os.path.join(nodes, pid, b, "node.json")
        for f, kind in (("resave.json", "compress"), ("resave_node.json", "train")):
            fa = os.path.join(nodes, pid, a, f)
            if os.path.exists(fa) and os.path.exists(nb) and os.path.getmtime(nb) > os.path.getmtime(fa):
                kinds.add(kind)
    return sorted(kinds)


def paired(a_dir, b_dir, split):
    """Mean and paired SE of NLL(a) - NLL(b) over rows of one split."""
    a, b = _rows_nll(a_dir, split), _rows_nll(b_dir, split)
    if a is None or b is None:
        return None
    diff = a - b
    return {"d": float(diff.mean()), "se": float(diff.std(ddof=1) / np.sqrt(len(diff)))}


def test_g_replicas(units, keep, nodes, repo=REPO):
    """(twenty-third pass), section 5: the pairs of test_G's own ceiling. {unit: replicate} for the test_G units
    keep(u) on the replicate parents (wm.sched.replicate_parents, the v3 rule; wm.noise.replicate_pair's rule):
    - the replicate's node dir, when the unit has a replicate node (id + "r");
    - "self", when its program is data-free and there is no copy (it repeats bit for bit).
    Other units are left out. Metadata only: no label is read here."""
    from . import sched
    assert os.path.basename(sched.NODES) == "nodes_v3", "test_G's replicates follow the v3 rule: LLMWM_NODES=nodes_v3"
    reg = {p["id"]: p for p in json.load(open(os.path.join(repo, "plan", "parents.json")))}
    rep, out = sched.replicate_parents(reg), {}
    for u in units:
        if u["split"] == "test_G" and u["parent"] in rep and keep(u):
            d = os.path.join(nodes, u["parent"], u["unit"] + "r")
            if os.path.isdir(d):
                out[u["unit"]] = d
            elif all(map(sched.data_free, u["program"])):
                out[u["unit"]] = "self"
    return out


def build(out, unseal=False, scope=None, repo=REPO, nodes=NODES):
    """The rows of every labelled visible node; with unseal also those of the test units on the stage's
    parents (scope: a file of parent ids, default stage 1's plan/small_v3.txt), every test split among them logged by
    wm.splits.load before any label is read. Other sealed nodes (internal ones, other stages' parents) are not written."""
    units, opened = registry(repo), set()
    if unseal:
        from .splits import load
        stage = set(open(scope or os.path.join(repo, "plan", "small_v3.txt")).read().split())
        opened = {u["unit"] for u in units if u["split"].startswith("test") and u["parent"] in stage}
        for s in sorted({u["split"] for u in units if u["unit"] in opened}):
            load(os.path.join(repo, "splits"), s, unseal=True)  # raises unless LLMWM_UNSEAL=1; logs the split
    visible = {}
    with open(os.path.join(repo, "splits", "nodes.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            visible[r["node"]] = r["visible"]
    path_of, prog_of = {}, {}
    for u in units:
        for i, n in enumerate(u["path"]):
            path_of[n] = (u["parent"], u["path"][:i + 1])
            prog_of[n] = u["program"][:i + 1]
    n_rows, n_skip, n_null, n_sealed = 0, 0, 0, {}
    # batch 9b: a parent's masked label sets (MiniCPM5: heldout_wiki26, no stated data cutoff) are left out of its rows
    masked = {p["id"]: set(p.get("masked_sets") or ()) for p in json.load(open(os.path.join(repo, "plan", "parents.json")))}
    split_of = {u["unit"]: u["split"] for u in units}
    reps = test_g_replicas(units, lambda u: u["unit"] in opened, nodes, repo) if opened else {}  # test_G's ceiling (section 5)
    n_rep = 0
    with open(out, "w") as fo:
        for n, (pid, path) in path_of.items():
            if not (visible.get(n) or n in opened):
                continue
            nd, root = os.path.join(nodes, pid, n), os.path.join(nodes, pid, "root")
            lab_f = os.path.join(nd, "labels.json")
            if not (os.path.exists(lab_f) and os.path.exists(os.path.join(root, "labels.json"))):
                n_skip += 1
                continue
            lab, rlab = json.load(open(lab_f)), json.load(open(os.path.join(root, "labels.json")))
            prev = os.path.join(nodes, pid, path[-2]) if len(path) > 1 else root
            # nothing computed from a sealed node in a visible row (since the previous node can be a sealed
            # test endpoint on a train path: d_root - d_step would be its label); unsealed, a test unit opened here may be
            prev_ok = len(path) == 1 or bool(visible.get(path[-2])) or path[-2] in opened
            n_null += not prev_ok
            plab = json.load(open(os.path.join(prev, "labels.json"))) if prev_ok and os.path.exists(os.path.join(prev, "labels.json")) else None
            row = {"node": n, "parent": pid, "program": prog_of[n], "depth": len(path), "visible": bool(visible.get(n)),
                   "root_state": rlab.get("state"), "root_model": rlab.get("model"), "root_downstream": rlab.get("downstream"),
                   "prev_state": (plab or {}).get("state"), "state": lab.get("state"),
                   "nll": {s: v["mean"] for s, v in lab["nll"].items() if s not in masked.get(pid, ())},
                   "d_root": {s: (None if s in masked.get(pid, ()) else paired(nd, root, s)) for s in SPLITS},
                   "d_step": {s: (None if s in masked.get(pid, ()) else paired(nd, prev, s)) for s in SPLITS} if prev_ok else None,
                   "downstream": lab.get("downstream"), "gpu_seconds": lab.get("gpu_seconds"),
                   "prefix_rebuilt": prefix_rebuilt(pid, path, nodes)}
            if n in reps:  # the d of the unit's replicate, for test_G's own ceiling; read in the logged split
                rd = reps[n]
                row["d_replicate"] = row["d_root"] if rd == "self" else {
                    s: (None if s in masked.get(pid, ()) else paired(rd, root, s)) for s in SPLITS}
                n_rep += 1
            fo.write(json.dumps(row) + "\n")
            n_rows += 1
            if not row["visible"]:
                n_sealed[split_of[n]] = n_sealed.get(split_of[n], 0) + 1
    print(json.dumps({"rows": n_rows, "nodes_without_labels_yet": n_skip, "unsealed": unseal, "sealed_rows": n_sealed,
                      "rows_after_a_sealed_node": n_null, "test_G_rows_with_a_replicate": n_rep}))  # their d_step / prev_state are null


def views(rows, version="v1"):
    """name -> (train rows, score rows, calib rows) for val (a check) and every dev split of splits/dev.json.
    rows: visible labelled rows of `build`. Training rows never include val endpoints, calib units or the
    split's own score units; a split's calib rows are calib units on its training parents, minus its score units.
    v1: programs with cpt are left out everywhere, since v1 cpt is ft r = 0.1 under another name."""
    units = {u["unit"]: u for u in registry()}  # test_G becomes a stage-1 test view like the other test splits
    sealed = [r for r in rows if not r["visible"]]
    rows = [r for r in rows if r["visible"]]  # everything below uses visible rows only; sealed rows: the test views
    v3 = version in ("v3", "small")  # the v3 dev splits and strata; v1 / v2 keep the fixed files of 11-22
    sp = os.environ.get("LLMWM_SPLITS_V3", os.path.join(REPO, "splits")) if v3 else os.path.join(REPO, "splits")  # preview dir
    dev = json.load(open(os.path.join(sp, "dev_v3.json" if v3 else "dev.json")))
    if version == "small":  # the small-model views on visible data (splits/small_v3_views.json), v3 calib
        dev = {"calib": dev["calib"], **{k: v for k, v in json.load(open(os.path.join(sp, "small_v3_views.json"))).items() if k != "rule"}}
    stratum = {x["unit"]: x["stratum"] for x in map(json.loads, open(os.path.join(sp, "strata_v3.jsonl" if v3 else "strata.jsonl")))}
    calib = set(dev["calib"]["units"])
    if version == "v1":
        rows = [r for r in rows if not any(a.get("kind") == "cpt" for a in r["program"])]
    has_train = {u["parent"] for u in units.values() if u["split"] == "train"}
    for r in rows:  # an internal node trains only on a parent with a train unit (not on whole-val parents)
        r["split"] = units[r["node"]]["split"] if r["node"] in units else "train" if r["parent"] in has_train else "internal"
        r["stratum"] = stratum.get(r["node"])
    base = [r for r in rows if r["split"] == "train" and r["node"] not in calib]
    out = {"val": (base, [r for r in rows if r["split"] == "val" and r["node"] in units],
                   [r for r in rows if r["node"] in calib])}
    pk = lambda r: json.dumps(r["program"], sort_keys=True)
    for name, v in dev.items():
        if name == "calib":
            continue
        # held_out_steps (settings-* and method) and held_out_programs (programs-k): a row with such a step or
        # program, unit or internal node, is neither a training nor a calib row of the split
        score, tp, held = set(v["score_units"]), set(v["train_parents"]), v.get("held_out_steps", [])
        hp = set(v.get("held_out_programs", []))
        keep = lambda r: r["parent"] in tp and r["node"] not in score and not has_step(r["program"], held) and pk(r) not in hp
        out[name] = ([r for r in base if keep(r)], [r for r in rows if r["node"] in score],
                     [r for r in rows if r["node"] in calib and keep(r)])
    if STAGE1:
        assert v3 and (STAGE1 == "dry") == (not sealed), "stage 1: v3 rows, unsealed (LLMWM_STAGE1=1) or visible only (dry)"
        tr, vs, ca = out["val"]
        st1 = {x["unit"]: x["stratum"] for x in map(json.loads, open(os.path.join(sp, "strata_v3_stage1.jsonl")))}
        if STAGE1 == "dry":
            tests = {"dry-test_A": [dict(r, stratum=st1.get(r["node"])) for r in vs if r["parent"] in has_train],
                     "dry-test_B": [r for r in vs if r["parent"] not in has_train]}
        else:
            scope = set(open(os.path.join(REPO, "plan", "small_v3.txt")).read().split())  # stage 1
            exposed = {json.loads(l)["unit"] for l in open(os.path.join(REPO, "splits", "exposed.jsonl"))}
            tests = {}
            for r in sealed:
                u = units.get(r["node"])
                if u and u["split"].startswith("test") and r["parent"] in scope and r["node"] not in exposed:
                    r["split"], r["stratum"] = u["split"], st1.get(r["node"])  # stage 1's strata
                    tests.setdefault(u["split"], []).append(r)
        for name in sorted(tests):
            out[name] = (tr, tests[name], ca)
    for name, (tr, sc, ca) in out.items():  # / self-checks
        v = dev.get(name, {})
        assert all(r["parent"] in has_train for r in tr), f"{name}: a training row on a parent without a train unit"
        assert all(r["visible"] for r in tr + ca), f"{name}: a sealed row in a training or calib set"
        assert not any(has_step(r["program"], v.get("held_out_steps", [])) for r in tr + ca), f"{name}: held-out step"
        if "held_out_programs" in v:
            assert not {pk(r) for r in tr + ca} & {pk(r) for r in sc}, f"{name}: a training or calib row has a held-out program"
        assert not {r["node"] for r in tr + ca} & {r["node"] for r in sc}, f"{name}: a scored node in training (#50)"
    return {k: v for k, v in out.items() if k != "val"} if version == "small" else out


def has_step(program, specs):
    """Any step of the program matches a spec (a partial action: {"method": "magnitude"}, {"bits": 6}, ...)."""
    return any(all(a.get(k) == x for k, x in s.items()) for a in program for s in specs)


def _z(*key):
    """A standard normal draw fixed by the key (sha256), for the synthetic labels."""
    import hashlib
    h = hashlib.sha256("|".join(map(str, key)).encode()).digest()
    u1, u2 = (int.from_bytes(h[i:i + 8], "big") / 2 ** 64 for i in (0, 8))
    return float(np.sqrt(-2 * np.log(1 - u1)) * np.cos(2 * np.pi * u2))


def synthetic(out, scope=None, repo=REPO, nodes=NODES):
    """the rehearsal: the rows of `build --unseal` without reading any sealed label. The visible rows as
    the visible build writes them; then per test unit of the stage's parents a row of the same format whose labels are
    made up from the visible rows: per NLL set, the mean d of the visible rows with the same program (else the same
    steps' kinds, else the same last step, else all), times a parent factor exp(0.3 z), plus 10% of it times z and
    0.005 z (z: standard normal draws fixed by sha256 of the parent / node and set), so ranks within a parent are
    not the program means' alone; downstream accuracies the root's minus 0.05 d(C4) and 0.003 z. Only the root's
    labels (an input) are read for these rows; their state, previous state and d_step are null (no stage-1 model
    reads them). A test_G unit on a replicate parent gets a made-up d_replicate: d plus 2% of it times z plus 0.002 z,
    or d itself on a data-free path (twenty-third pass). Each row has "synthetic": true. Deterministic: two builds
    of the same tree are identical."""
    build(out, repo=repo, nodes=nodes)
    keys = (lambda p: json.dumps(p, sort_keys=True), lambda p: json.dumps([(a["op"], a.get("method") or a.get("kind")) for a in p]),
            lambda p: json.dumps([p[-1]["op"], p[-1].get("method") or p[-1].get("kind")]), lambda p: 0)
    acc = [{} for _ in keys]  # per key level: (key, set) -> [sum, n]
    for r in map(json.loads, open(out)):
        for s, x in r["d_root"].items():
            if x and x.get("d") is not None:
                for lv, f in zip(acc, keys):
                    a = lv.setdefault((f(r["program"]), s), [0.0, 0])
                    a[0] += x["d"]
                    a[1] += 1
    stage = set(open(scope or os.path.join(repo, "plan", "small_v3.txt")).read().split())
    masked = {p["id"]: set(p.get("masked_sets") or ()) for p in json.load(open(os.path.join(repo, "plan", "parents.json")))}
    reps = test_g_replicas(registry(repo), lambda u: u["parent"] in stage, nodes, repo)  # existence only (stat, no open)
    root, n_rows = {}, 0
    with open(out, "a") as fo:
        for u in sorted(registry(repo), key=lambda u: u["unit"]):
            pid = u["parent"]
            if not (u["split"].startswith("test") and pid in stage):
                continue
            if pid not in root:
                f = os.path.join(nodes, pid, "root", "labels.json")
                root[pid] = json.load(open(f)) if os.path.exists(f) else None
            rl = root[pid]
            if rl is None:
                continue
            d = {}
            for s in SPLITS:
                m = next((a[0] / a[1] for lv, f in zip(acc, keys) if (a := lv.get((f(u["program"]), s)))), None)
                if s in masked.get(pid, ()) or m is None or s not in rl.get("nll", {}):
                    d[s] = None
                    continue
                v = m * float(np.exp(0.3 * _z("parent", pid, s))) + 0.1 * abs(m) * _z(u["unit"], s) + 0.005 * _z(u["unit"], s, 2)
                d[s] = {"d": v, "se": 0.003}
            dc4 = (d.get("heldout_c4") or {}).get("d", 0.0)
            ds = {t: ({k: (x - 0.05 * dc4 + 0.003 * _z(u["unit"], t)) if k in ("acc", "acc_norm") else x
                       for k, x in v.items() if k != "subtasks"} if isinstance(v, dict) and not t.startswith("_") else v)
                  for t, v in (rl.get("downstream") or {}).items()} if rl.get("downstream") else None
            row = {"node": u["unit"], "parent": pid, "program": u["program"], "depth": len(u["path"]), "visible": False,
                   "root_state": rl.get("state"), "root_model": rl.get("model"), "root_downstream": rl.get("downstream"),
                   "prev_state": None, "state": None,
                   "nll": {s: rl["nll"][s]["mean"] + x["d"] for s, x in d.items() if x},
                   "d_root": d, "d_step": None, "downstream": ds, "gpu_seconds": None, "prefix_rebuilt": [], "synthetic": True}
            if u["unit"] in reps:  # a made-up replicate for test_G's own ceiling (a data-free path: itself)
                row["d_replicate"] = d if reps[u["unit"]] == "self" else {
                    s: (None if x is None else {"d": x["d"] + 0.02 * abs(x["d"]) * _z(u["unit"], s, "rep") + 0.002 * _z(u["unit"], s, "rep2"),
                                                "se": 0.003}) for s, x in d.items()}
            fo.write(json.dumps(row) + "\n")
            n_rows += 1
    print(json.dumps({"synthetic_rows": n_rows, "parents_without_root_labels": sorted(p for p, x in root.items() if x is None)}))


def compare(*dirs):
    """two runs give identical files. For each pair of directories (run 1, run 2): the files only in one,
    and those whose bytes differ (sha256), with the top-level keys that differ for a JSON file and the number of
    differing lines for another text file."""
    import hashlib
    out = {}
    for d1, d2 in zip(dirs[::2], dirs[1::2]):
        ls = lambda d: {os.path.relpath(os.path.join(r, f), d) for r, _, fs in os.walk(d) for f in fs}
        f1, f2 = ls(d1), ls(d2)
        sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
        diff = sorted(f for f in f1 & f2 if sha(os.path.join(d1, f)) != sha(os.path.join(d2, f)))
        why = {}
        for f in diff[:50]:
            a, b = (os.path.join(d, f) for d in (d1, d2))
            try:
                x, y = json.load(open(a)), json.load(open(b))
                why[f] = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))[:10] if isinstance(x, dict) and isinstance(y, dict) else "differs"
            except (ValueError, UnicodeDecodeError):
                try:
                    why[f] = f"{sum(p != q for p, q in zip(open(a), open(b)))} lines differ"
                except UnicodeDecodeError:
                    why[f] = "binary"
        out[f"{d1} | {d2}"] = {"files": len(f1 | f2), "identical": len(f1 & f2) - len(diff), "only_in_1": sorted(f1 - f2)[:20],
                               "only_in_2": sorted(f2 - f1)[:20], "differ": len(diff), "how": why}
    print(json.dumps(out, indent=1))
    return out


def selfcheck():
    """on a synthetic registry and node tree in a temporary directory (nothing real is read or logged):
    --unseal writes the visible rows and the test units of the scope's parents (test_G from its own file included),
    no internal sealed node and no other parent's unit, logs each split read once, and refuses without LLMWM_UNSEAL=1."""
    import tempfile
    os.environ["LLMWM_NODES"] = "nodes_v3"  # the replicate rule of test_G's ceiling (wm.sched is imported after this)
    w5, q4 = {"op": "prune", "method": "wanda", "sparsity": 0.5}, {"op": "quant", "method": "gptq", "bits": 4}
    ft = {"op": "train", "kind": "ft", "r": 0.1, "budget": 1}
    units = [("A", ["a1"], [w5], "train"), ("A", ["a2"], [q4], "val"), ("A", ["a3", "a4"], [ft, q4], "test_A"),  # a3 internal
             ("A", ["a5"], [{"op": "quant", "method": "awq", "bits": 4}], "test_F"), ("B", ["b1"], [q4], "test_D")]
    test_g = [("A", ["a1", "g2"], [w5, q4], "test_G")]  # g2: a new node, in no nodes.jsonl
    vis = {"a1": True, "a2": True, "a3": False, "a4": False, "a5": False, "b1": False}
    with tempfile.TemporaryDirectory() as t:
        for d in ("splits", "plan"):
            os.makedirs(os.path.join(t, d))
        for f, us in (("units.jsonl", units), ("units_new_programs.jsonl", test_g)):
            with open(os.path.join(t, "splits", f), "w") as fh:
                fh.writelines(json.dumps({"parent": p, "path": pa, "program": pr, "split": s, "unit": pa[-1]}) + "\n" for p, pa, pr, s in us)
        with open(os.path.join(t, "splits", "nodes.jsonl"), "w") as fh:
            fh.writelines(json.dumps({"node": n, "parent": n[0].upper(), "visible": v}) + "\n" for n, v in vis.items())
        json.dump([{"id": "A", "family": "pythia", "seed": 1, "params": 7e7}, {"id": "B", "family": "x", "seed": 0, "params": 1e8}],
                  open(os.path.join(t, "plan", "parents.json"), "w"))  # A: a replicate parent of the v3 rule
        open(os.path.join(t, "plan", "small_v3.txt"), "w").write("A\n")
        for i, (p, n) in enumerate([("A", "root"), ("B", "root")] + [(n[0].upper(), n) for n in vis] + [("A", "g2"), ("A", "g2r")]):
            d = os.path.join(t, "nodes", p, n)
            os.makedirs(d)
            for s in SPLITS:
                np.save(os.path.join(d, f"nll_{s}.npy"), np.full((4, 8), 2.0 + 0.01 * i, np.float32))
            json.dump({"nll": {s: {"mean": 2.0 + 0.01 * i} for s in SPLITS}, "state": {"probe": i}}, open(os.path.join(d, "labels.json"), "w"))
        out, log = os.path.join(t, "rows.jsonl"), os.path.join(t, "splits", "unseal_log.txt")
        build(out, repo=t, nodes=os.path.join(t, "nodes"))
        assert [r["node"] for r in map(json.loads, open(out))] == ["a1", "a2"] and not os.path.exists(log)
        os.remove(out)
        old = os.environ.pop("LLMWM_UNSEAL", None)
        try:
            build(out, unseal=True, repo=t, nodes=os.path.join(t, "nodes"))
            raise AssertionError("unsealed without LLMWM_UNSEAL=1")
        except PermissionError:
            assert not os.path.exists(out) and not os.path.exists(log)
        os.environ["LLMWM_UNSEAL"] = "1"
        try:
            build(out, unseal=True, repo=t, nodes=os.path.join(t, "nodes"))
        finally:
            os.environ.pop("LLMWM_UNSEAL") if old is None else os.environ.update(LLMWM_UNSEAL=old)
        rows = {r["node"]: r for r in map(json.loads, open(out))}
        assert sorted(rows) == ["a1", "a2", "a4", "a5", "g2"], sorted(rows)  # not a3 (internal), not b1 (other stage)
        assert rows["a4"]["d_step"] is None and rows["g2"]["d_step"] is not None  # a4's previous node a3 stays sealed
        # test_G's own ceiling: g2 on the replicate parent A has its replicate g2r; no other split does
        assert rows["g2"]["d_replicate"]["heldout_c4"]["d"] != rows["g2"]["d_root"]["heldout_c4"]["d"], rows["g2"]
        assert not any("d_replicate" in rows[n] for n in ("a1", "a2", "a4", "a5"))
        logged = [l.split()[1] for l in open(log)]
        assert logged == ["test_A", "test_F", "test_G"], logged  # each split read, once (not test_D: another stage's parent)
        # --synthetic gives the same rows without opening a sealed node's file (the guard raises if it does)
        syn, n_log = os.path.join(t, "syn.jsonl"), len(logged)
        guard = []
        sys.addaudithook(lambda e, a: guard.append(os.fsdecode(a[0])) if e == "open" and a and isinstance(a[0], (str, bytes)) else None)
        for k in range(2):
            synthetic(syn + str(k), repo=t, nodes=os.path.join(t, "nodes"))
        sealed_dirs = [os.path.join(t, "nodes", p, n) + os.sep for p, n in (("A", "a3"), ("A", "a4"), ("A", "a5"), ("A", "g2"),
                                                                          ("A", "g2r"), ("B", "b1"))]
        assert not [f for f in guard if f.startswith(tuple(sealed_dirs))], "a sealed node's file was opened"
        assert open(syn + "0").read() == open(syn + "1").read() and len(list(open(log))) == n_log  # deterministic, no unseal
        srows = {r["node"]: r for r in map(json.loads, open(syn + "0"))}
        assert sorted(srows) == sorted(rows) and all(srows[n]["synthetic"] for n in ("a4", "a5", "g2"))
        assert "d_replicate" in srows["g2"] and "d_replicate" not in srows["a4"]  # made up for test_G only
        assert srows["a4"]["d_root"]["heldout_c4"]["d"] != rows["a4"]["d_root"]["heldout_c4"]["d"]  # made up, not read
        rehearsal_guard(t, os.path.join(t, "nodes"))  # LLMWM_STAGE1=rehearse installs it in every process at import
        for p, n, ok in (("A", "a1", True), ("B", "root", True), ("A", "a4", False), ("A", "g2", False)):
            try:
                open(os.path.join(t, "nodes", p, n, "labels.json")).close()
                assert ok, f"the guard let {n} be opened"
            except PermissionError:
                assert not ok, n
    print("dataset self-check passed")


if __name__ == "__main__":
    if sys.argv[1] == "selfcheck":
        selfcheck()
    elif sys.argv[1] == "compare":
        compare(*sys.argv[2:])
    else:
        sc = sys.argv[sys.argv.index("--scope") + 1] if "--scope" in sys.argv else None
        synthetic(sys.argv[2], scope=sc) if "--synthetic" in sys.argv else build(sys.argv[2], unseal="--unseal" in sys.argv, scope=sc)
