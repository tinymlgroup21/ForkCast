"""Action menu, program grammar and per-parent program sets.

A program is a tuple of actions matching  [C] [R] [P] [R] [Q]  with 1 <= length <= 4:
continued pretraining (C) only first, at most one prune (P), quantization (Q) only last, and no two
training actions next to each other (C > R and R > R add a budget, not a new kind of program).
Sets are deterministic functions of the parent id, so re-running the planner reproduces them exactly.

  python -m wm.programs      # self-check
"""
import functools
import hashlib
import itertools
import json
import random

P = [{"op": "prune", "method": m, "sparsity": s} for m in ("wanda", "sparsegpt") for s in (0.3, 0.5, "2:4")]
Q = [{"op": "quant", "method": "rtn", "bits": b} for b in (4, 8)] + \
    [{"op": "quant", "method": "gptq", "bits": b, "act_order": True} for b in (4, 6, 8)]
Q_TEST = [{"op": "quant", "method": "gptq", "bits": b, "act_order": True} for b in (3, 5)]  # test-only settings
P_TEST = [{"op": "prune", "method": m, "sparsity": s} for m in ("wanda", "sparsegpt") for s in (0.4, 0.6)]  # test-only
P_MAG = [{"op": "prune", "method": "magnitude", "sparsity": s} for s in (0.3, 0.5, "2:4")]  # v3: magnitude_set
# three more unseen methods, test_F only, the same seven programs on every parent
Q_HQQ, Q_NF4 = {"op": "quant", "method": "hqq", "bits": 4}, {"op": "quant", "method": "nf4", "bits": 4}
P_RIA = [{"op": "prune", "method": "ria", "sparsity": s} for s in (0.5, "2:4")]
Q_AWQ = [{"op": "quant", "method": "awq", "bits": 4}]  # v3: awq_set
Q_AWQ_TEST = [{"op": "quant", "method": "awq", "bits": 3}]  # test-only, like GPTQ 3-bit (test_only_v3)
R = [{"op": "train", "kind": "lora", "rank": r, "budget": b} for r in (8, 16, 32) for b in (0.5, 1)] + \
    [{"op": "train", "kind": "ft", "r": r, "budget": b} for r in (0.1, 0.3) for b in (0.5, 1)]
C = [{"op": "train", "kind": "cpt", "budget": 1}]
C_TEST = [{"op": "train", "kind": "cpt", "budget": 2}]  # test-only budget, single-action programs only
R_CORE = [{"op": "train", "kind": "lora", "rank": 16, "budget": 0.5}, {"op": "train", "kind": "lora", "rank": 16, "budget": 1},
          {"op": "train", "kind": "ft", "r": 0.1, "budget": 1}]  # recovery settings enumerated in the dense tier


def key(a):
    return json.dumps(a, sort_keys=True)


def A(op, **kw):
    """Look up one action of the menu by its fields (keeps the anchor list readable)."""
    pool = {"P": P + P_TEST + P_MAG, "Q": Q + Q_TEST + Q_AWQ + Q_AWQ_TEST, "R": R, "C": C + C_TEST}[op]
    hits = [a for a in pool if all(a.get(k) == v for k, v in kw.items())]
    assert len(hits) == 1, (op, kw, hits)
    return hits[0]


ANCHORS = [
    (A("P", method="wanda", sparsity=0.5),),
    (A("P", method="sparsegpt", sparsity="2:4"),),
    (A("Q", method="rtn", bits=4),),
    (A("Q", method="gptq", bits=4),),
    (A("R", kind="lora", rank=16, budget=1),),
    (A("R", kind="ft", r=0.1, budget=1),),
    (A("C", budget=1),),
    (A("P", method="sparsegpt", sparsity=0.5), A("Q", method="gptq", bits=4)),
    (A("P", method="wanda", sparsity=0.5), A("R", kind="lora", rank=16, budget=1)),
    (A("R", kind="lora", rank=16, budget=1), A("Q", method="gptq", bits=4)),
    (A("C", budget=1), A("P", method="wanda", sparsity=0.5)),
    (A("P", method="sparsegpt", sparsity=0.5), A("R", kind="lora", rank=16, budget=1), A("Q", method="gptq", bits=4)),
]


def kind_of(a):
    if a["op"] == "prune":
        return "P"
    if a["op"] == "quant":
        return "Q"
    return "C" if a["kind"] == "cpt" else "R"


def valid(prog):
    ks = [kind_of(a) for a in prog]
    if not 1 <= len(ks) <= 4 or ks.count("P") > 1 or ks.count("Q") > 1 or ks.count("C") > 1:
        return False
    if "C" in ks and ks.index("C") != 0:
        return False
    if "Q" in ks and ks.index("Q") != len(ks) - 1:
        return False
    if any(a in C_TEST for a in prog) and len(prog) != 1:
        return False
    train = [k in ("C", "R") for k in ks]
    if any(x and y for x, y in zip(train, train[1:])):  # no two training actions next to each other
        return False
    return ks.count("R") <= 2  # with the rule above: at most one R on each side of P


@functools.lru_cache(maxsize=None)
def _all(max_len, test, menu):
    return tuple(_enumerate(max_len, [json.loads(a) for a in menu] if menu else P + Q + R + C + ((P_TEST + Q_TEST + C_TEST) if test else [])))


def all_programs(max_len=4, test=False, menu=None):
    """Every valid program over the menu (cached: the planner asks once per parent)."""
    return list(_all(max_len, test, tuple(map(key, menu)) if menu else None))


def _enumerate(max_len, menu):
    out = []
    for n in range(1, max_len + 1):
        for prog in itertools.product(menu, repeat=n):
            if valid(prog):
                out.append(prog)
    return out


def _rng(parent_id, tag):
    return random.Random(int(hashlib.sha1(f"{parent_id}/{tag}".encode()).hexdigest()[:16], 16))


def _stratified(pool, counts, rng, exclude):
    out, seen = [], {tuple(map(key, p)) for p in exclude}
    for n, k in counts.items():
        cand = [p for p in pool if len(p) == n and tuple(map(key, p)) not in seen]
        out.extend(rng.sample(cand, min(k, len(cand))))
    return out


def _is8(p):
    return any(a.get("bits") == 8 for a in p)


def one_8bit(progs, pool, rng, fixed=()):
    """parents >= 1B: drop every 8-bit program but GPTQ 8-bit alone, which every such parent gets; the freed
    places are refilled with 4-bit or pruned + quantized programs of the same length, so the count does not change."""
    g8 = (A("Q", method="gptq", bits=8),)
    kg = tuple(map(key, g8))
    keep = [p for p in progs if not _is8(p)]
    need = [len(p) for p in progs if _is8(p) and tuple(map(key, p)) != kg]
    if not any(tuple(map(key, p)) == kg for p in progs):
        if need:
            need.remove(min(need))  # g8 takes the place of the shortest dropped program
        else:
            ones = [p for p in keep if len(p) == 1] or keep
            keep.remove(ones[rng.randrange(len(ones))])  # g8 takes the place of one length-1 draw
    taken = {tuple(map(key, p)) for p in keep + list(fixed)} | {kg}
    ok = lambda p: not _is8(p) and tuple(map(key, p)) not in taken and (
        any(a.get("bits") == 4 for a in p) or {"prune", "quant"} <= {a["op"] for a in p})
    out = keep + [g8]
    for L in need:
        cand = [p for p in pool if len(p) == L and ok(p)] or [p for p in pool if ok(p)]
        pick = cand[rng.randrange(len(cand))]
        out.append(pick)
        taken.add(tuple(map(key, pick)))
    return out


def broad_set(parent_id, n_total=40, large=False):
    """12 anchors + stratified sample by length (lengths 1 / 2 / 3 / 4 = 8 / 10 / 7 / 3); large (>= 1B): one_8bit."""
    pool = all_programs()
    extra = _stratified(pool, {1: 8, 2: 10, 3: 7, 4: 3}, _rng(parent_id, "broad"), ANCHORS)
    if large:
        extra = one_8bit(extra, pool, _rng(parent_id, "one_8bit"), ANCHORS)
    progs = list(ANCHORS) + extra
    assert len(progs) == n_total, len(progs)
    return progs


def dense_set(parent_id, n_total=200, large=False):
    """Every length-1 program, every length-2 program whose recovery step is one of R_CORE,
    then a stratified sample of length 3 / 4 from the full pool; large (>= 1B): one_8bit."""
    pool = all_programs()
    core = {key(a) for a in R_CORE}
    short = [p for p in pool if len(p) == 1 or (len(p) == 2 and all(kind_of(a) != "R" or key(a) in core for a in p))]
    rest = n_total - len(short)
    assert rest > 0, f"{len(short)} short programs leave no room in {n_total}"
    extra = _stratified(pool, {3: rest * 2 // 3, 4: rest - rest * 2 // 3}, _rng(parent_id, "dense"), short)
    if large:
        return one_8bit(short + extra, pool, _rng(parent_id, "one_8bit"), ANCHORS)  # never draw an anchor: they are added after
    return short + extra


def magnitude_set(parent_id, progs, large=False, dense=False, ok=lambda p: True):
    """v3: magnitude pruning as a third pruning method next to a parent's v2 programs, which stay unchanged (a
    redraw from the larger pool would have replaced them). Its three single-action programs; per length L >= 2 as many
    magnitude programs as the parent has Wanda and SparseGPT programs of that length on average, drawn from the
    magnitude programs of the pool (dense tier: every length-2 one whose recovery step is in R_CORE, as dense_set);
    no 8-bit on parents >= 1B; ok(p) filters the candidates (wm.splits: no node that only test programs reach)."""
    mag = {key(a) for a in P_MAG}
    pool = [p for p in all_programs(menu=P_MAG + Q + R + C) if any(key(a) in mag for a in p) and not (large and _is8(p)) and ok(p)]
    core = {key(a) for a in R_CORE}
    rng, out = _rng(parent_id, "magnitude"), [(a,) for a in P_MAG]
    for L in (2, 3, 4):
        cand = [p for p in pool if len(p) == L]
        if dense and L == 2:
            out += [p for p in cand if all(kind_of(a) != "R" or key(a) in core for a in p)]
            continue
        n = round(sum(len(p) == L and any(a.get("method") in ("wanda", "sparsegpt") for a in p) for p in progs) / 2)
        out += rng.sample(cand, min(n, len(cand)))
    return out


def test_f47_set():
    """HQQ 4-bit and NF4 4-bit alone and after SparseGPT 50%, RIA 50% and 2:4 alone and RIA 50% then GPTQ 4-bit
    (act-order, the GPTQ 4-bit of Q): seven programs per parent, every one sealed as test_F (wm.splits.unit_split)."""
    sg50 = {"op": "prune", "method": "sparsegpt", "sparsity": 0.5}
    gptq4 = next(q for q in Q if q["method"] == "gptq" and q["bits"] == 4)
    return [(Q_HQQ,), (sg50, Q_HQQ), (Q_NF4,), (sg50, Q_NF4), (P_RIA[0],), (P_RIA[1],), (P_RIA[0], gptq4)]


def awq_set(parent_id, progs, dense=False, ok=lambda p: True):
    """v3: AWQ 4-bit as a third quantization method next to a parent's v2 programs (unchanged): AWQ 4-bit alone,
    and per length L >= 2 as many AWQ programs as the parent has RTN 4-bit and GPTQ 4-bit programs of that length on
    average, drawn from the AWQ programs of the pool (dense tier: every length-2 one whose recovery step is in R_CORE).
    ok(p) as in magnitude_set."""
    awq = {key(a) for a in Q_AWQ}
    pool = [p for p in all_programs(menu=P + Q_AWQ + R + C) if key(p[-1]) in awq and ok(p)]
    core = {key(a) for a in R_CORE}
    rng, out = _rng(parent_id, "awq"), [(a,) for a in Q_AWQ]
    q4 = lambda p, m: p[-1]["op"] == "quant" and p[-1]["method"] == m and p[-1]["bits"] == 4
    for L in (2, 3, 4):
        cand = [p for p in pool if len(p) == L]
        if dense and L == 2:
            out += [p for p in cand if all(kind_of(a) != "R" or key(a) in core for a in p)]
            continue
        n = round(sum(len(p) == L and (q4(p, "rtn") or q4(p, "gptq")) for p in progs) / 2)
        out += rng.sample(cand, min(n, len(cand)))
    return out


def test_only_v3():
    """v3 test-only settings: AWQ 3-bit alone and after the two anchor prunes, like GPTQ 3-bit."""
    progs = [(q,) for q in Q_AWQ_TEST] + [(a[0], q) for q in Q_AWQ_TEST for a in ANCHORS[:2]]
    assert all(valid(p) for p in progs)
    return progs


def test_only_set():
    """Settings never seen in training: GPTQ 3 / 5 bit (alone and after the anchor prunes), the 2B budget, and
    Wanda / SparseGPT at 40% and 60% sparsity, alone and followed by GPTQ 4-bit."""
    gptq4 = A("Q", method="gptq", bits=4)
    progs = [(q,) for q in Q_TEST] + [(a[0], q) for q in Q_TEST for a in ANCHORS[:2]] + [(c,) for c in C_TEST] + \
        [(p,) for p in P_TEST] + [(p, gptq4) for p in P_TEST]
    assert all(valid(p) for p in progs)
    return progs


def prefixes(progs):
    """Tree nodes needed by a program set: every proper prefix is an internal node, every program a node."""
    nodes = {}
    for p in progs:
        for i in range(1, len(p) + 1):
            nodes[tuple(map(key, p[:i]))] = p[:i]
    return nodes


def unseen_programs(registered):
    """the 12 programs of test_G. For each compression target (50%, 2:4, 30% with 4 bits)
    and each pair (pruner, quantizer) of Wanda / SparseGPT and RTN / GPTQ, among the programs of all_programs that are
    neither a unit nor a prefix of a unit on any parent (`registered`: tuples of action keys), the one with the smallest
    sha1 of "unseen|" + "|".join(key(a) for a in program). Returns [(cell, free programs in the cell, program)]."""
    h = lambda p: hashlib.sha1(("unseen|" + "|".join(map(key, p))).encode()).hexdigest()
    one = lambda p, op, f: [(a["method"], a[f]) for a in p if a["op"] == op]
    free = [p for p in all_programs() if tuple(map(key, p)) not in registered]
    out = []
    for s in (0.5, "2:4", 0.3):
        for pm in ("wanda", "sparsegpt"):
            for qm in ("rtn", "gptq"):
                cell = [p for p in free if one(p, "prune", "sparsity") == [(pm, s)] and one(p, "quant", "bits") == [(qm, 4)]]
                out.append(((s, pm, qm), len(cell), min(cell, key=h)))
    return out


MIRROR_P = [a for a in P + P_MAG if a["method"] in ("wanda", "magnitude")]  # no SparseGPT, test-only setting or
# unseen method (reasons in mirror_set)


def mirror_set(units):
    """the quantize-then-prune mirror (Q, P) of every registered two-action unit (P, Q) whose P is
    Wanda or magnitude at 30%, 50% or 2:4 and whose Q is RTN or GPTQ at 4, 6 or 8 bits (MIRROR_P and Q of the menu), on
    the same parent with the same two actions. Deterministic, no sampling: [(forward unit, (Q, P))] in the order of
    `units`. A mirror lies outside the grammar (valid is False: Q is not last); valid and the pools are unchanged.
    SparseGPT is left out because its weight update moves the kept weights off the quantization grid; Wanda and magnitude
    only set weights to 0, a level of every group (_qparams), so their result is the w-bit model under a mask. Pairs
    with a test-only setting (3 / 5 bits, 40% / 60%) or an unseen method (AWQ, HQQ, NF4, RIA) would hold out two axes."""
    return [(u, (u["program"][1], u["program"][0])) for u in units
            if len(u["program"]) == 2 and u["program"][0] in MIRROR_P and u["program"][1] in Q]


def node_id(parent_id, prog):
    return hashlib.sha1((parent_id + "|" + "|".join(map(key, prog))).encode()).hexdigest()[:16]


if __name__ == "__main__":
    pool = all_programs()
    assert all(valid(p) for p in pool)
    assert all(valid(p) for p in ANCHORS) and len({tuple(map(key, p)) for p in ANCHORS}) == len(ANCHORS)
    assert not any(a in P_TEST + Q_TEST + C_TEST for p in pool for a in p), "test-only settings leaked into the training pool"
    assert not any(a in P_MAG + Q_AWQ + Q_AWQ_TEST for p in pool for a in p), "the v2 pool changed: every v2 draw would change"
    for pid, f in (("pythia-160m@step143000", broad_set), ("qwen3-8b-base", dense_set)):
        base = f(pid)
        w = awq_set(pid, base, dense=f is dense_set)
        assert w[0] == tuple(Q_AWQ) and all(valid(p) and p[-1]["method"] == "awq" for p in w) and w == awq_set(pid, base, dense=f is dense_set)
        assert not {tuple(map(key, p)) for p in w} & {tuple(map(key, p)) for p in base}
    assert len(test_only_v3()) == 3 and not any(p in all_programs() for p in test_only_v3())
    for pid, f in (("pythia-160m@step143000", broad_set), ("qwen3-8b-base", dense_set)):
        base = f(pid)
        m = magnitude_set(pid, base, dense=f is dense_set)
        assert all(valid(p) for p in m) and len({tuple(map(key, p)) for p in m + base}) == len(m) + len(base)
        assert [(a,) for a in P_MAG] == m[:3] and all(any(a["method"] == "magnitude" for a in p if a["op"] == "prune") for p in m)
        assert m == magnitude_set(pid, base, dense=f is dense_set), "not deterministic"
        assert not any(_is8(p) for p in magnitude_set(pid, base, large=True, dense=f is dense_set))
    assert len(test_only_set()) == 15 and all(valid(p) for p in test_only_set())
    g4, w5 = A("Q", method="gptq", bits=4), A("P", method="wanda", sparsity=0.5)
    fake = [{"program": json.loads(json.dumps(list(p)))} for p in  # as read from units.jsonl
            [(w5, g4), (A("P", method="magnitude", sparsity="2:4"), A("Q", method="rtn", bits=8)), (A("P", method="sparsegpt", sparsity=0.5), g4),
             (A("P", method="wanda", sparsity=0.4), g4), (w5, A("Q", method="gptq", bits=3)), (w5, A("Q", method="awq", bits=4)),
             (g4,), (w5, A("R", kind="lora", rank=16, budget=1), g4), (P_RIA[0], g4)]]
    ms = mirror_set(fake)
    assert [m for _, m in ms] == [(g4, w5), (A("Q", method="rtn", bits=8), A("P", method="magnitude", sparsity="2:4"))], ms
    assert not any(valid(m) for _, m in ms) and ms == mirror_set(fake)
    for big in (broad_set("Qwen3-4B-Base@main", large=True), dense_set("Qwen3-8B-Base@main", large=True)):
        k8 = [p for p in big if _is8(p)]
        assert len(k8) == 1 and len(k8[0]) == 1 and k8[0][0]["method"] == "gptq", k8  # GPTQ 8-bit alone, once
        assert len({tuple(map(key, p)) for p in big}) == len(big) and all(valid(p) for p in big)
    assert len(broad_set("Qwen3-4B-Base@main", large=True)) == len(broad_set("Qwen3-4B-Base@main")) == 40
    assert len(dense_set("Qwen3-8B-Base@main", large=True)) == len(dense_set("Qwen3-8B-Base@main"))
    b1, b2 = broad_set("pythia-160m@step143000"), broad_set("pythia-160m@step143000")
    assert [tuple(map(key, p)) for p in b1] == [tuple(map(key, p)) for p in b2], "not deterministic"
    assert len({tuple(map(key, p)) for p in b1}) == 40
    d = dense_set("qwen3-8b-base")
    assert len(d) == 200 and len({tuple(map(key, p)) for p in d}) == 200, len(d)
    print(json.dumps({"pool": len(pool), "by_len": {n: sum(len(p) == n for p in pool) for n in range(1, 5)},
                      "broad_nodes": len(prefixes(b1)), "dense_short": sum(len(p) <= 2 for p in d),
                      "dense_nodes": len(prefixes(d)), "test_only": len(test_only_set()),
                      "magnitude_broad": len(magnitude_set("pythia-160m@step143000", b1)),
                      "magnitude_dense": len(magnitude_set("qwen3-8b-base", d, dense=True)),
                      "awq_broad": len(awq_set("pythia-160m@step143000", b1)), "awq_dense": len(awq_set("qwen3-8b-base", d, dense=True))}))
