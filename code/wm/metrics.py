"""Predictor scores of the evaluation protocol (docs/evaluation_spec.md): computed per parent over its candidate programs, then averaged over parents
(each parent counts once).

  sibling MAE   mean |(mu_i - mean mu) - (d_i - mean d)|: error on differences between programs of one parent
  effect MAE    mean |mu_i - d_i|
  Kendall tau   rank correlation of mu and d (tau-b, ties handled)
  top-1         within each group of a parent's programs with the same compression target (final sparsity
                and bit width, e.g. "50% + 4 bit"; groups of >= 2 programs): 1 if argmin mu == argmin d; mean over
                groups, then over parents. top1_all / regret_all: over all of a parent's programs (secondary)
  regret        the same groups: d(argmin mu) - min d, nats / token
  coverage80    share of d inside the predicted 80% interval [lo_i, hi_i]
Rows carry "target" (comp_target of the program) for the grouped scores. summary(rows, boot=B) adds a 95% bootstrap
CI over parents to every score; paired(rows_a, rows_b) bootstraps the per-parent difference of two predictors.
conformal(calib) / widen(rows, q): split-conformal widening of the 80% intervals on a separate calibration set.

  python -m wm.metrics      # self-check on synthetic data
"""
import math
from collections import defaultdict


def kendall_tau_b(x, y):
    n, conc, disc, tx, ty = len(x), 0, 0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    den = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / den if den else float("nan")


def comp_target(program):
    """Compression target of an endpoint: final sparsity and bit width, "none" if it does not compress."""
    sp = next((a["sparsity"] for a in program if a["op"] == "prune"), None)
    bits = next((a["bits"] for a in program if a["op"] == "quant"), None)
    parts = ([] if sp is None else ["2:4" if sp == "2:4" else f"{round(sp * 100)}%"]) + ([] if bits is None else [f"{bits} bit"])
    return " + ".join(parts) or "none"


def _pick(rs):
    """top-1 and regret of choosing argmin mu among rs. the programs tied at the
    lowest mu count as a random pick among them, so top-1 is the share of them that are best and regret their mean
    regret; no row order decides."""
    m, md = min(r["mu"] for r in rs), min(r["d"] for r in rs)
    tied = [r["d"] for r in rs if r["mu"] == m]
    return sum(d == md for d in tied) / len(tied), sum(d - md for d in tied) / len(tied)


def cov_width(rows):
    """coverage and mean width of the 80% intervals [lo, hi], per parent, then over parents (each parent
    counts once, as every score here); the one function the reports use. (None, None) without rows."""
    by = defaultdict(list)
    for r in rows:
        by[r["parent"]].append(r)
    c = [sum(r["lo"] <= r["d"] <= r["hi"] for r in rs) / len(rs) for rs in by.values()]
    w = [sum(r["hi"] - r["lo"] for r in rs) / len(rs) for rs in by.values()]
    return (sum(c) / len(c), sum(w) / len(w)) if by else (None, None)


def per_parent(rows):
    """rows: dicts with parent, mu, d and optionally target, lo, hi. Returns {parent: scores}. a parent with
    one program keeps effect MAE, coverage and width; Kendall tau, sibling MAE, top-1 and regret need >= 2 programs."""
    by = defaultdict(list)
    for r in rows:
        by[r["parent"]].append(r)
    out = {}
    for p, rs in by.items():
        mu, d = [r["mu"] for r in rs], [r["d"] for r in rs]
        s = {"n": len(rs), "effect_mae": sum(abs(a - b) for a, b in zip(mu, d)) / len(rs)}
        if all("lo" in r and "hi" in r for r in rs):
            s["coverage80"], s["width80"] = cov_width(rs)
        out[p] = s
        if len(rs) < 2:
            continue
        mmu, md = sum(mu) / len(mu), sum(d) / len(d)
        t_all, r_all = _pick(rs)
        s.update({"sibling_mae": sum(abs((a - mmu) - (b - md)) for a, b in zip(mu, d)) / len(rs),
                  "kendall_tau": kendall_tau_b(mu, d), "top1_all": t_all, "regret_all": r_all})
        if all("target" in r for r in rs):
            groups = defaultdict(list)
            for r in rs:
                groups[r["target"]].append(r)
            picks = [_pick(g) for g in groups.values() if len(g) >= 2]
            if picks:
                s["top1"], s["regret"] = sum(t for t, _ in picks) / len(picks), sum(g for _, g in picks) / len(picks)
                s["groups"] = len(picks)
    return out


def _mean(pp, k):
    v = [s[k] for s in pp if k in s and not math.isnan(s[k])]
    return sum(v) / len(v) if v else float("nan")


def _draws(items, cluster, boot, rng):
    """Bootstrap resamples of per-parent items [(parent, x)]: over parents, or over clusters (cluster: parent ->
    cluster id), each drawn cluster bringing all its parents; the statistic stays the mean over parents."""
    if cluster is None:
        return [[items[rng.randrange(len(items))][1] for _ in items] for _ in range(boot)]
    by = defaultdict(list)
    for p, x in items:
        by[cluster[p]].append(x)
    cs = list(by.values())
    return [[x for _ in cs for x in cs[rng.randrange(len(cs))]] for _ in range(boot)]


def summary(rows, boot=0, seed=0, cluster=None):
    """Mean over parents of each score (each parent counts once), plus the number of parents; with boot > 0, a 95%
    percentile-bootstrap CI ("<score>_ci") over parents, or over clusters (cluster = parent -> run or lineage,
    wm.clusters.load), with the number of clusters."""
    by_p = per_parent(rows)
    pp = list(by_p.values())
    keys = sorted({k for s in pp for k in s if k not in ("n", "groups")})
    res = {"parents": len(pp), "parents_by_score": {k: sum(k in s and not math.isnan(s[k]) for s in pp) for k in keys}}
    if cluster is not None:
        res["clusters"] = len({cluster[p] for p in by_p})
    for k in keys:
        res[k] = _mean(pp, k)
    if boot and pp:
        import random
        rng = random.Random(seed)
        draws = _draws(sorted(by_p.items(), key=lambda x: str(x[0])), cluster, boot, rng)  # no row order
        for k in keys:
            m = sorted(x for x in (_mean(dr, k) for dr in draws) if not math.isnan(x))
            if m:
                res[k + "_ci"] = [m[int(0.025 * (len(m) - 1))], m[int(0.975 * (len(m) - 1))]]
    return res


QUANTILES = tuple(round(0.05 * k, 2) for k in range(1, 20))  # 0.05 ... 0.95: the quantile baselines' outputs


def crps_samples(xs, y):
    """CRPS of an empirical predictive distribution (the predictor's samples) at the label y:
    E|X - y| - E|X - X'| / 2 (Gneiting and Raftery 2007), exact for the sample distribution."""
    xs = sorted(xs)
    n = len(xs)
    e1 = sum(abs(x - y) for x in xs) / n
    e2 = sum((2 * i - n + 1) * x for i, x in enumerate(xs)) * 2 / (n * n)  # = mean |X - X'| over ordered pairs
    return e1 - e2 / 2


def crps_quantiles(qs, y, levels=QUANTILES):
    """CRPS from predicted quantiles (a quantile GBDT, TabPFN): twice the mean pinball loss over the levels, the
    discretized form of CRPS = 2 int_0^1 QL_tau dtau."""
    return 2 * sum((tau - (y < q)) * (y - q) for q, tau in zip(qs, levels)) / len(levels)


def crps_summary(rows):
    """Mean CRPS (rows carry "q": the QUANTILES of the predictive distribution, and "d"), per parent then over parents,
    like every score here; the same discretized estimator for every method, the predictor's samples included."""
    by = defaultdict(list)
    for r in rows:
        by[r["parent"]].append(crps_quantiles(r["q"], r["d"]))
    return sum(sum(v) / len(v) for v in by.values()) / len(by) if by else None


def conformal(calib, level=0.8):
    """split conformal (CQR, Romano et al. 2019): the margin q such that widening every interval to
    [lo - q, hi + q] covers the ceil((n + 1) level)-th smallest calibration error max(lo - d, d - hi)."""
    e = sorted(max(r["lo"] - r["d"], r["d"] - r["hi"]) for r in calib)
    return e[min(len(e) - 1, math.ceil((len(e) + 1) * level) - 1)]


def widen(rows, q):
    return [{**r, "lo": r["lo"] - q, "hi": r["hi"] + q} for r in rows]


MIN_CLUSTERS = 6  # with 5 clusters the smallest two-sided sign-flip p is 0.0625, so fewer carry no claim


def signflip(xs, draws=100000, seed=0):
    """Two-sided sign-flip p-value of sum(xs) = 0 over per-cluster sums xs of the per-parent differences, i.e. of the
    reported parent-weighted mean (cluster means would test another quantity when clusters differ in size);
    exact up to 2^20 flips, else Monte Carlo with (b + 1) / (B + 1), the observed signs counted once, so never 0 (
    item 18)."""
    import itertools
    import random
    t = abs(sum(xs) / len(xs))
    if len(xs) <= 20:
        flips = itertools.product((1, -1), repeat=len(xs))
        n, extra = 2 ** len(xs), 0
    else:
        rng = random.Random(seed)
        flips = ([rng.choice((1, -1)) for _ in xs] for _ in range(draws))
        n, extra = draws + 1, 1
    return (sum(abs(sum(s * x for s, x in zip(f, xs)) / len(xs)) >= t - 1e-12 for f in flips) + extra) / n


def holm(pvals):
    """Holm-adjusted p-values (dict name -> p): the family is every (split, primary metric) that carries a claim."""
    order, out, run = sorted(pvals, key=pvals.get), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * pvals[k]))
        out[k] = run
    return out


def paired(rows_a, rows_b, boot=2000, seed=0, cluster=None):
    """Per-parent difference a - b of every score on the parents both score, with a 95% bootstrap CI and the share of
    resamples where a - b > 0. With cluster: the CI resamples clusters, and p_signflip is the sign-flip
    test on the cluster means of the differences; "claim" is False below MIN_CLUSTERS clusters."""
    pa, pb = per_parent(rows_a), per_parent(rows_b)
    common = sorted(set(pa) & set(pb), key=str)
    keys = sorted({k for p in common for k in pa[p] if k in pb[p] and k not in ("n", "groups")})
    diff = [{k: pa[p][k] - pb[p][k] for k in keys if k in pa[p] and k in pb[p]} for p in common]
    import random
    rng = random.Random(seed)
    draws = _draws(list(zip(common, diff)), cluster, boot, rng) if diff else []
    out = {"parents": len(common)}
    if cluster is not None:
        out["clusters"] = len({cluster[p] for p in common})
        out["claim"] = out["clusters"] >= MIN_CLUSTERS
    for k in keys:
        m = sorted(x for x in (_mean(dr, k) for dr in draws) if not math.isnan(x))
        out[k] = {"diff": _mean(diff, k), "ci": [m[int(0.025 * (len(m) - 1))], m[int(0.975 * (len(m) - 1))]] if m else None,
                  "p_gt0": sum(x > 0 for x in m) / len(m) if m else None}
        if cluster is not None:
            by = defaultdict(list)
            for p, d in zip(common, diff):
                if k in d and not math.isnan(d[k]):
                    by[cluster[p]].append(d[k])
            out[k]["p_signflip"] = signflip([sum(v) for v in by.values()]) if by else None  # cluster sums
    return out


DEV = ("seed", "stage", "size", "family", "programs")  # the v1 / v2 dev splits
DEV_V3 = DEV + ("settings-interp", "settings-extrap", "method")  # the evaluation protocol (docs/evaluation_spec.md) (size-pythia not in the mean)


def dev_split(view, version):
    """The dev split a view belongs to, or None (val, calib, size-pythia): on v3 the fold views family-<lineage> belong
    to family and programs-<k> to programs."""
    if version == "v3":  # method-<m>, five leave-one-method-out folds, belong to method
        g = view.split("-")[0]
        return g if g in ("family", "programs", "method") and view != g else view if view in DEV_V3 and view != "method" else None
    return view if view in DEV else None


def dev_entries(sums, recs, version, score=summary):
    """{dev split: scores} from the per-view scores (and, for the v3 programs folds, the per-unit records), the evaluation protocol (docs/evaluation_spec.md)
    section 2: v3 family = the mean of its lineage folds' scores (each lineage counts once), programs = one summary of
    its five folds' records pooled ("scored together", wm.splits.dev_splits_v3; score: records -> scores); every
    other split its own view."""
    out, fam, pool = {}, {}, []
    for v, x in sums.items():
        g = dev_split(v, version)
        if g is None:
            continue
        if version == "v3" and g in ("family", "method"):  # a mean over folds, each lineage / method once
            fam.setdefault(g, []).append(x)
        elif version == "v3" and g == "programs":
            pool += recs[v]
        else:
            out[g] = x
    for g, xs in fam.items():
        out[g] = {k: _avg([x[k] for x in xs if k in x]) for k in xs[0] if isinstance(xs[0][k], (int, float)) and k not in ("parents", "clusters")}
    if pool:
        out["programs"] = score(pool)
    return out


def dev_mean(entries, keys):
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # counts such as parents_by_score are no score
    return {k: _avg([x[k] for x in entries.values() if k in x and num(x[k])]) for k in keys
            if any(k in x and num(x[k]) for x in entries.values())}


def _avg(xs):
    return sum(xs) / len(xs)


def dev_selftest():
    sums = {"seed": {"kendall_tau": 0.9}, "family-a": {"kendall_tau": 0.6, "parents": 3}, "family-b": {"kendall_tau": 0.8},
            "size-pythia": {"kendall_tau": 0.1}, "val": {"kendall_tau": 0.0}, "programs-0": {}, "programs-1": {}}
    rec = lambda p, mu, d: {"parent": p, "mu": mu, "d": d, "target": None}
    recs = {"programs-0": [rec(0, 0.1, 0.1), rec(0, 0.3, 0.2)], "programs-1": [rec(0, 0.2, 0.3)]}
    e = dev_entries(sums, recs, "v3", score=lambda rs: {"n": len(rs)})
    assert set(e) == {"seed", "family", "programs"} and e["programs"] == {"n": 3}, e
    assert abs(e["family"]["kendall_tau"] - 0.7) < 1e-12 and "parents" not in e["family"]
    assert abs(dev_mean(e, ("kendall_tau",))["kendall_tau"] - 0.8) < 1e-12
    assert set(dev_entries({"family": {"kendall_tau": 0.5}, "val": {}}, {}, "v2")) == {"family"}
    assert dev_split("programs-3", "v3") == "programs" and dev_split("settings-interp", "v3") == "settings-interp"
    assert dev_split("settings-interp", "v2") is None and dev_split("size-pythia", "v3") is None
    e2 = dev_entries({"method-rtn": {"kendall_tau": 0.2}, "method-gptq": {"kendall_tau": 0.4}, "method": {"kendall_tau": 9.0}}, {}, "v3")
    assert abs(e2["method"]["kendall_tau"] - 0.3) < 1e-12, e2  # the fold mean (a bare "method" view is not a fold)


if __name__ == "__main__":
    dev_selftest()
    import random
    rng = random.Random(0)
    perfect, shifted, noisy = [], [], []
    for p in range(20):
        for i in range(10):
            d = rng.gauss(0, 1)
            perfect.append({"parent": p, "mu": d, "d": d, "lo": d - 0.1, "hi": d + 0.1})
            shifted.append({"parent": p, "mu": d + 5.0, "d": d})  # a shared offset must not count in sibling MAE
            noisy.append({"parent": p, "mu": d + rng.gauss(0, 1), "d": d})
    a, b, c = summary(perfect), summary(shifted), summary(noisy)
    assert a["sibling_mae"] == 0 and a["kendall_tau"] == 1 and a["top1_all"] == 1 and a["regret_all"] == 0 and a["coverage80"] == 1, a
    assert abs(b["sibling_mae"]) < 1e-9 and abs(b["effect_mae"] - 5.0) < 1e-9 and b["kendall_tau"] == 1, b
    assert 0 < c["kendall_tau"] < 1 and c["regret_all"] > 0 and c["sibling_mae"] > 0, c
    assert kendall_tau_b([1, 2, 3], [3, 2, 1]) == -1
    W, Q4, T = ({"op": "prune", "sparsity": 0.5}, {"op": "quant", "bits": 4}, {"op": "train"})
    assert [comp_target(p) for p in ([W, Q4], [{"op": "prune", "sparsity": "2:4"}], [T], [W, T])] == ["50% + 4 bit", "2:4", "none", "50%"]
    # grouped top-1 ignores the cheap no-compression program; all-sibling top-1 rewards predicting it
    g = [{"parent": 0, "target": "none", "mu": 0.0, "d": 0.0},
         {"parent": 0, "target": "4 bit", "mu": 0.2, "d": 0.3}, {"parent": 0, "target": "4 bit", "mu": 0.1, "d": 0.4}]
    sg = summary(g)
    assert sg["top1_all"] == 1 and sg["top1"] == 0 and abs(sg["regret"] - 0.1) < 1e-12, sg
    sb = summary(noisy, boot=200)
    assert all(sb[k + "_ci"][0] <= sb[k] <= sb[k + "_ci"][1] for k in ("kendall_tau", "effect_mae")), sb
    pd = paired(perfect, noisy, boot=200)
    assert pd["effect_mae"]["diff"] < 0 and pd["effect_mae"]["ci"][1] < 0 and pd["kendall_tau"]["p_gt0"] == 1, pd
    # 20 parents in 4 clusters: wider CI than over parents, sign-flip p >= 2/16, no claim; Holm and exact flips
    cl = {p: p % 4 for p in range(20)}
    pc = paired(perfect, noisy, boot=500, cluster=cl)
    assert pc["clusters"] == 4 and not pc["claim"] and pc["effect_mae"]["p_signflip"] >= 2 / 16, pc
    sc = summary(noisy, boot=500, cluster=cl)
    assert sc["clusters"] == 4 and sc["effect_mae_ci"][1] - sc["effect_mae_ci"][0] >= 0, sc
    assert signflip([1.0] * 6) == 2 / 64 and abs(signflip([1, -1, 1, -1]) - 1.0) < 1e-12
    assert signflip([1.0] * 25, draws=999) == 1 / 1000 and signflip([1, -1] * 11, draws=999) == 1.0  # Monte Carlo
    # unequal clusters: one cluster of 9 parents where a is worse by 1, five single-parent clusters where a is
    # better by 1.2. The reported parent-weighted mean (+3/14) is positive, the mean of cluster means negative; the
    # p-value must come from the cluster sums of the reported statistic
    two = lambda p, e: [{"parent": p, "mu": 0.0 + e, "d": 0.0}, {"parent": p, "mu": 1.0 + e, "d": 1.0}]
    A = [r for i in range(9) for r in two(f"b{i}", 1.0)] + [r for j in range(5) for r in two(f"s{j}", 0.0)]
    B = [r for i in range(9) for r in two(f"b{i}", 0.0)] + [r for j in range(5) for r in two(f"s{j}", 1.2)]
    cl2 = {**{f"b{i}": "B" for i in range(9)}, **{f"s{j}": f"S{j}" for j in range(5)}}
    pu = paired(A, B, boot=200, cluster=cl2)
    assert abs(pu["effect_mae"]["diff"] - 3 / 14) < 1e-9 and pu["clusters"] == 6 and pu["claim"], pu
    assert pu["effect_mae"]["p_signflip"] == signflip([9.0] + [-1.2] * 5) != signflip([1.0] + [-1.2] * 5), pu
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "b": 0.06, "c": 0.06}
    # intervals far too narrow (+-0.1 around a prediction with error SD 1): conformal restores ~80% on new data
    mk = lambda n: [{"parent": i % 20, "d": (d := rng.gauss(0, 1)), "mu": d + (e := rng.gauss(0, 1)) - e, "lo": d - e - 0.1, "hi": d - e + 0.1}
                    for i in range(n)]
    cal, new = mk(2000), mk(2000)
    for r in cal + new:
        r["mu"] = (r["lo"] + r["hi"]) / 2
    cov = lambda rs: sum(r["lo"] <= r["d"] <= r["hi"] for r in rs) / len(rs)
    assert cov(new) < 0.2 and abs(cov(widen(new, conformal(cal))) - 0.8) < 0.03, (cov(new), cov(widen(new, conformal(cal))))
    # two programs tied at the lowest mu, one best: top-1 1/2 and regret the mean, in either row order
    tie = [{"parent": 0, "target": "t", "mu": 0.1, "d": 0.2}, {"parent": 0, "target": "t", "mu": 0.1, "d": 0.5},
           {"parent": 0, "target": "t", "mu": 0.3, "d": 0.4}]
    for rs in (tie, tie[::-1]):
        st_ = summary(rs)
        assert st_["top1"] == 0.5 and abs(st_["regret"] - 0.15) < 1e-12, st_
    # items 3 / 4: a one-unit parent keeps effect MAE, coverage and width, not tau; both per parent, then over parents
    one = perfect[:10] + [{"parent": "x", "mu": 1.0, "d": 0.0, "lo": 0.5, "hi": 2.5}]
    so = summary(one)
    assert so["parents"] == 2 and so["parents_by_score"]["kendall_tau"] == 1 and so["parents_by_score"]["effect_mae"] == 2, so
    assert abs(so["effect_mae"] - 0.5) < 1e-12 and so["coverage80"] == 0.5 and abs(so["width80"] - 1.1) < 1e-12, so
    assert cov_width(one) == (so["coverage80"], so["width80"]) and cov_width([]) == (None, None)
    print("metrics self-check passed", {k: round(v, 3) for k, v in c.items() if isinstance(v, (int, float))})
