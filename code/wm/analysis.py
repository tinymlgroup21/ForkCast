"""First analyses of the visible data.

  python -m wm.analysis ROWS.jsonl OUT.md [v1]   # ROWS from `python -m wm.dataset build`; label version in the title

Tables (effects in nats / token on held-out C4, the split outside the training domain; mean +- SD over seeds):
  1. coverage: labelled nodes, GPU-hours by action kind
  2. single actions: d by action x Pythia size x training stage
  3. additivity: d(X > Q) - [d(X) + d(Q)] on the same parent, for every action X followed by quantization
  4. recovery: d(P > R) - d(P), and the same net of the training-only control d(R)
  5. spread across seeds: SD of d across Pythia seeds for the same (size, stage, program). Different seeds are
     different parents, so this is variation the predictor should explain, not label noise; the noise floor comes
     from replicates only
  6. training-only programs at step 143000 on FineWeb-Edu and C4 (if FineWeb-Edu also rises after training on
     FineWeb-Edu, the optimizer is the cause, not the domain)
  7. per-seed effects of single compression actions at step 143000 (which seeds drive the spread)
v1 labels: programs with cpt are left out (v1 cpt is ft r = 0.1 under another name).
"""
import json
import math
import statistics as st
import sys
from collections import defaultdict

SPLIT = "heldout_c4"


def akey(a):
    if a["op"] == "prune":
        return f"{a['method']}-{a['sparsity']}"
    if a["op"] == "quant":
        return f"{a['method']}-{a['bits']}b"
    if a["kind"] == "lora":
        return f"lora-r{a['rank']}-{a['budget']}B"
    return f"{a['kind']}" + (f"-r{a['r']}" if "r" in a else "") + f"-{a['budget']}B"


def pkey(prog):
    return " > ".join(akey(a) for a in prog)


def parent_meta(pid):
    # e.g. pythia-160m-seed3@step16000 -> (pythia-160m, 3, step16000)
    name, _, rev = pid.partition("@")
    if "-seed" in name:
        base, _, seed = name.rpartition("-seed")
        return base, int(seed), rev
    return name, 0, rev


def fmt(v):
    if not v:
        return "-"
    return f"{st.mean(v):+.3f} +- {st.stdev(v):.3f} (n={len(v)})" if len(v) > 1 else f"{v[0]:+.3f} (n=1)"


def main(rows_path, out_path, version="v1"):
    rows = [json.loads(l) for l in open(rows_path)]
    rows = [r for r in rows if r["visible"]]
    if version == "v1":
        rows = [r for r in rows if not any(a.get("kind") == "cpt" for a in r["program"])]
    d = {(r["parent"], pkey(r["program"])): r["d_root"][SPLIT]["d"] for r in rows if r["d_root"].get(SPLIT)}
    md = [f"# Analyses of the {version} labels ({len(rows)} visible labelled nodes{', without cpt programs (#13)' if version == 'v1' else ''}; "
          f"effects on {SPLIT})\n"]

    gpu = defaultdict(float)
    for r in rows:
        kind = r["program"][-1]["op"] if r["program"][-1]["op"] != "train" else "train-" + r["program"][-1]["kind"]
        gpu[kind] += sum((r.get("gpu_seconds") or {}).values()) / 3600
    md += ["## 1. Coverage\n", "| last action | GPU-h |", "|---|---|"] + [f"| {k} | {v:.1f} |" for k, v in sorted(gpu.items())] + [""]

    single = defaultdict(list)
    for (pid, pk), v in d.items():
        if " > " not in pk:
            base, seed, rev = parent_meta(pid)
            single[(pk, base, rev)].append(v)
    stages = sorted({k[2] for k in single}, key=lambda s: int(s.replace("step", "")) if s.startswith("step") else 1e9)
    bases = sorted({k[1] for k in single})
    md += ["## 2. Single actions by size and stage\n"]
    for base in bases:
        md += [f"### {base}\n", "| action | " + " | ".join(stages) + " |", "|---|" + "---|" * len(stages)]
        for pk in sorted({k[0] for k in single if k[1] == base}):
            md.append(f"| {pk} | " + " | ".join(fmt(single.get((pk, base, s))) for s in stages) + " |")
        md.append("")

    add = defaultdict(list)
    for (pid, pk), v in d.items():
        parts = pk.split(" > ")
        if len(parts) == 2 and all((pid, x) in d for x in parts) and parts[1].startswith(("rtn", "gptq")):
            add[pk].append(v - d[(pid, parts[0])] - d[(pid, parts[1])])
    md += ["## 3. Additivity of an action followed by quantization: d(X > Q) - [d(X) + d(Q)]\n", "| program | gap |", "|---|---|"]
    md += [f"| {k} | {fmt(v)} |" for k, v in sorted(add.items())] + [""]

    rec, rec_net = defaultdict(list), defaultdict(list)
    for (pid, pk), v in d.items():
        parts = pk.split(" > ")
        if len(parts) == 2 and parts[1].startswith(("lora", "ft")) and (pid, parts[0]) in d:
            rec[pk].append(v - d[(pid, parts[0])])
            if (pid, parts[1]) in d:
                rec_net[pk].append(v - d[(pid, parts[0])] - d[(pid, parts[1])])
    md += ["## 4. Recovery after pruning\n", "| program | d(P>R) - d(P) | net of the training-only control |", "|---|---|---|"]
    md += [f"| {k} | {fmt(rec[k])} | {fmt(rec_net.get(k))} |" for k in sorted(rec)] + [""]

    spread = defaultdict(list)
    for (pid, pk), v in d.items():
        base, seed, rev = parent_meta(pid)
        if seed:
            spread[(base, rev, pk)].append(v)
    sds = [st.stdev(v) for v in spread.values() if len(v) >= 3]
    md += ["## 5. Spread across seeds (parent variation, not label noise: the noise floor comes from replicates, #15)\n",
           f"Groups with >= 3 seeds: {len(sds)}; median SD {st.median(sds):.4f} nats, 90th percentile "
           f"{sorted(sds)[int(0.9 * len(sds))]:.4f}." if sds else "No groups with >= 3 seeds yet.", ""]
    # 6. check 1: training-only programs at step 143000, FineWeb-Edu vs C4
    dd = {(r["parent"], pkey(r["program"]), s_): r["d_root"][s_]["d"] for r in rows for s_ in ("heldout_fwe", SPLIT)
          if r["d_root"].get(s_)}
    tr = defaultdict(list)
    for (pid, pk, s_), v in dd.items():
        base, seed, rev = parent_meta(pid)
        if rev == "step143000" and seed and all(x.startswith(("ft", "lora")) for x in pk.split(" > ")):
            tr[(pk, base, s_)].append(v)
    bases6 = sorted({k[1] for k in tr})
    md += ["## 6. Training-only programs at step 143000: FineWeb-Edu vs C4 (#17)\n",
           "| program | " + " | ".join(f"{b} FWE | {b} C4" for b in bases6) + " |", "|---|" + "---|---|" * len(bases6)]
    for pk in sorted({k[0] for k in tr}):
        md.append(f"| {pk} | " + " | ".join(f"{fmt(tr.get((pk, b, 'heldout_fwe')))} | {fmt(tr.get((pk, b, SPLIT)))}" for b in bases6) + " |")
    md.append("")
    # 7. check 2: per-seed effects of single compression actions at step 143000
    md += ["## 7. Per-seed effects of single compression actions at step 143000 (#17; visible seeds only)\n"]
    for base in sorted({parent_meta(pid)[0] for pid, _ in d if parent_meta(pid)[1]}):
        seeds = sorted({parent_meta(pid)[1] for pid, _ in d if parent_meta(pid)[0] == base and parent_meta(pid)[2] == "step143000"
                        and parent_meta(pid)[1]})
        acts = sorted({pk for pid, pk in d if " > " not in pk and pk.split("-")[0] in ("wanda", "sparsegpt", "rtn", "gptq")})
        md += [f"### {base}\n", "| action | " + " | ".join(f"seed {x}" for x in seeds) + " | SD |", "|---|" + "---|" * (len(seeds) + 1)]
        for pk in acts:
            vals = [d.get((f"{base}-seed{x}@step143000", pk)) for x in seeds]
            got = [v for v in vals if v is not None]
            if len(got) >= 2:
                md.append(f"| {pk} | " + " | ".join("-" if v is None else f"{v:+.3f}" for v in vals) + f" | {st.stdev(got):.3f} |")
        md.append("")
    open(out_path, "w").write("\n".join(md))
    print(f"wrote {out_path}: {len(rows)} rows, {len(single)} single-action cells, {len(sds)} seed groups")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "v1")
