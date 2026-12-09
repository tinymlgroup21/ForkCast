"""BOS at the start of each row, checked before any Gemma 3 label; the rule is fixed before the result. data/prepare.py packs documents framed [BOS] text SEP into 2048-token rows, so for a
tokenizer that adds BOS by default almost every row starts mid-document with no BOS at position 0.

Arms (arm a = the token files as they are; b and c in tokens/<tag>_bos_b and _bos_c, via LLMWM_TOKENS_VARIANT):
  a  as now
  b  BOS in place of the first token of every held-out row (heldout_c4, heldout_fwe, heldout_wiki26, wikitext_val)
  c  b, plus the calibration (calib, calib2) and probe rows: what Wanda, SparseGPT, GPTQ and the probe see
On Gemma-3-270M, Gemma-3-1B, TinyLlama 3T and OPT-1.3B: the root and every single-action compression program that is a
train unit of the parent (RTN, GPTQ, Wanda, SparseGPT, magnitude; never AWQ or a test_E setting), no downstream.
Rule: if any d (node - root, same arm, held-out C4) moves from a to c by more than the v2 replicate p90 of its kind
(prune 0.061, quantize 0.034 nats), BOS at row start becomes the framing of every tokenizer that adds BOS by default
(every token file: train, calib, calib2, probe, val and held-out); otherwise the current framing stays.

  python -m wm.bos_check tokens [PID...]   # CPU job: the b / c token dirs (copies of the changed files, links for the rest)
  python -m wm.bos_check submit [PID...]   # login node: one GPU job per (arm, parent), sbatch only
  python -m wm.bos_check run ARM PID       # inside the job; resumable (finished nodes are skipped)
  python -m wm.bos_check report OUT.json   # light
  python -m wm.bos_check apply TAG...      # CPU job, after the rule triggered: every file of these token dirs gets BOS
                                           # at row start (as data/prepare.py now writes it); old files -> <tag>_nobos
"""
import json
import os
import shutil
import subprocess
import sys

import numpy as np

REPO = "."
DATA = "llmwm-data"
OUT = os.path.join(DATA, "bos_check")
PARENTS = ("gemma-3-270m@main", "gemma-3-1b-pt@main", "TinyLlama-1.1B-intermediate-step-1431k-3T@main", "opt-1.3b@main")
HELD = ("heldout_c4", "heldout_fwe", "heldout_wiki26", "wikitext_val")
ARMS = {"b": HELD, "c": HELD + ("calib", "calib2", "probe")}
P90 = {"prune": 0.061, "quant": 0.034}  # v2 replicate p90 of |d - d'| per kind


def snapshot(pid):
    from huggingface_hub import try_to_load_from_cache
    p = next(e for e in json.load(open(os.path.join(REPO, "plan", "parents.json"))) if e["id"] == pid)
    c = try_to_load_from_cache(p["repo"], "config.json", revision=p["revision"])
    assert isinstance(c, str), f"{pid} is not downloaded"
    return os.path.dirname(c)


def programs(pid):
    us = [json.loads(l) for l in open(os.path.join(REPO, "splits", "units.jsonl"))]
    return [u for u in us if u["parent"] == pid and u["split"] == "train" and len(u["program"]) == 1
            and u["program"][0]["op"] in ("prune", "quant") and u["program"][0].get("method") != "awq"]


def tokens(pids):
    from .common import token_dir
    for src in sorted({token_dir(snapshot(pid)) for pid in pids or PARENTS}):
        m = json.load(open(os.path.join(src, "manifest.json")))
        bos = m["framing"]["bos_id"]
        assert bos is not None, f"{src}: this tokenizer adds no BOS"
        for arm, files in ARMS.items():
            dst = f"{src}_bos_{arm}"
            os.makedirs(dst, exist_ok=True)
            for f in sorted(os.listdir(src)):
                s, d = os.path.join(src, f), os.path.join(dst, f)
                if os.path.lexists(d) or f == "manifest.json":
                    continue
                if f.endswith(".u32") and f[:-4] in files:
                    a = np.fromfile(s, dtype=np.uint32).reshape(-1, m["row_len"])
                    a[:, 0] = bos
                    a.tofile(d + ".tmp")
                    os.rename(d + ".tmp", d)
                else:
                    os.symlink(s, d)
            json.dump({**m, "bos_row_start": sorted(files), "variant_of": os.path.basename(src)},
                      open(os.path.join(dst, "manifest.json"), "w"), indent=1)
            print(json.dumps({"variant": dst, "bos_id": bos, "changed": sorted(files)}))


def submit(pids):
    for pid in pids or PARENTS:
        for arm in ("a", "b", "c"):
            env = [] if arm == "a" else ["--export", f"ALL,LLMWM_TOKENS_VARIANT=bos_{arm}"]
            r = subprocess.run(["./jobs/bin/sbatch", "--parsable", "-J", f"llmwm_x_bos_{arm}_{pid.split('@')[0]}", "-t", "03:00:00"] + env
                               + [f"{REPO}/jobs/gpu1.sbatch", "-m", "wm.bos_check", "run", arm, pid], capture_output=True, text=True)
            print(pid, arm, r.stdout.strip(), r.stderr.strip()[-200:])


def run(arm, pid):
    assert (os.environ.get("LLMWM_TOKENS_VARIANT") or "a") == ("a" if arm == "a" else f"bos_{arm}"), "arm and token variant differ"
    snap, d = snapshot(pid), os.path.join(OUT, arm, pid)
    jobs = [("root", ["-m", "wm.run_labels", snap, os.path.join(d, "root"), "--no-downstream"])]
    jobs += [(u["unit"], ["-m", "wm.node", snap, os.path.join(d, u["unit"]), json.dumps(u["program"][0]), "--no-downstream"])
             for u in programs(pid)]
    assert len(jobs) > 1, f"{pid}: no train units (registered?)"
    for name, cmd in jobs:
        if not os.path.exists(os.path.join(d, name, "labels.json")):
            subprocess.run([sys.executable] + cmd, check=True)


def apply(tags):
    """Resumable (a CPU job can be preempted): tokens/<tag> is renamed to <tag>_nobos once, then every file is written
    anew into <tag> (BOS in place of the first token of every row of every .u32 file; other files copied); the manifest
    is written last and marks a finished directory."""
    tok_root = os.path.join(DATA, "tokens")
    for tag in tags:
        src, old = os.path.join(tok_root, tag), os.path.join(tok_root, tag + "_nobos")
        if not os.path.exists(old):
            os.rename(src, old)
        for arm in ARMS:  # the check's variant dirs keep pointing at the files they were run with
            v = f"{src}_bos_{arm}"
            for f in os.listdir(v) if os.path.isdir(v) else []:
                lp = os.path.join(v, f)
                if os.path.islink(lp) and os.readlink(lp).startswith(src + "/"):
                    os.remove(lp)
                    os.symlink(os.path.join(old, f), lp)
        os.makedirs(src, exist_ok=True)
        if os.path.exists(os.path.join(src, "manifest.json")):
            print(tag, "done before")
            continue
        m = json.load(open(os.path.join(old, "manifest.json")))
        bos = m["framing"]["bos_id"]
        assert bos is not None and not m["framing"].get("bos_at_row_start"), m["framing"]
        for f in sorted(os.listdir(old)):
            s_, d = os.path.join(old, f), os.path.join(src, f)
            if f == "manifest.json" or os.path.exists(d):
                continue
            if f.endswith(".u32"):
                a = np.fromfile(s_, dtype=np.uint32).reshape(-1, m["row_len"])
                a[:, 0] = bos
                a.tofile(d + ".tmp")
            else:
                shutil.copy2(s_, d + ".tmp")
            os.rename(d + ".tmp", d)
        m["framing"]["bos_at_row_start"] = True
        m["bos_at_row_start"] = {"rule": "#36 BOS check (wm/bos_check.py, 11-25)", "from": old}
        json.dump(m, open(os.path.join(src, "manifest.json.tmp"), "w"), indent=1)
        os.rename(os.path.join(src, "manifest.json.tmp"), os.path.join(src, "manifest.json"))
        print(json.dumps({"tag": tag, "bos_id": bos, "files": len(os.listdir(src))}), flush=True)


def report(out):
    nll = lambda f: json.load(open(f))["nll"]["heldout_c4"]["mean"] if os.path.exists(f) else None
    res, trigger = {}, False
    for pid in PARENTS:
        units = {u["unit"]: u["program"][0] for u in programs(pid)}
        root = {arm: nll(os.path.join(OUT, arm, pid, "root", "labels.json")) for arm in "abc"}
        rows = []
        for n, a in units.items():
            v = {arm: nll(os.path.join(OUT, arm, pid, n, "labels.json")) for arm in "abc"}
            d = {arm: v[arm] - root[arm] if v[arm] is not None and root[arm] is not None else None for arm in "abc"}
            row = {"unit": n, "action": a, "kind": a["op"], "d": d}
            if d["a"] is not None and d["c"] is not None:
                row["c_minus_a"] = d["c"] - d["a"]
                row["exceeds_p90"] = abs(row["c_minus_a"]) > P90[a["op"]]
                trigger |= row["exceeds_p90"]
            if d["a"] is not None and d["b"] is not None:
                row["b_minus_a"] = d["b"] - d["a"]
            rows.append(row)
        done = sum("c_minus_a" in r for r in rows)
        res[pid] = {"root_nll": root, "units": len(rows), "compared": done, "rows": rows,
                    "max_abs_c_minus_a": {k: max((abs(r["c_minus_a"]) for r in rows if "c_minus_a" in r and r["kind"] == k), default=None)
                                          for k in P90}}
        print(f"{pid:48s} root a/b/c {root} compared {done}/{len(rows)} max|c-a| {res[pid]['max_abs_c_minus_a']}")
    complete = all(res[p]["compared"] == res[p]["units"] > 0 for p in PARENTS)
    res["rule"] = {"p90": P90, "complete": complete, "triggered": trigger,
                   "decision": None if not complete and not trigger else
                   ("BOS at row start for every tokenizer that adds BOS by default" if trigger else "current framing stays")}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res["rule"]))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tokens":
        tokens(sys.argv[2:])
    elif cmd == "submit":
        submit(sys.argv[2:])
    elif cmd == "run":
        run(sys.argv[2], sys.argv[3])
    elif cmd == "report":
        report(sys.argv[2])
    elif cmd == "apply":
        apply(sys.argv[2:])
