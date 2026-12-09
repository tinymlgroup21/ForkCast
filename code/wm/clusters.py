"""the statistical unit. Checkpoints of one training run are not independent, so CIs and p-values resample runs
(test_C: family lineages), never parents.

  python -m wm.clusters        # light: plan/parents.json -> splits/clusters.json (hashed into splits/SHA256.aux)

run      all checkpoints of one pretraining run: Pythia per size and seed, the intermediate checkpoints of SmolLM2,
         OLMo, BLOOM, TinyLlama (one run; its 105B checkpoint included) and DataDecide (per corpus, size and seed)
         with their final model, every other repo on its own
lineage  the leave-family-out grouping (stricter version): Qwen2.5 with Qwen3; OLMo-1, OLMo-2, OLMo-3 and DataDecide
         (same lab, codebase and, for OLMo-1, tokenizer); Llama-3.2 1B / 3B with Llama-3.1 (pruned and distilled from it)
"""
import json
import os

REPO = "."
LINEAGE = {"qwen25": "qwen", "qwen3": "qwen", "olmo1": "olmo", "olmo2": "olmo", "olmo3": "olmo", "datadecide": "olmo"}


def run_of(p):
    r = p["repo"].split("/")[1]
    if p["family"] == "tinyllama":
        return "TinyLlama-1.1B"
    if p["family"] == "datadecide":
        return f"{r}-{p['seed']}"
    for suffix in ("-intermediate-checkpoints", "-intermediate"):
        r = r[:-len(suffix)] if r.endswith(suffix) else r
    return r


def build():
    reg = json.load(open(os.path.join(REPO, "plan", "parents.json")))
    out = {"run": {p["id"]: run_of(p) for p in reg}, "lineage": {p["id"]: LINEAGE.get(p["family"], p["family"]) for p in reg}}
    with open(os.path.join(REPO, "splits", "clusters.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(json.dumps({"parents": len(reg), "runs": len(set(out["run"].values())), "lineages": len(set(out["lineage"].values()))}))


def load(kind="run"):
    """parent id -> cluster id (kind: run or lineage)."""
    return json.load(open(os.path.join(REPO, "splits", "clusters.json")))[kind]


if __name__ == "__main__":
    build()
    c = load()
    assert c["pythia-160m-seed1@step4000"] == c["pythia-160m-seed1@step143000"] != c["pythia-160m-seed2@step4000"]
    assert c["SmolLM2-135M@main"] == c["SmolLM2-135M-intermediate-checkpoints@step-240000"] != c["SmolLM2-360M@main"]
    assert c["bloom-560m@main"] == c["bloom-560m-intermediate@global_step100000"]
    assert c["DataDecide-c4-1B@step69369-seed-default"] != c["DataDecide-c4-1B@step69369-seed-large-aux-2"]
    assert c["DataDecide-dolma1_7-1B@step17500-seed-default"] == c["DataDecide-dolma1_7-1B@step69369-seed-default"]
    assert load("lineage")["Llama-3.2-1B@main"] == load("lineage")["Llama-3.1-8B@main"]
