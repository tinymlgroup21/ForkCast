"""Write results/single_action_eval_rows.csv: this evaluation's predictions on
the units of the team's single-action table, in the format of
results/single_action_predictions.csv (view, method, parent, action_type,
action, node, measured_d, predicted_d), so that the rows can be appended to it.

The key columns (view, parent, action type, action, node, measured d) are
copied from the team's file. `predicted_d` is this evaluation's one-shot `d_c4`
prediction for the unit from results/v3_single_action/predictions/<split>/<method>/all.csv
(configs/v3_single_action.yaml). A unit the method does not cover has an empty
`predicted_d`. Methods with no prediction file yet are skipped and listed.

Usage, from the repo root:

    python scripts/single_action/export_rows.py [results/single_action_predictions.csv]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
PRED_ROOT = REPO / "results" / "v3_single_action" / "predictions"
OUT = REPO / "results" / "single_action_eval_rows.csv"

VIEW_TO_SPLIT = {
    "Held-out seed": "sa_heldout_seed",
    "New programs": "sa_new_programs",
    "Held-out stage": "sa_heldout_stage",
    "Held-out size": "sa_heldout_size",
    "New family": "sa_new_family",
}
# Our method name -> the name shown in the team's table.
METHODS = {
    "scaling_law": "Scaling law (forkcast_eval)",
    "fewshot_llm": "LLM few-shot, Qwen3-8B, 16 examples (forkcast_eval)",
    "gbdt": "GBDT (forkcast_eval)",
    "lookup": "Lookup (forkcast_eval)",
    # ForkCast (spec section 6.9): the prediction folder is the method name with
    # colons replaced by double underscores.
    "forkcast__effects": "LLM stepwise, Qwen3.5-9B LoRA, four loss changes (forkcast_eval)",
    "forkcast__effects__oneshot": "LLM one-shot, Qwen3.5-9B LoRA, four loss changes (forkcast_eval)",
    "forkcast": "LLM stepwise, Qwen3.5-9B LoRA, full state (forkcast_eval)",
    # The one-shot TabPFN v2 is not exported, because the team's table carries
    # TabPFN-3.5. The stepwise TabPFN is a method of its own: its one-shot rows
    # are its rollout from the measured root, one step for a single action.
    "tabpfn__stepwise": "TabPFN stepwise, v2 regressor, one-step world model (forkcast_eval)",
}


def main(path: str) -> None:
    team = pd.read_csv(path)
    keys = team.drop_duplicates(["view", "node"])[["view", "parent", "action_type", "action", "node", "measured_d"]]
    rows = []
    skipped = []
    for method, shown in METHODS.items():
        for view, split in VIEW_TO_SPLIT.items():
            pred_path = PRED_ROOT / split / method / "all.csv"
            if not pred_path.is_file():
                skipped.append(f"{method} {split}")
                continue
            p = pd.read_csv(pred_path, dtype={"unit_id": str})
            p = p[(p["target"] == "d_c4") & (p["mode"] == "one_shot")]
            p = p.set_index("unit_id")
            k = keys[keys["view"] == view].copy()
            k["method"] = shown
            pred = p.reindex(k["node"].astype(str))
            k["predicted_d"] = pred["pred"].where(pred["available"].fillna(False).astype(bool)).to_numpy()
            rows.append(k)
    if not rows:
        raise SystemExit("no prediction files under " + str(PRED_ROOT))
    out = pd.concat(rows)[["view", "method", "parent", "action_type", "action", "node", "measured_d", "predicted_d"]]
    out["predicted_d"] = out["predicted_d"].round(4)
    out = out.sort_values(["method", "view", "parent", "node"], kind="stable")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    cov = out.assign(ok=out["predicted_d"].notna()).groupby(["method", "view"])["ok"].agg(["sum", "size"])
    print(f"wrote {OUT.relative_to(REPO)}: {len(out)} rows")
    print(cov.to_string())
    if skipped:
        print("no prediction file yet:", ", ".join(skipped))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(REPO / "results" / "single_action_predictions.csv"))
