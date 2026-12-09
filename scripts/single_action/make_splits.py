"""Write configs/splits_single_action.yaml: the five held-out views of the team's
single-action table (results/single_action.md) as splits of this evaluation.

The score side of each split is the exact unit list of the team's per-unit
prediction file, so that both evaluations compare on the same units. The
training side follows the view's rule as the table describes it (held-out seed,
stage, size and family as in configs/splits_v3.yaml; new programs trains on
every other labelled unit). These lists include magnitude-pruning units, which
the spec's splits leave out, so the config that uses this file sets
`splits.include_magnitude: true` (build log, label version v3, single-action rows).

Usage, from the repo root:

    python scripts/single_action/make_splits.py [results/single_action_predictions.csv]
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "configs" / "splits_single_action.yaml"

VIEWS = {
    "Held-out seed": ("sa_heldout_seed", {"family": "pythia", "seed": [1, 2, 3, 4, 5]}, "parents"),
    # Its training side has val units too, so the inner folds go by parent.
    "New programs": ("sa_new_programs", None, "parents"),
    "Held-out stage": ("sa_heldout_stage", {"family": "pythia", "seed": [1, 2, 3, 4, 5, 6], "stage": ["step4000", "step16000", "step64000"]}, "parents"),
    "Held-out size": ("sa_heldout_size", {"family": "pythia", "seed": [1, 2, 3, 4, 5, 6], "size_label": ["70m", "160m"]}, "parents"),
    "New family": ("sa_new_family", {"family": "pythia", "seed": [1, 2, 3, 4, 5, 6]}, "parents"),
}

HEADER = """# The five held-out views of the team's single-action table
# (results/single_action.md) as splits, written by
# scripts/single_action/make_splits.py from results/single_action_predictions.csv.
# Score side: the exact unit ids of that file (its `node` column). Training side:
# the view's rule. Used by configs/v3_single_action.yaml, which keeps the
# magnitude-pruning units these lists contain (splits.include_magnitude).
"""


def main(path: str) -> None:
    preds = pd.read_csv(path)
    one = preds.drop_duplicates(["view", "node"])
    splits = {}
    for view, (name, train, inner) in VIEWS.items():
        ids = sorted(one.loc[one["view"] == view, "node"].astype(str))
        if not ids:
            raise SystemExit(f"no units for view {view!r} in {path}")
        spec = {
            "train": train if train is not None else {"unit_id": {"not_in": ids}},
            "score": {"unit_id": {"in": ids}},
            "inner": inner,
        }
        splits[name] = spec
    text = yaml.safe_dump({"splits": splits, "folds": {}}, sort_keys=False, default_flow_style=None, width=100)
    OUT.write_text(HEADER + "\n" + text)
    counts = {name: len(spec["score"]["unit_id"]["in"]) for name, spec in splits.items()}
    print(f"wrote {OUT.relative_to(REPO)}: {counts}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(REPO / "results" / "single_action_predictions.csv"))
