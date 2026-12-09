"""Write tests/fixtures/golden_prompt.txt: the few-shot prompt of one fixture unit
(spec section 14, few-shot area). Run from the repo root after make_synthetic.py."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(HERE))

import make_synthetic as S  # noqa: E402
from conftest import fixture_config_dict  # noqa: E402

from forkcast_eval import predictions as P  # noqa: E402
from forkcast_eval.loader import Loader  # noqa: E402
from forkcast_eval.methods import fewshot_llm as FS  # noqa: E402
from forkcast_eval.registry import load_registry  # noqa: E402
from forkcast_eval.splits import build_splits  # noqa: E402
from forkcast_eval.tables_build import build_tables, model_cards  # noqa: E402


def main() -> int:
    root = HERE / "synthetic"
    cfg = fixture_config_dict(root, Path(tempfile.mkdtemp()), splits={"config": str(HERE / "splits_synthetic.yaml")})
    registry = load_registry(cfg)
    loader = Loader(cfg, registry)
    built = build_tables(cfg, registry, loader)
    units, trans = built.unit_table, built.transition_table
    fold = build_splits(cfg, units)["heldout_seed"]["all"]
    method = FS.FewShotLLM({"k": 16})
    method.model_cards = model_cards(loader, loader.parents_with_folder)
    method.fit(P.fit_view(units, fold.train_units), trans.iloc[:0], cfg, np.random.default_rng(0))
    score, _ = P.predict_view(units, trans, fold.main_units, "one_shot")
    unit = score[(score["parent"] == "fakeia-10m-seed2@step100") & (score["program_json"] == S.program_json(["sgpt50", "gptq4"]))].iloc[0]
    text = method.prompts_for(score.loc[[unit.name]])[unit["unit_id"]]
    (HERE / "golden_prompt.txt").write_text(text)
    print(f"wrote {HERE / 'golden_prompt.txt'} ({len(text)} characters, unit {unit['unit_id']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
