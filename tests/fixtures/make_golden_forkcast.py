"""Write the ForkCast golden files (build prompt section 4, encoding tests):

    tests/fixtures/golden_forkcast_record.txt   the state record of one fixture root
    tests/fixtures/golden_forkcast_prompt.txt   the prompt of the last step of one program, whose
                                                source is an internal node (no accuracies)
    tests/fixtures/golden_forkcast_change.txt   the full change record of that transition, whose
                                                destination is quantized (no state fields)
    tests/fixtures/golden_forkcast_oneshot_program.txt   the Program block of that unit (one-shot variants)
    tests/fixtures/golden_forkcast_oneshot_prompt.txt    the one-shot prompt of that unit
    tests/fixtures/golden_forkcast_oneshot_change.txt    the endpoint change record of that unit from its root

Run from the repo root after make_synthetic.py. The fixture unit is the
`sparsegpt 0.5 then lora 16 then gptq 4` anchor on fakeia-10m-seed1@step100.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(HERE))

import make_synthetic as S  # noqa: E402
from conftest import fixture_config_dict  # noqa: E402

from forkcast_eval.loader import Loader  # noqa: E402
from forkcast_eval.methods import forkcast_text as T  # noqa: E402
from forkcast_eval.methods.forkcast import ForkCast  # noqa: E402
from forkcast_eval.registry import load_registry  # noqa: E402
from forkcast_eval.tables_build import build_tables, model_cards  # noqa: E402

PARENT = "fakeia-10m-seed1@step100"
PROGRAM = ["sgpt50", "lora16", "gptq4"]


def golden_texts() -> dict[str, str]:
    root = HERE / "synthetic"
    cfg = fixture_config_dict(root, Path(tempfile.mkdtemp()), splits={"config": str(HERE / "splits_synthetic.yaml")})
    registry = load_registry(cfg)
    loader = Loader(cfg, registry)
    built = build_tables(cfg, registry, loader)
    units, trans = built.unit_table, built.transition_table
    method = ForkCast({}, "")
    method.model_cards = model_cards(loader, loader.parents_with_folder)
    method.acc0 = method._acc0_map(units)
    cards = method._cards()
    unit = units[units["unit_id"] == S.node_id(PARENT, PROGRAM)].iloc[0]
    record = T.state_record(T.record_from_root(unit, cards[PARENT]))
    last = trans[trans["dst_node"] == S.node_id(PARENT, PROGRAM)].iloc[0]
    example = method.examples(trans[trans["edge_id"] == last["edge_id"]], cards)[0]
    prefix = json.loads(last["prefix_json"])
    prompt = T.prompt_text(T.record_from_source(last, cards[PARENT], prefix[:-1], acc=method.acc0[PARENT]), prefix[-1])
    assert example["prompt"] == prompt
    oneshot = ForkCast({}, "oneshot")
    oneshot.model_cards = method.model_cards
    program = json.loads(unit["program_json"])
    os_prompt = T.oneshot_prompt_text(T.record_from_root(unit, cards[PARENT]), program)
    os_example = oneshot.unit_examples(units[units["unit_id"] == unit["unit_id"]], cards)[0]
    assert os_example["prompt"] == os_prompt
    return {"golden_forkcast_record.txt": record, "golden_forkcast_prompt.txt": prompt, "golden_forkcast_change.txt": example["target"],
            "golden_forkcast_oneshot_program.txt": T.program_text(program), "golden_forkcast_oneshot_prompt.txt": os_prompt,
            "golden_forkcast_oneshot_change.txt": os_example["target"]}


def main() -> int:
    for name, text in golden_texts().items():
        (HERE / name).write_text(text)
        print(f"wrote {HERE / name} ({len(text)} characters)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
