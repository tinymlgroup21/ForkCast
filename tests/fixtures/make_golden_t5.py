"""Write the golden predicted blocks of T5 and T5b on the fixture:

    tests/fixtures/golden_t5_predicted.md    blocks `predicted` and `predicted omega` of T5
    tests/fixtures/golden_t5b_predicted.md   block `predicted` of T5b

The methods are `parent_copy` and `action_mean` on `heldout_seed` and every
`loso` fold, so the best full-coverage method is chosen on `loso`. The files
were first written from commit c455162, before the predicted blocks moved into
a function and gained the named methods, so that the test can show the blocks
of the best method render byte-identically. Rerun only when that rendering is
meant to change. Run from the repo root after make_synthetic.py.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(HERE))

from conftest import FIXTURE_ROOT, fixture_config_dict  # noqa: E402

from forkcast_eval import noise as N  # noqa: E402
from forkcast_eval.loader import Loader  # noqa: E402
from forkcast_eval.methods.base import run_method  # noqa: E402
from forkcast_eval.registry import load_registry  # noqa: E402
from forkcast_eval.splits import build_splits, read_manifest, write_splits  # noqa: E402
from forkcast_eval.tables.render import Table, render_markdown  # noqa: E402
from forkcast_eval.tables_build import build_tables, write_build_outputs  # noqa: E402

SPLITS_YAML = REPO / "tests" / "fixtures" / "splits_synthetic.yaml"
METHODS = ("parent_copy", "action_mean")
META = {"written_utc": "", "label_version": "", "unit_table_hash": "", "splits_manifest_hash": ""}
T5_BLOCKS = ("predicted", "predicted omega")
T5B_BLOCKS = ("predicted",)


def setup_results(results: Path) -> dict:
    """A fixture results root with the methods of the golden files on `heldout_seed` and `loso`."""
    cfg = fixture_config_dict(FIXTURE_ROOT, results, splits={"config": str(SPLITS_YAML)},
                              noise={"triple_draws": 1000, "bootstrap_resamples": 200})
    registry = load_registry(cfg)
    loader = Loader(cfg, registry)
    built = build_tables(cfg, registry, loader)
    write_build_outputs(cfg, built)
    write_splits(cfg, build_splits(cfg, built.unit_table), built.unit_table)
    N.run_noise(cfg, registry, loader)
    run_methods(cfg)
    return cfg


def run_methods(cfg: dict) -> None:
    manifest, _ = read_manifest(cfg)
    for method in METHODS:
        run_method(cfg, method, "heldout_seed", "all")
        for fold in sorted(manifest["loso"]):
            run_method(cfg, method, "loso", fold)


def blocks_markdown(table: Table, blocks: tuple[str, ...]) -> str:
    """The Markdown of some blocks of a table, from the first block heading on."""
    sub = Table(name=table.name, title=table.title, block_titles={b: t for b, t in table.block_titles.items() if b in blocks})
    sub.cells = [c for c in table.cells if c.block in blocks]
    md = render_markdown(sub, META)
    return md[md.index("## "):]


def main() -> None:
    from forkcast_eval.tables.t5_order import build_t5, build_t5b

    with tempfile.TemporaryDirectory() as tmp:
        cfg = setup_results(Path(tmp))
        (HERE / "golden_t5_predicted.md").write_text(blocks_markdown(build_t5(cfg), T5_BLOCKS))
        (HERE / "golden_t5b_predicted.md").write_text(blocks_markdown(build_t5b(cfg), T5B_BLOCKS))
    print("wrote golden_t5_predicted.md and golden_t5b_predicted.md")


if __name__ == "__main__":
    main()
