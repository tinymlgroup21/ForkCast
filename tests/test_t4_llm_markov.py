"""T4a: the gap over the noise floor, and the Markov test with the LLM (ForkCast with and
without a History block on heldout_seed), on the synthetic fixture with the stub backend."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import pytest

from forkcast_eval.methods import forkcast as FC
from forkcast_eval.methods.base import run_method
from forkcast_eval.tables.t4_markov import LLM_VARIANTS, RATIO_COL, build_t4a
from test_forkcast import StubBackend


@pytest.fixture(scope="module")
def llm_runs(pipeline, tmp_path_factory):
    """A private copy of the pipeline results with forkcast:effects and its history variant on heldout_seed."""
    root = tmp_path_factory.mktemp("t4_llm")
    shutil.copytree(pipeline["results_root"], root, dirs_exist_ok=True)
    # other test modules may have written state-model files into the shared pipeline: keep this copy without them
    for name in ("forkcast", "forkcast__with_history"):
        shutil.rmtree(root / "predictions" / "heldout_seed" / name, ignore_errors=True)
    cfg = dict(pipeline)
    cfg["results_root"] = str(root)
    cfg["methods"] = {"forkcast": {"samples": 5, "inner_eval_units": 6}}
    mp = pytest.MonkeyPatch()
    mp.setattr(FC, "ModelBackend", lambda c: StubBackend("measured"))
    try:
        run_method(cfg, "gbdt", "heldout_seed", "all")
        run_method(cfg, "gbdt:with_history", "heldout_seed", "all")
        run_method(cfg, "forkcast:effects", "heldout_seed", "all")
        run_method(cfg, "forkcast:effects:with_history", "heldout_seed", "all")
    finally:
        mp.undo()
    return cfg


def _cells(table):
    return {(c.block, c.row, c.column): c for c in table.cells}


def test_ratio_is_the_gap_over_the_noise_floor(llm_runs):
    cells = _cells(build_t4a(llm_runs))
    nf = cells[("heldout_seed", "Noise floor", "Without history")].value
    gap = cells[("heldout_seed", "Full state", "Gap, with minus without")]
    ratio = cells[("heldout_seed", "Full state", RATIO_COL)]
    assert gap.status in ("ok", "too_few_parents") and math.isfinite(gap.value) and nf > 0
    assert ratio.status == "ok" and ratio.value == pytest.approx(gap.value / nf)


def test_llm_rows_on_heldout_seed_only(llm_runs):
    cells = _cells(build_t4a(llm_runs))
    effects_row, state_row = "ForkCast effect model (`forkcast:effects`)", "ForkCast state model (`forkcast`)"
    assert set(LLM_VARIANTS) == {effects_row, state_row}
    # both files exist for the effect model: values, gap and ratio
    for col in ("Without history", "With history", "Gap, with minus without", RATIO_COL):
        c = cells[("heldout_seed", effects_row, col)]
        assert math.isfinite(c.value), col
    # the measured stub ignores the History block, so both variants predict the same and the gap is 0
    assert cells[("heldout_seed", effects_row, "Gap, with minus without")].value == pytest.approx(0.0, abs=1e-12)
    # no state-model files in this copy: the row is there, marked as missing output
    for col in ("Without history", "With history", "Gap, with minus without", RATIO_COL):
        assert cells[("heldout_seed", state_row, col)].status == "no_method_output", col
    # no ForkCast rows on any other split
    assert not any(row in LLM_VARIANTS and block != "heldout_seed" for block, row, _ in cells)


def test_history_variant_reads_the_history_block(llm_runs):
    path = Path(llm_runs["results_root"]) / "predictions" / "heldout_seed" / "forkcast__effects__with_history"
    assert path.is_dir() and any(path.glob("*.meta.json"))
