"""Few-shot prompt builder and parser (spec sections 6.7 and 14)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import make_synthetic as S
from conftest import REPO_ROOT
from forkcast_eval import predictions as P
from forkcast_eval.methods import fewshot_llm as FS
from forkcast_eval.tables_build import model_cards

GOLDEN = REPO_ROOT / "tests" / "fixtures" / "golden_prompt.txt"


def test_program_text():
    assert FS.program_text([S.ACTIONS["wanda50"], S.ACTIONS["lora16"], S.ACTIONS["gptq4"]]) == "prune wanda 0.5 then train lora rank 16 budget 1 then quant gptq 4 bit"
    assert FS.action_text(S.ACTIONS["sgpt24"]) == "prune sparsegpt 2:4"
    assert FS.action_text(S.ACTIONS["ft01"]) == "train ft r 0.1 budget 1"
    assert FS.action_text(S.ACTIONS["cpt"]) == "train cpt budget 1"


def test_parser_strict():
    good = json.dumps({"d_c4": 0.1, "d_fwe": 0.09, "d_wiki26": 0.11, "d_wikitext": 0.13, "q10_c4": 0.05, "q90_c4": 0.2})
    assert FS.parse_response(good) == {"d_c4": 0.1, "d_fwe": 0.09, "d_wiki26": 0.11, "d_wikitext": 0.13, "q10_c4": 0.05, "q90_c4": 0.2}
    assert FS.parse_response("  " + good + "\n") is not None
    assert FS.parse_response("The effect is 0.1") is None, "not JSON"
    assert FS.parse_response(json.dumps({"d_c4": 0.1, "d_fwe": 0.09, "d_wiki26": 0.11, "d_wikitext": 0.13})) is None, "missing keys"
    assert FS.parse_response(json.dumps({"d_c4": "0.1", "d_fwe": 0.09, "d_wiki26": 0.11, "d_wikitext": 0.13, "q10_c4": 0.0, "q90_c4": 0.2})) is None, "string value"
    assert FS.parse_response(json.dumps({"d_c4": 0.1, "d_fwe": 0.09, "d_wiki26": 0.11, "d_wikitext": 0.13, "q10_c4": 0.5, "q90_c4": 0.2})) is None, "inverted interval"
    assert FS.parse_response(json.dumps({"d_c4": 0.1, "d_fwe": 0.09, "d_wiki26": 0.11, "d_wikitext": 0.13, "q10_c4": 0.0, "q90_c4": 0.2, "extra": 1})) is None


def _method_and_views(pipeline, unit_table, transition_table, loader):
    manifest = json.load(open(f"{pipeline['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    method = FS.FewShotLLM({"k": 16})
    method.model_cards = model_cards(loader, loader.parents_with_folder)
    method.fit(P.fit_view(unit_table, manifest["train_units"]), transition_table.iloc[:0], pipeline, np.random.default_rng(0))
    score, _ = P.predict_view(unit_table, transition_table, manifest["main_units"], "one_shot")
    return method, score


def test_retrieval_tiers(pipeline, unit_table, transition_table, loader):
    method, score = _method_and_views(pipeline, unit_table, transition_table, loader)
    unit = score[score["program_json"] == S.program_json(["wanda50", "lora16"])].iloc[0]
    ex = FS.retrieve_examples(unit, method.train_units, 16)
    assert len(ex) == 16
    same = ex["program_json"] == unit["program_json"]
    assert same.iloc[:4].all(), "tier 1: the same program on the four seed-1 parents comes first"
    last = json.dumps(S.ACTIONS["lora16"], sort_keys=True)
    rest = ex[~same]
    assert all(json.loads(pj)[-1] == json.loads(last) for pj in rest["program_json"].iloc[:4]), "tier 2 and 3: same last action"
    assert not set(ex["unit_id"]) & set(score["unit_id"]), "no score unit in a prompt"


def test_golden_prompt(pipeline, unit_table, transition_table, loader):
    method, score = _method_and_views(pipeline, unit_table, transition_table, loader)
    unit = score[(score["parent"] == "fakeia-10m-seed2@step100") & (score["program_json"] == S.program_json(["sgpt50", "gptq4"]))].iloc[0]
    prompts = method.prompts_for(score.loc[[unit.name]])
    text = prompts[unit["unit_id"]]
    assert text.startswith("System: " + FS.TASK_STATEMENT)
    assert "Query program: prune sparsegpt 0.5 then quant gptq 4 bit" in text
    assert text.count("program:") == 16 + 1
    assert "stage fraction" not in text, "history off by default"
    assert GOLDEN.is_file(), "run tests/fixtures/make_golden_prompt.py to create the golden file"
    assert text == GOLDEN.read_text()


def test_history_variant_adds_fields(pipeline, unit_table, transition_table, loader):
    manifest = json.load(open(f"{pipeline['results_root']}/data/splits.json"))["heldout_seed"]["all"]
    method = FS.FewShotLLM({"k": 4}, "with_history")
    method.model_cards = model_cards(loader, loader.parents_with_folder)
    method.fit(P.fit_view(unit_table, manifest["train_units"]), transition_table.iloc[:0], pipeline, np.random.default_rng(0))
    score, _ = P.predict_view(unit_table, transition_table, manifest["main_units"][:2], "one_shot")
    text = next(iter(method.prompts_for(score).values()))
    assert "stage fraction:" in text and "tokens seen:" in text and text.count("program:") == 5


def test_build_prompts_writes_files_and_no_prediction_file(pipeline, tmp_path):
    import shutil

    cfg = dict(pipeline, results_root=str(tmp_path))
    shutil.copytree(f"{pipeline['results_root']}/data", tmp_path / "data")
    info = FS.build_prompts(cfg, "heldout_seed", "all")
    files = list((tmp_path / "prompts" / "heldout_seed" / "fewshot_llm" / "all").glob("*.txt"))
    assert info["prompts"] == len(files) > 0
    assert not (tmp_path / "predictions").exists()
