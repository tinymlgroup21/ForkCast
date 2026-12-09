"""Feature vector tests (spec sections 3.3 and 14, features area)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import make_synthetic as S
from forkcast_eval import features as F
from forkcast_eval import predictions as P
from forkcast_eval.tables_build import model_cards


@pytest.fixture(scope="module")
def cards(loader, registry):
    return model_cards(loader, loader.parents_with_folder)


def test_widths():
    assert len(F.feature_names("without", "full")) == 193
    assert len(F.feature_names("with", "full")) == 202
    reduced = F.feature_names("without", "reduced")
    assert set(reduced) == {"log10_params_exact", "cur_sparsity_num", "cur_is_nm", "cur_bits", "src.nll_c4"} | set(F.SLOT_COLS) | set(F.SUMMARY_COLS)
    assert len(F.feature_names("with", "reduced")) == len(reduced) + 9
    assert F.variant_modes("reduced:with_history") == ("reduced", "with")
    assert F.variant_modes("") == ("full", "without")
    with pytest.raises(ValueError):
        F.variant_modes("nope")


def test_unit_features_values(unit_table, cards):
    lab = unit_table[unit_table["labelled"]]
    X, names = F.unit_features(lab, cards, "with", "full")
    assert X.shape == (len(lab), 202) and names == F.feature_names("with", "full")
    col = {n: i for i, n in enumerate(names)}
    nan_cols = {names[j] for j in np.flatnonzero(np.isnan(X).any(axis=0))}
    assert nan_cols <= F.MEASURED_COLS, nan_cols
    # the otherfam parent has no tokens seen: history NaN there, finite elsewhere
    other = (lab["parent"] == S.OTHER_PARENT).to_numpy()
    assert np.isnan(X[other, col["h.log10_tokens_seen"]]).all() and np.isfinite(X[~other, col["h.log10_tokens_seen"]]).all()
    three = lab["program_json"] == S.program_json(["sgpt50", "lora16", "gptq4"])
    row = X[three.to_numpy()][0]
    assert row[col["a1.op=prune"]] == 1 and row[col["a1.method=sparsegpt"]] == 1 and row[col["a1.sparsity_num"]] == 0.5
    assert row[col["a2.op=train"]] == 1 and row[col["a2.method=lora"]] == 1 and row[col["a2.rank"]] == 16 and row[col["a2.budget"]] == 1
    assert row[col["a3.op=quant"]] == 1 and row[col["a3.bits"]] == 4
    assert row[col["a4.present"]] == 0 and row[col["a4.bits"]] == 0 and row[col["a4.lr_peak"]] == 0
    assert row[col["n_actions"]] == 3 and row[col["n_prune"]] == 1 and row[col["n_quant"]] == 1 and row[col["n_train"]] == 1
    assert row[col["final_sparsity_num"]] == 0.5 and row[col["final_bits"]] == 4 and row[col["total_budget"]] == 1
    assert row[col["cur_bits"]] == 16 and row[col["cur_sparsity_num"]] == 0, "one-shot features start at the root"
    parent = lab.loc[three, "parent"].iloc[0]
    assert row[col["a2.lr_peak"]] == S.ETA0[S.parent_size(parent)], "lora peak learning rate is eta0"
    ft = lab["program_json"] == S.program_json(["ft01"])
    rft = X[ft.to_numpy()][0]
    assert np.isclose(rft[col["a1.lr_peak"]], S.ETA0[S.parent_size(lab.loc[ft, 'parent'].iloc[0])] * 0.1)
    assert rft[col["a1.r"]] == 0.1 and rft[col["a1.method=ft"]] == 1
    nm = lab["program_json"] == S.program_json(["sgpt24"])
    assert X[nm.to_numpy()][0][col["a1.is_nm"]] == 1 and X[nm.to_numpy()][0][col["final_is_nm"]] == 1
    assert (X[:, col["model_family=gpt_neox"]] + X[:, col["model_family=llama"]] == 1).all()


def test_one_step_equals_one_shot_for_length_one(unit_table, transition_table, cards):
    lab = unit_table[unit_table["labelled"] & (unit_table["n_actions"] == 1)]
    ids = list(lab["unit_id"])
    score, _ = P.predict_view(unit_table, transition_table, ids, "one_shot")
    X1, names = F.unit_features(score, cards, "with", "full")
    edges = transition_table[transition_table["dst_node"].isin(ids)].sort_values("dst_node").reset_index(drop=True)
    assert list(edges["dst_node"]) == list(score["unit_id"])
    X2, names2 = F.transition_features(edges[P.TRANSITION_VIEW_COLUMNS], cards, "with", "full")
    assert names == names2
    for j, name in enumerate(names):
        a, b = X1[:, j], X2[:, j]
        assert np.allclose(a, b, equal_nan=True), name


def test_transition_features_use_the_source_state(unit_table, transition_table, cards):
    parent = S.SET_PARENT
    edge = transition_table[transition_table["dst_node"] == S.node_id(parent, ["wanda50", "lora16"])]
    X, names = F.transition_features(edge[P.TRANSITION_VIEW_COLUMNS], cards, "without", "full")
    col = {n: i for i, n in enumerate(names)}
    row = X[0]
    assert row[col["cur_sparsity_num"]] == 0.5 and row[col["cur_bits"]] == 16, "state before the edge: after wanda 0.5"
    assert row[col["a1.op=train"]] == 1 and row[col["a1.method=lora"]] == 1 and row[col["a2.present"]] == 0
    assert row[col["n_actions"]] == 1 and row[col["final_sparsity_num"]] == 0.5 and row[col["total_budget"]] == 1
    assert np.isclose(row[col["src.nll_c4"]], edge["src.nll_c4"].iloc[0])
    sealed_child = transition_table[transition_table["dst_node"] == S.node_id(parent, ["sgpt50", "gptq4"])]
    Xs, _ = F.transition_features(sealed_child[P.TRANSITION_VIEW_COLUMNS], cards, "without", "full")
    assert np.isnan(Xs[0][col["src.nll_c4"]]) and np.isnan(Xs[0][col["src.probe_nll"]]), "sealed source: measured values NaN"
    assert Xs[0][col["cur_sparsity_num"]] == 0.5, "compression is known from the program"
