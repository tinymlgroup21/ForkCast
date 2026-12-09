"""Split tests (spec sections 4 and 14, splits area)."""

from __future__ import annotations

import json

import numpy as np
import pytest

import make_synthetic as S
from conftest import REPO_ROOT, fixture_config_dict
from forkcast_eval import splits as SP
from forkcast_eval.tableio import read_parquet

SPLITS_YAML = REPO_ROOT / "tests" / "fixtures" / "splits_synthetic.yaml"


@pytest.fixture(scope="module")
def split_config(fixture_root, tmp_path_factory):
    return fixture_config_dict(fixture_root, tmp_path_factory.mktemp("splits"), splits={"config": str(SPLITS_YAML)})


@pytest.fixture(scope="module")
def folds(split_config, unit_table):
    return SP.build_splits(split_config, unit_table)


def _ids(unit_table, **conditions):
    mask = SP.base_mask(unit_table)
    for col, value in conditions.items():
        mask &= unit_table[col].isin(value) if isinstance(value, list) else (unit_table[col] == value)
    return sorted(unit_table.loc[mask, "unit_id"])


def test_filters(unit_table):
    seed1 = SP.apply_filter(unit_table, {"family": S.FAMILY, "seed": 1})
    assert seed1.sum() == len(unit_table[(unit_table["family"] == S.FAMILY) & (unit_table["seed"] == 1)])
    union = SP.apply_filter(unit_table, [{"family": S.FAMILY, "seed": {"not_in": [1]}}, {"family": {"not_in": [S.FAMILY]}}])
    assert union.sum() == len(unit_table) - seed1.sum()
    assert not SP.apply_filter(unit_table, {"seed": {"not_in": [1]}})[unit_table["seed"].isna()].any()
    with pytest.raises(SP.SplitError):
        SP.apply_filter(unit_table, {"no_such_column": 1})


def test_every_split_present(folds):
    assert set(folds) == {"heldout_seed", "new_programs", "new_programs_other", "heldout_stage", "heldout_stage_b", "heldout_size", "new_family", "loso"}
    assert set(folds["loso"]) == {"seed1", "seed2"}
    for name in folds:
        if name != "loso":
            assert set(folds[name]) == {"all"}


def test_invariants(unit_table, folds):
    assert SP.check_folds(unit_table, folds) == []


def test_sides_match_direct_filters(unit_table, folds):
    f = folds["heldout_seed"]["all"]
    assert f.train_units == _ids(unit_table, family=S.FAMILY, seed=1)
    assert f.score_units == _ids(unit_table, family=S.FAMILY, seed=2)
    assert f.main_units == sorted(set(f.score_units) & set(unit_table.loc[~unit_table["tag_cpt"], "unit_id"]))
    assert f.counts["score_parents"] == 4 and f.counts["train_parents"] == 4
    assert f.counts["cpt_units"] == 3 * 4
    size = folds["heldout_size"]["all"]
    assert size.score_units == _ids(unit_table, size_label="20m")
    fam = folds["new_family"]["all"]
    assert fam.score_units == _ids(unit_table, family=S.OTHER_FAMILY)
    assert fam.counts["score_parents"] == 1


def test_no_sealed_or_magnitude_anywhere(unit_table, folds):
    bad = set(unit_table.loc[unit_table["is_sealed"] | unit_table["tag_magnitude"] | ~unit_table["labelled"], "unit_id"])
    for by_fold in folds.values():
        for f in by_fold.values():
            assert not bad & set(f.train_units) and not bad & set(f.score_units)
            for inner in f.inner_folds:
                assert not bad & set(inner.train_units) and not bad & set(inner.score_units)


def test_stage_variant_adds_exactly_the_otherfam_parent(unit_table, folds):
    a = folds["heldout_stage"]["all"]
    b = folds["heldout_stage_b"]["all"]
    assert a.score_units == b.score_units
    added = set(b.train_units) - set(a.train_units)
    assert set(a.train_units) <= set(b.train_units)
    assert added == set(_ids(unit_table, family=S.OTHER_FAMILY))


def test_loso_folds_partition_the_seeds(unit_table, folds):
    score_sets = [set(f.score_units) for f in folds["loso"].values()]
    assert not (score_sets[0] & score_sets[1])
    assert score_sets[0] | score_sets[1] == set(_ids(unit_table, family=S.FAMILY))
    other = set(_ids(unit_table, family=S.OTHER_FAMILY))
    for f in folds["loso"].values():
        assert other <= set(f.train_units)
        assert f.inner_rule == "seeds" and len(f.inner_folds) == 1
        inner = f.inner_folds[0]
        assert other <= set(inner.train_units) and not (other & set(inner.score_units))
        assert set(inner.score_units) == set(f.train_units) - other


def test_training_target_rule(unit_table, folds):
    """new_programs: val units on seed-1 parents are scored while their parents'
    train units are training units. The scored endpoints are not targets."""
    f = folds["new_programs"]["all"]
    parent = S.SET_PARENT
    swap = S.node_id(parent, ["lora16", "wanda50"])
    assert swap in f.score_units and swap not in f.train_targets
    lora = S.node_id(parent, ["lora16"])
    assert lora in f.train_targets, "shared prefix of a training unit stays a target"
    assert S.node_id(parent, ["wanda50", "lora16"]) in f.train_targets
    sealed = S.node_id(parent, ["sgpt50"])
    assert sealed in f.train_targets, "a sealed internal node is on training paths; the transition filter removes it"
    assert set(f.train_targets) >= {n for uid in f.train_units for n in json.loads(unit_table.set_index('unit_id').loc[uid, 'path_json'])} - set(f.score_units)


def test_training_transitions_exclude_sealed(transition_table, folds):
    f = folds["heldout_seed"]["all"]
    tt = SP.training_transitions(transition_table, f)
    assert len(tt) > 0
    assert not tt["dst_sealed"].any() and not tt["src_sealed"].any() and tt["dst_labelled"].all()
    assert set(tt["dst_node"]) <= set(f.train_targets)
    score_parents = set(folds["heldout_seed"]["all"].score_units)
    assert not set(tt["dst_node"]) & score_parents


def test_strata_and_unit_level_inner_folds(unit_table, folds):
    f = folds["new_programs"]["all"]
    assert f.inner_rule == "units"
    by_id = unit_table.set_index("unit_id")
    assert set(f.strata) == set(f.main_units)
    assert f.counts["strata"]["new"] == 4, "the swapped program is val on every fakeia parent"
    for uid, stratum in f.strata.items():
        assert stratum == ("seen" if by_id.loc[uid, "program_seen_any"] else "new")
    assert len(f.inner_folds) == 5
    inner_score = set()
    for inner in f.inner_folds:
        assert (by_id.loc[inner.score_units, "split"] == "train").all()
        assert set(inner.strata) == set(inner.score_units)
        inner_score |= set(inner.score_units)
    assert inner_score == set(f.train_units)
    assert not inner_score & set(f.score_units)
    other = folds["new_programs_other"]["all"]
    assert other.score_units == _ids(unit_table, family=S.OTHER_FAMILY, split="val")
    assert other.counts["strata"] == {"seen": 1}


def test_parent_level_inner_folds_follow_the_permutation(unit_table, folds):
    f = folds["heldout_seed"]["all"]
    parents = sorted(unit_table.loc[unit_table["unit_id"].isin(f.train_units), "parent"].unique())
    perm = np.random.default_rng(0).permutation(len(parents))
    fold_of = {parents[i]: pos % 5 for pos, i in enumerate(perm)}
    by_id = unit_table.set_index("unit_id")
    assert len(f.inner_folds) == 4, "four training parents give four non-empty inner folds"
    for inner in f.inner_folds:
        held_parents = set(by_id.loc[inner.score_units, "parent"])
        assert held_parents == {p for p, k in fold_of.items() if k == inner.index}
        assert not held_parents & set(by_id.loc[inner.train_units, "parent"])


def test_candidate_set_counts(folds):
    f = folds["heldout_seed"]["all"]
    # Each seed-2 fakeia parent has three main sets of size 3 (0|4, 0.5|16, 0.5|4).
    assert f.counts["sets_ge3"] == 12 and f.counts["units_in_sets_ge3"] == 36


def test_manifest_hash_stable(split_config, unit_table, folds, tmp_path):
    manifest = SP.manifest_from_folds(folds)
    h1 = SP.manifest_hash(manifest)
    again = SP.build_splits(split_config, unit_table)
    assert SP.manifest_hash(SP.manifest_from_folds(again)) == h1
    cfg = dict(split_config, results_root=str(tmp_path))
    report = SP.write_splits(cfg, folds, unit_table)
    assert report["splits_manifest_hash"] == h1 and report["problems"] == []
    loaded, h2 = SP.read_manifest(cfg)
    assert h2 == h1 and loaded["heldout_seed"]["all"]["counts"] == f_counts(folds)


def f_counts(folds):
    return folds["heldout_seed"]["all"].counts


def test_overlap_is_an_error(unit_table):
    with pytest.raises(SP.SplitError, match="both sides"):
        SP.build_fold(unit_table, "bad", "all", {"train": {"family": S.FAMILY}, "score": {"family": S.FAMILY, "seed": 1}}, "parents")


def test_sealed_tier_definitions_build_only_on_request(split_config, unit_table):
    folds = SP.build_splits(split_config, unit_table, include_sealed=True)
    assert "sealed_test_A" in folds
    f = folds["sealed_test_A"]["all"]
    assert f.score_units == [], "sealed units are never labelled in the visible copy"
    assert set(f.train_units) == set(_ids(unit_table, split=["train", "val"]))


def test_run_build_splits_from_parquet(split_config, built, tmp_path):
    from forkcast_eval.tables_build import write_build_outputs

    cfg = dict(split_config, results_root=str(tmp_path))
    write_build_outputs(cfg, built)
    report = SP.run_build_splits(cfg)
    assert report["problems"] == [] and "count_differences" not in report
    assert (tmp_path / "data" / "splits.json").is_file()
    units = read_parquet(tmp_path / "data" / "unit_table.parquet")
    assert SP.manifest_hash(SP.manifest_from_folds(SP.build_splits(cfg, units))) == report["splits_manifest_hash"]
