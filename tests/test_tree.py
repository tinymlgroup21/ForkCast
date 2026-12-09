"""Tree reconstruction tests (spec sections 2.4 and 14)."""

from __future__ import annotations

import json
import shutil

import pytest

import make_synthetic as S
from conftest import fixture_config_dict
from forkcast_eval.loader import Loader
from forkcast_eval.registry import Unit, load_registry
from forkcast_eval.tree import ROOT, TreeError, build_tree, build_trees, check_node_parent_paths


def test_tree_matches_generator(registry):
    parent = S.SET_PARENT
    tree = build_tree(parent, registry.units_by_parent[parent])
    expected_edges = {}
    for keys, _ in S.programs_for(parent):
        for i in range(len(keys)):
            prefix = keys[: i + 1]
            src = ROOT if i == 0 else S.node_id(parent, keys[:i])
            expected_edges[S.node_id(parent, prefix)] = (src, i + 1, S.ACTIONS[keys[-0 + i]])
    assert set(tree.edges) == set(expected_edges)
    for dst, (src, k, action) in expected_edges.items():
        edge = tree.edges[dst]
        assert edge.src == src and edge.k == k and edge.action == action
    assert tree.nodes == sorted(tree.edges, key=lambda n: (tree.edges[n].k, n))
    three = S.node_id(parent, ["sgpt50", "lora16", "gptq4"])
    assert tree.path_to(three) == [S.node_id(parent, ["sgpt50"]), S.node_id(parent, ["sgpt50", "lora16"]), three]
    assert tree.prefix(three) == [S.ACTIONS["sgpt50"], S.ACTIONS["lora16"], S.ACTIONS["gptq4"]]


def test_units_through_shared_prefix(registry):
    parent = S.SET_PARENT
    tree = build_tree(parent, registry.units_by_parent[parent])
    sealed = S.node_id(parent, ["sgpt50"])
    through = set(tree.units_through[sealed])
    assert through == {
        S.node_id(parent, ["sgpt50"]),
        S.node_id(parent, ["sgpt50", "gptq4"]),
        S.node_id(parent, ["sgpt50", "lora16", "gptq4"]),
    }


def test_node_json_parents_agree(registry, loader):
    trees = build_trees(registry, loader.parents_with_folder)
    violations = [v for t in trees.values() for v in check_node_parent_paths(t, loader)]
    assert violations == []


def test_inconsistent_copy_is_reported(fixture_root, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(fixture_root, root, ignore=shutil.ignore_patterns("sealed"))
    parent = S.SET_PARENT
    nid = S.node_id(parent, ["wanda50", "lora16"])
    path = root / "v2" / "nodes" / parent / nid / "node.json"
    node = json.loads(path.read_text())
    node["parent"] = "/fake/nodes_v2/other/ckpt"
    path.write_text(json.dumps(node))
    cfg = fixture_config_dict(root, tmp_path / "r")
    reg = load_registry(cfg)
    loader = Loader(cfg, reg)
    tree = build_tree(parent, reg.units_by_parent[parent])
    violations = check_node_parent_paths(tree, loader)
    assert len(violations) == 1 and violations[0]["node"] == nid


def test_conflicting_sources_raise():
    a = Unit("n2", "p", ["n1", "n2"], [S.ACTIONS["wanda50"], S.ACTIONS["lora16"]], "train")
    b = Unit("n2b", "p", ["n0", "n2"], [S.ACTIONS["sgpt50"], S.ACTIONS["lora16"]], "train")
    with pytest.raises(TreeError, match="two sources"):
        build_tree("p", [a, b])
