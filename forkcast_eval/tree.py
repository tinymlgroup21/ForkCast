"""Reconstruct the tree of every parent from the unit paths and check it
against node.json (spec section 2.4).

The tree of one parent is the union of the `path` lists of its registered
units. The source of `path[0]` is the root. The source of `path[k]` is
`path[k-1]`. Every destination has exactly one source and one action.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .loader import Loader
from .registry import Registry, Unit
from .util import action_json

ROOT = "root"


class TreeError(RuntimeError):
    pass


@dataclass
class Edge:
    parent: str
    src: str
    dst: str
    k: int
    action: dict
    prefix: list[dict]


@dataclass
class Tree:
    parent: str
    edges: dict[str, Edge] = field(default_factory=dict)
    children: dict[str, list[str]] = field(default_factory=dict)
    units_through: dict[str, list[str]] = field(default_factory=dict)
    endpoint_unit: dict[str, str] = field(default_factory=dict)

    @property
    def nodes(self) -> list[str]:
        """Nodes in depth order, then by id. The root is not included."""
        return sorted(self.edges, key=lambda n: (self.edges[n].k, n))

    def source(self, node_id: str) -> str:
        return self.edges[node_id].src

    def depth(self, node_id: str) -> int:
        return self.edges[node_id].k

    def prefix(self, node_id: str) -> list[dict]:
        return self.edges[node_id].prefix

    def path_to(self, node_id: str) -> list[str]:
        path = []
        while node_id != ROOT:
            path.append(node_id)
            node_id = self.edges[node_id].src
        return list(reversed(path))


def build_tree(parent: str, units: list[Unit]) -> Tree:
    tree = Tree(parent=parent)
    for unit in units:
        if unit.parent != parent:
            raise TreeError(f"unit {unit.unit_id} belongs to {unit.parent}, not {parent}")
        src = ROOT
        for k, (node_id, action) in enumerate(zip(unit.path, unit.program), start=1):
            prefix = list(unit.program[:k])
            edge = tree.edges.get(node_id)
            if edge is None:
                tree.edges[node_id] = Edge(
                    parent=parent, src=src, dst=node_id, k=k, action=action, prefix=prefix
                )
                tree.children.setdefault(src, []).append(node_id)
            else:
                if edge.src != src:
                    raise TreeError(
                        f"node {node_id} has two sources: {edge.src} and {src}"
                    )
                if action_json(edge.action) != action_json(action):
                    raise TreeError(f"node {node_id} has two actions")
            tree.units_through.setdefault(node_id, []).append(unit.unit_id)
            src = node_id
        tree.endpoint_unit[unit.unit_id] = unit.unit_id
    for lst in tree.children.values():
        lst.sort()
    return tree


def build_trees(registry: Registry, parents: list[str]) -> dict[str, Tree]:
    return {p: build_tree(p, registry.units_by_parent.get(p, [])) for p in parents}


def _is_hf_snapshot(path: str) -> bool:
    """A released checkpoint: a Hugging Face snapshot, or the converted copy of
    one (`.../converted/<parent>`, protocol.md section 5, DataDecide and others)."""
    return "/snapshots/" in path or "models--" in path or "/converted/" in path


def check_node_parent_paths(tree: Tree, loader: Loader) -> list[dict]:
    """Compare node.json["parent"] with the tree source of every visible node.

    Returns one dict per violation. Sealed nodes and nodes without a folder are
    skipped. The expected count on the real data is zero.
    """
    violations = []
    registry = loader.registry
    for node_id in tree.nodes:
        if registry.is_sealed_node(node_id):
            continue
        record = loader.node(tree.parent, node_id)
        if record is None or record.node is None:
            continue
        declared = str(record.node.get("parent", ""))
        src = tree.source(node_id)
        if src == ROOT:
            ok = _is_hf_snapshot(declared)
        else:
            ok = declared.rstrip("/").endswith(f"/{src}/ckpt")
        if not ok:
            violations.append(
                {"parent": tree.parent, "node": node_id, "expected_src": src, "declared": declared}
            )
    return violations
