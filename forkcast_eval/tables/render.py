"""CSV and Markdown writers for every table (spec section 9, first paragraph).

A table is a list of cells. Each cell has a block, a row and a column label, a
value with an optional interval, counts, coverage, the config hash of the
prediction file it came from and a status. The CSV is long format, one row per
cell. The Markdown renders one grid per block. The sidecar `.meta.json` holds
the provenance keys of section 7.2.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ..config import config_hash, results_root
from ..tableio import Schema, apply_schema, write_csv
from ..util import git_commit, package_versions, utc_now

STATUSES = ("ok", "no_method_output", "no_data", "insufficient_sets", "too_few_parents", "sealed")

CELL_SCHEMA: Schema = [
    ("block", "str"), ("row", "str"), ("column", "str"), ("value", "float"), ("ci_low", "float"),
    ("ci_high", "float"), ("n_units", "Int64"), ("n_parents", "Int64"), ("n_sets", "Int64"),
    ("coverage", "str"), ("config_hash", "str"), ("status", "str"), ("text", "str"),
]


@dataclass
class Cell:
    block: str
    row: str
    column: str
    value: float = float("nan")
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    n_units: int | None = None
    n_parents: int | None = None
    n_sets: int | None = None
    coverage: str = ""
    config_hash: str = ""
    status: str = "ok"
    text: str = ""
    kind: str = "float"  # float, count, or text

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status}")


@dataclass
class Table:
    name: str
    title: str
    cells: list[Cell] = field(default_factory=list)
    header: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    block_titles: dict[str, str] = field(default_factory=dict)
    # When set, a cell with status `too_few_parents`, a finite value and at least
    # this many parents shows its point value without an interval (T8 only).
    show_few_parents: int | None = None

    def add(self, cell: Cell) -> None:
        self.cells.append(cell)


def _fmt_number(value: float, kind: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if kind == "count":
        return f"{int(round(value)):,}"
    if abs(value) >= 100:
        return f"{value:,.1f}"
    return f"{value:.4f}"


def _few_parents_shown(cell: Cell, show_few_parents: int | None) -> bool:
    return (show_few_parents is not None and cell.status == "too_few_parents" and cell.kind == "float"
            and cell.value is not None and math.isfinite(cell.value)
            and cell.n_parents is not None and cell.n_parents >= show_few_parents)


def cell_text(cell: Cell, show_few_parents: int | None = None) -> str:
    """The text of a cell. `show_few_parents` is the table's setting of that name."""
    if _few_parents_shown(cell, show_few_parents):
        detail = f"{cell.n_parents} parents, no interval" + (f", {cell.coverage}" if cell.coverage else "")
        return f"{_fmt_number(cell.value, cell.kind)} ({detail})"
    if cell.status != "ok":
        return f"n/a ({cell.status})"
    if cell.kind == "text" or cell.text:
        return cell.text
    text = _fmt_number(cell.value, cell.kind)
    if not (math.isnan(cell.ci_low) and math.isnan(cell.ci_high)):
        text += f" [{_fmt_number(cell.ci_low, cell.kind)}, {_fmt_number(cell.ci_high, cell.kind)}]"
    if cell.coverage:
        text += f" ({cell.coverage})"
    return text


def _ordered(values: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for v in values:
        seen.setdefault(v, None)
    return list(seen)


def render_markdown(table: Table, meta: dict[str, Any]) -> str:
    lines = [f"# {table.title}", ""]
    lines.append(f"Table `{table.name}`. Written {meta['written_utc']}. Label version {meta['label_version']}. "
                 f"Unit table hash `{meta.get('unit_table_hash', '')[:12]}`. Splits manifest hash `{meta.get('splits_manifest_hash', '')[:12]}`.")
    lines.append("")
    if table.header:
        lines.extend(f"- {line}" for line in table.header)
        lines.append("")
    blocks = _ordered([c.block for c in table.cells])
    for block in blocks:
        cells = [c for c in table.cells if c.block == block]
        rows = _ordered([c.row for c in cells])
        cols = _ordered([c.column for c in cells])
        lines.append(f"## {table.block_titles.get(block, block)}")
        lines.append("")
        lines.append("| " + " | ".join([""] + cols) + " |")
        lines.append("|" + "---|" * (len(cols) + 1))
        lookup = {(c.row, c.column): c for c in cells}
        for row in rows:
            parts = [row]
            for col in cols:
                c = lookup.get((row, col))
                parts.append(cell_text(c, table.show_few_parents) if c is not None else "")
            lines.append("| " + " | ".join(parts) + " |")
        lines.append("")
    if table.notes:
        lines.append("## Notes")
        lines.append("")
        lines.extend(f"- {n}" for n in table.notes)
        lines.append("")
    return "\n".join(lines)


def table_meta(config: dict, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "written_utc": utc_now(),
        "label_version": config["labels"]["version"],
        "config_hash": config_hash(config),
        "git_commit": git_commit(config.get("repo_root")),
        "package_versions": package_versions(),
        "seed": config["seed"],
        "registry_sha256": {},
        "unit_table_hash": "",
        "splits_manifest_hash": "",
        "prediction_config_hashes": [],
    }
    data_dir = results_root(config) / "data"
    report = data_dir / "build_report.json"
    if report.is_file():
        with open(report) as f:
            r = json.load(f)
        meta["registry_sha256"] = r["meta"].get("registry_sha256", {})
        meta["unit_table_hash"] = r["meta"].get("unit_table_hash", "")
    splits_report = data_dir / "splits_report.json"
    if splits_report.is_file():
        with open(splits_report) as f:
            meta["splits_manifest_hash"] = json.load(f).get("splits_manifest_hash", "")
    if extra:
        meta.update(extra)
    return meta


def write_table(config: dict, table: Table, extra_meta: dict[str, Any] | None = None, out_dir: str | Path | None = None) -> dict[str, str]:
    """Write the CSV, the Markdown and the sidecar, to `<results_root>/tables` unless `out_dir` is given."""
    out_dir = results_root(config) / "tables" if out_dir is None else Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = table_meta(config, extra_meta)
    rows = [{k: getattr(c, k) for k, _ in CELL_SCHEMA} for c in table.cells]
    for row, cell in zip(rows, table.cells):
        row["text"] = cell_text(cell, table.show_few_parents)
    df = apply_schema(rows, CELL_SCHEMA) if rows else apply_schema(pd.DataFrame(columns=[c for c, _ in CELL_SCHEMA]), CELL_SCHEMA)
    csv_path = out_dir / f"{table.name}.csv"
    write_csv(df, csv_path, CELL_SCHEMA)
    md_path = out_dir / f"{table.name}.md"
    md_path.write_text(render_markdown(table, meta))
    meta_path = out_dir / f"{table.name}.meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    return {"csv": str(csv_path), "md": str(md_path), "meta": str(meta_path)}
