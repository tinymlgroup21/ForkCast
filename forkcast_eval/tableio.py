"""Typed schemas and a deterministic CSV writer.

Spec sections 3 (column types) and 7.2 (file format): floats by `repr`, NaN
as empty, booleans as `true` or `false`, line ending `\\n`, header row.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

Schema = list[tuple[str, str]]  # (column, kind) with kind in str, float, bool, Int64, int

_KIND_DTYPE = {
    "str": "object",
    "float": "float64",
    "bool": "bool",
    "Int64": "Int64",
    "int": "int64",
}


def columns(schema: Schema) -> list[str]:
    return [c for c, _ in schema]


def _str_series(values: list[str], index=None) -> pd.Series:
    """String column with the installed pandas' default string dtype.

    Absent values are the empty string (spec section 3), never a missing value.
    """
    return pd.Series(values, index=index, dtype="str")


def apply_schema(rows: Iterable[dict] | pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Build a DataFrame with the columns of `schema`, in order, typed."""
    if isinstance(rows, pd.DataFrame):
        df = rows.copy()
    else:
        df = pd.DataFrame(list(rows))
    out = {}
    n = len(df)
    for col, kind in schema:
        if col in df.columns:
            series = df[col]
        else:
            series = pd.Series([None] * n, index=df.index, dtype="object")
        if kind == "str":
            out[col] = _str_series(["" if (v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v))) else str(v) for v in series], series.index)
        elif kind == "float":
            out[col] = pd.to_numeric(series, errors="raise").astype("float64")
        elif kind == "bool":
            out[col] = series.map(lambda v: bool(v) if v is not None and v is not pd.NA and not (isinstance(v, float) and math.isnan(v)) else False).astype("bool")
        elif kind == "Int64":
            out[col] = pd.array(
                [None if (v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v))) else int(v) for v in series],
                dtype="Int64",
            )
        elif kind == "int":
            out[col] = series.astype("int64")
        else:
            raise ValueError(f"unknown kind {kind} for column {col}")
    return pd.DataFrame(out, columns=columns(schema))


def _format_cell(value, kind: str) -> str:
    if kind == "float":
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return ""
        return repr(float(value))
    if kind == "bool":
        return "true" if bool(value) else "false"
    if kind in ("Int64", "int"):
        if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
            return ""
        return str(int(value))
    return "" if value is None else str(value)


def to_csv_text(df: pd.DataFrame, schema: Schema) -> str:
    """Serialize with the fixed format. Columns follow `schema`."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    cols = columns(schema)
    kinds = [k for _, k in schema]
    writer.writerow(cols)
    arrays = []
    for col, kind in schema:
        series = df[col]
        if kind == "Int64":
            arrays.append([None if pd.isna(v) else int(v) for v in series])
        elif kind == "float":
            arrays.append(series.to_numpy(dtype="float64").tolist())
        elif kind == "bool":
            arrays.append(series.to_numpy(dtype="bool").tolist())
        else:
            arrays.append(series.tolist())
    for i in range(len(df)):
        writer.writerow([_format_cell(arrays[j][i], kinds[j]) for j in range(len(cols))])
    return buf.getvalue()


def write_csv(df: pd.DataFrame, path: str | Path, schema: Schema) -> str:
    """Write the CSV and return its SHA256."""
    text = to_csv_text(df, schema)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        f.write(text)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_csv(path: str | Path, schema: Schema) -> pd.DataFrame:
    """Read a CSV written by `write_csv` back with the schema's types."""
    str_cols = [c for c, k in schema if k == "str"]
    raw = pd.read_csv(path, dtype={c: "object" for c in str_cols}, keep_default_na=False, na_values=[""],
                      float_precision="round_trip")  # exact floats on pandas 2 as well as 3
    out = {}
    for col, kind in schema:
        series = raw[col]
        if kind == "str":
            out[col] = _str_series(["" if pd.isna(v) else str(v) for v in series], series.index)
        elif kind == "float":
            out[col] = pd.to_numeric(series, errors="coerce").astype("float64")
        elif kind == "bool":
            out[col] = series.map(lambda v: str(v).lower() == "true").astype("bool")
        elif kind == "Int64":
            out[col] = pd.array([None if pd.isna(v) else int(v) for v in series], dtype="Int64")
        elif kind == "int":
            out[col] = series.astype("int64")
    return pd.DataFrame(out, columns=columns(schema))


def frame_hash(df: pd.DataFrame, schema: Schema, sort_by: str | None = None) -> str:
    """SHA256 of the CSV text, optionally after sorting by one column."""
    if sort_by is not None:
        df = df.sort_values(sort_by, kind="mergesort").reset_index(drop=True)
    return hashlib.sha256(to_csv_text(df, schema).encode("utf-8")).hexdigest()


def write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")


def read_parquet(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path, engine="pyarrow")


def nan_array(n: int) -> np.ndarray:
    return np.full(n, np.nan, dtype="float64")
