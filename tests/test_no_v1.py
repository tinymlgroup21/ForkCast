"""Label version v1 is never read (spec rule 1)."""

from __future__ import annotations

import re

import pytest

from conftest import REPO_ROOT
from forkcast_eval.config import make_config


def test_no_source_builds_a_v1_path():
    pattern = re.compile(r"[\"'/]v1[/\"']")
    offenders = []
    for path in (REPO_ROOT / "forkcast_eval").rglob("*.py"):
        text = path.read_text()
        if path.name == "config.py":
            continue
        if pattern.search(text):
            offenders.append(str(path))
    assert offenders == []


def test_config_refuses_v1(tmp_path):
    with pytest.raises(ValueError, match="v1"):
        make_config({"repo_root": str(REPO_ROOT), "labels": {"version": "v1"}})


def test_default_version_is_v2():
    cfg = make_config({"repo_root": str(REPO_ROOT)})
    assert cfg["labels"]["version"] == "v2"
