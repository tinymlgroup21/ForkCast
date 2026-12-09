"""Small helpers shared by every module: canonical JSON, hashing, run metadata."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def program_json(program: list[dict]) -> str:
    """Canonical program key of spec section 3.1: json.dumps with sorted keys."""
    return json.dumps(program, sort_keys=True)


def action_json(action: dict) -> str:
    """Canonical action dict as a string (spec section 3.2)."""
    return json.dumps(action, sort_keys=True)


def compact_json(obj: Any) -> str:
    """Serialization used for hashes (spec section 4.7)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_commit(repo_root: str | Path | None = None) -> str:
    """Current git commit, or 'unknown' when git is not available."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root else None,
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def package_versions() -> dict[str, str]:
    """Versions of the packages the spec names, when installed."""
    names = [
        "numpy", "pandas", "pyarrow", "scipy", "sklearn", "lightgbm",
        "yaml", "pytest", "tabulate", "tabpfn", "torch",
    ]
    out: dict[str, str] = {"python": sys.version.split()[0]}
    for name in names:
        try:
            module = __import__(name)
        except ImportError:
            continue
        out[name] = str(getattr(module, "__version__", "unknown"))
    return out


def write_environment(path: str | Path) -> None:
    """Write `pip freeze` of the running interpreter to `path` (spec section 11)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        out = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        text = out.stdout if out.returncode == 0 else f"pip freeze failed: {out.stderr}"
    except (OSError, subprocess.SubprocessError) as exc:
        text = f"pip freeze failed: {exc}"
    header = f"# python {sys.version.split()[0]} at {sys.executable}\n# written {utc_now()}\n"
    path.write_text(header + text)


def append_timing(path: str | Path, step: str, seconds: float, note: str = "") -> None:
    """Append one row to results/logs/timing.csv."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a") as f:
        if new:
            f.write("finished_utc,step,wall_seconds,note\n")
        f.write(f"{utc_now()},{step},{seconds:.3f},{note}\n")


def is_relative_to(path: Path, other: Path) -> bool:
    try:
        path.resolve().relative_to(other.resolve())
        return True
    except ValueError:
        return False


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def env_flag(name: str) -> bool:
    return os.environ.get(name, "") == "1"
