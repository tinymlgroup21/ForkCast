"""Shared fixtures. Every test runs on the synthetic fixture unless marked
`real_data`, which is skipped when data/forkcast_db is absent."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURE_ROOT = REPO_ROOT / "tests" / "fixtures" / "synthetic"
REAL_DATA_ROOT = REPO_ROOT / "data" / "forkcast_db"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "tests" / "fixtures"))

import make_synthetic as S  # noqa: E402

from forkcast_eval.config import load_config, make_config  # noqa: E402
from forkcast_eval.loader import Loader  # noqa: E402
from forkcast_eval.registry import load_registry  # noqa: E402
from forkcast_eval.tables_build import build_tables  # noqa: E402

real_data = pytest.mark.real_data


def pytest_collection_modifyitems(config, items):
    if REAL_DATA_ROOT.is_dir():
        return
    skip = pytest.mark.skip(reason="data/forkcast_db is absent")
    for item in items:
        if "real_data" in item.keywords:
            item.add_marker(skip)


def fixture_config_dict(data_root: Path, results_root: Path, **overrides) -> dict:
    """A config for the synthetic fixture with the fakeia schedule and eta0 table."""
    base = {
        "repo_root": str(REPO_ROOT),
        "results_root": str(results_root),
        "data": {"root": str(data_root), "sealed_root": str(data_root / "sealed")},
        "registry": {"expected_counts": None},
        "history": {
            "schedules": {S.FAMILY: dict(S.SCHEDULE)},
            "eta0": [
                {"family": S.FAMILY, "params_nominal": S.SIZES["10m"], "eta0": S.ETA0["10m"], "source": S.ETA0_SOURCE},
                {"family": S.FAMILY, "params_nominal": S.SIZES["20m"], "eta0": S.ETA0["20m"], "source": S.ETA0_SOURCE},
                {"family": S.OTHER_FAMILY, "eta0": S.ETA0["135m"], "source": S.ETA0_SOURCE},
            ],
        },
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key].update(value)
        else:
            base[key] = value
    return make_config(base)


@pytest.fixture(scope="session")
def fixture_root() -> Path:
    assert FIXTURE_ROOT.is_dir(), "run tests/fixtures/make_synthetic.py first"
    return FIXTURE_ROOT


@pytest.fixture(scope="session")
def fixture_config(fixture_root, tmp_path_factory) -> dict:
    results = tmp_path_factory.mktemp("results")
    return fixture_config_dict(fixture_root, results)


@pytest.fixture(scope="session")
def registry(fixture_config):
    return load_registry(fixture_config)


@pytest.fixture(scope="session")
def loader(fixture_config, registry):
    return Loader(fixture_config, registry)


@pytest.fixture(scope="session")
def built(fixture_config, registry, loader):
    return build_tables(fixture_config, registry, loader)


@pytest.fixture(scope="session")
def unit_table(built):
    return built.unit_table


@pytest.fixture(scope="session")
def transition_table(built):
    return built.transition_table


@pytest.fixture(scope="session")
def pipeline(fixture_root, tmp_path_factory, built, registry, loader) -> dict:
    """A results root with the unit table, the splits manifest and the noise
    floor of the fixture, ready for methods and tables."""
    from forkcast_eval import noise as N
    from forkcast_eval.splits import build_splits, write_splits
    from forkcast_eval.tables_build import write_build_outputs

    results = tmp_path_factory.mktemp("pipeline")
    cfg = fixture_config_dict(
        fixture_root, results,
        splits={"config": str(REPO_ROOT / "tests" / "fixtures" / "splits_synthetic.yaml")},
        noise={"triple_draws": 1000, "bootstrap_resamples": 200},
    )
    write_build_outputs(cfg, built)
    write_splits(cfg, build_splits(cfg, built.unit_table), built.unit_table)
    N.run_noise(cfg, registry, loader)
    return cfg


@pytest.fixture(scope="session")
def real_config(tmp_path_factory) -> dict:
    config = load_config(REPO_ROOT / "configs" / "default.yaml")
    config["results_root"] = str(tmp_path_factory.mktemp("real_results"))
    return config
