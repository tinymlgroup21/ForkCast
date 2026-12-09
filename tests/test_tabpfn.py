"""TabPFN plumbing (spec section 6.6). The model itself runs on the GPU target,
so the fit is skipped when the package is absent."""

from __future__ import annotations

import pytest

from forkcast_eval.methods.base import METHOD_MODULES, make_method
from forkcast_eval.methods.tabpfn_method import DEFAULT_GRID, PINNED_VERSION, TabPFNMethod

tabpfn = pytest.importorskip("tabpfn", reason="tabpfn runs on the GPU target") if False else None


def test_registered_and_configured(pipeline):
    assert "tabpfn" in METHOD_MODULES
    method = make_method(pipeline, "tabpfn:reduced:with_history")
    assert isinstance(method, TabPFNMethod)
    assert method.state_mode == "reduced" and method.history_mode == "with"
    assert method.grid == list(DEFAULT_GRID) and method.modes == ["one_shot"] and method.compute == "gpu"
    assert PINNED_VERSION == "10.3.0"


def test_fit_needs_the_package(pipeline, unit_table, transition_table):
    try:
        import tabpfn  # noqa: F401
    except ImportError:
        method = make_method(pipeline, "tabpfn")
        method.model_cards = unit_table[["parent"]].drop_duplicates()
        with pytest.raises(ImportError, match="GPU target"):
            method.fit(unit_table.head(5), transition_table.head(0), pipeline, None)
    else:
        pytest.skip("tabpfn is installed; the full fit is exercised on the target")
