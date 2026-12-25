"""Test fixtures for the numerical suite."""

from importlib.util import find_spec
import json
import warnings

import pytest


def pytest_sessionstart(session):
    # Older evidence tests read the signed replay fixtures during collection.
    from scripts.wrapped_archive import restore

    restore(comparisons=True)


@pytest.fixture(scope="session")
def published_artifacts():
    """Restore the signed files once for tests that replay a published fit."""
    from scripts.release_artifacts import ensure_artifacts

    ensure_artifacts()


@pytest.fixture
def calbuco_metadata_engine(monkeypatch):
    """Exercise source and metadata checks without issuing a historical fit receipt.

    The engine hash includes every relief inventory. Keep the numerical runners
    sealed to their original revision. Only these metadata tests construct a
    design for the actual runtime. No fit or stored receipt uses that design.
    """
    from benchmarks.wrapped_angular import calbuco_qualifiers as design
    from src.empirical_isopach.models.wrapped_angular import report

    saved = json.loads((design.STUDY / "withheld/ratio.json").read_bytes())
    assert saved["engine_sha256"] == design.ENGINE
    runtime = report.engine_sha256()
    monkeypatch.setattr(design, "ENGINE", runtime)
    return runtime


@pytest.fixture(scope="session", autouse=True)
def serial_highs():
    # Keep source-only checks usable without the numerical stack.
    if find_spec("scipy") is None:
        return
    from scipy.optimize import OptimizeWarning, linprog

    # The pinned HiGHS backend keeps the first worker pool for the process.
    # A default solve first can make a later explicit threads=1 solve return
    # status 4 ("Not Set"). Exercise a known optimum under the required setting
    # before either the minimax or mixture search can initialize that pool.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected.*threads", OptimizeWarning)
        result = linprog([1.0], bounds=(2.0, None), method="highs", options={"threads": 1})
    if not result.success or result.fun != 2.0:
        raise RuntimeError(f"Single-threaded HiGHS initialization failed: {result.message}")
