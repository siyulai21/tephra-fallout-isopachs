"""Search diagnostics on explicit interior violations and solver interruptions."""

from fractions import Fraction as Q

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_ring_checks as checks
from benchmarks.wrapped_angular import calibration_ring_search as candidate
from benchmarks.wrapped_angular.calibration_minimax import Survey


TOY = Survey("manufactured", (1, 6, 11), 0, Q(1, 20), Q(0))


def test_unusable_interior_majorant_still_refines():
    grid = candidate.original.rate_grid(TOY, 256)
    # exp(-b)*20000*(exp(-5b)-.2)*(exp(-5b)-.5) is positive at
    # both endpoints and negative in the interior.
    x = np.array([2000., 0., 20000.])
    z = np.array([0., 14000./float(TOY.rho), 0.])
    raw = candidate.terms(x, z, 1.e12)
    assert checks.signed_check(TOY, raw, "0") > 0
    assert checks.signed_check(TOY, raw, "1/3") > 0
    event = dict(status=0)
    example = (np.ones(257), np.ones(257), None, None, x, z, 1.e12)
    refined, estimator = candidate.advance(TOY, grid, event, example)
    assert estimator is None and len(refined) > len(grid) and event["min_g"] < 0
    adverse = checks.history(TOY, dict(history=[event]))
    assert len(adverse) == 1 and adverse[0]["negative"]
    event["majorant_slack_upper"] = "0"
    with pytest.raises(ArithmeticError, match="Changed adverse"):
        checks.history(TOY, dict(history=[event]))


def test_positive_proposal_can_be_rescaled():
    grid = candidate.original.rate_grid(TOY, 256)
    x = np.array([10000., 0., 0.])
    example = (np.ones(257), np.ones(257), None, None, x, x*0., 1.e12)
    event = dict(status=0)
    _, estimator = candidate.advance(TOY, grid, event, example)
    assert estimator and event["min_g"] > 0
    assert not checks.history(TOY, dict(history=[event], estimator=estimator, dual_round=1))


def test_interrupted_solver_keeps_diagnostics(monkeypatch):
    monkeypatch.setattr(candidate.original, "optimize", lambda survey, grid: (
        dict(status=4, message="manufactured error"), None))
    record = candidate.search(TOY)
    assert record["history"][0]["message"] == "manufactured error"
    assert "examples" not in record and "estimator" not in record
    assert not checks.history(TOY, record)
