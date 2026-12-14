"""Exact grid feasibility does not guarantee a continuous majorant."""

from fractions import Fraction as Q

import pytest

from benchmarks.wrapped_angular import calibration_minimax_refine as refine
from benchmarks.wrapped_angular.calibration_minimax import Survey, order

TOY = Survey("manufactured", (1, 6, 11), 0, Q(1, 20), Q(0))
RAW = dict(x=["2000", "0", "20000"], z=["0", str(Q(14000)/TOY.rho), "0"], t="1")
EVENT = dict(rates=["0", "1/3"], raw=RAW, adverse="1/5")


def test_positive_endpoints_and_negative_interior_prove_failure_of_every_scaling():
    result = refine.grid_test(TOY, EVENT)
    assert result["grid_pass_only"] and result["off_grid"]
    assert Q(result["point_g_upper"]) < 0 < Q(result["grid_g_lower"])
    scale, t = Q(result["grid_scale"]), Q(result["grid_ceiling"])
    for node in (TOY.start, TOY.end):
        g, _, h = refine.sign_bounds(TOY, RAW, node)
        assert scale*g >= 1 and scale*h <= t
    assert scale*refine.sign_bounds(TOY, RAW, Q(1, 5))[1] < 0


def test_nonpositive_grid_or_positive_interior_cannot_substantiate_failure():
    result = refine.grid_test(TOY, dict(EVENT, rates=["0", "1/5", "1/3"]))
    assert not result["grid_pass_only"] and not result["off_grid"]
    assert Q(result["grid_g_lower"]) < 0 and "grid_scale" not in result
    positive = dict(x=["20000", "0", "0"], z=["0", "0", "0"], t="2")
    result = refine.grid_test(TOY, dict(EVENT, raw=positive))
    assert not result["grid_pass_only"] and result["off_grid"]
    assert Q(result["point_g_upper"]) > 0


def test_grid_mutations_and_nesting_contradiction():
    with pytest.raises(ArithmeticError, match="Off-support"):
        refine.grid_test(TOY, dict(EVENT, adverse="1/2"))
    with pytest.raises(ArithmeticError, match="Invalid unscaled"):
        refine.grid_test(TOY, dict(EVENT, raw=dict(RAW, x=["-1", "0", "0"])))
    with pytest.raises(ArithmeticError, match="nesting"):
        order(dict(ratio_lower="1.4"), dict(ratio_upper="1.3"))


def test_original_interruption_and_absent_prefix_never_imply_a_bound(monkeypatch):
    from benchmarks.wrapped_angular import calibration_minimax_solver as original

    def interruption(_):
        raise ArithmeticError("Nonpositive proposal")

    monkeypatch.setattr(original, "propositions", interruption)
    failed = refine.reproduce(TOY)
    assert failed == dict(search_error="Nonpositive proposal", history=[])
    record = dict(prefix=failed, history=[])
    assert refine.diagnostics(TOY, failed, record) == dict(reproduced=False, faults=[])
