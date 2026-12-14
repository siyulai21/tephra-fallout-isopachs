"""Manufactured verification controls for the complete-ring design problem."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as Q

import pytest

from benchmarks.wrapped_angular import calibration_minimax as bounds


TOY = bounds.Survey("toy", (1, 3), 300, Q(1, 20), Q(1, 200))
ESTIMATOR = dict(x=["20", "0"], z=["0", "1"], t="100000")


def pair():
    small = [["1/300", "10"]]
    large = [["1/300", "10.1"]]
    shared = bounds.common_report(TOY, bounds.law(TOY, small)[1], bounds.law(TOY, large)[1])
    return dict(smaller=small, larger=large, reports=shared)


def test_all_conditions_and_direction_of_nesting():
    assert len(bounds.roster()) == 80
    assert bounds.nested(TOY, replace(TOY, radii=(1,), longest=0, relative=Q(1, 5)))
    assert not bounds.nested(TOY, replace(TOY, relative=Q(1, 100)))
    assert not bounds.nested(TOY, replace(TOY, absolute=Q(0)))
    assert not bounds.nested(TOY, replace(TOY, minimum=Q(50)))
    a = dict(ratio_lower="1.5", ratio_upper="1.6")
    b = dict(ratio_lower="2", ratio_upper="3")
    assert bounds.order(a, a) == "overlap"
    assert bounds.order(a, b) == "strict"
    assert bounds.order(a, {}) == "unresolved"
    with pytest.raises(ArithmeticError, match="Contradictory"):
        bounds.order(b, a)


def test_common_reports_check_both_error_directions_and_zero():
    means = [(TOY.absolute, TOY.absolute), (Q(0), TOY.absolute)]
    bounds.admissible(TOY, means, (Q(0), Q(0)))
    with pytest.raises(ArithmeticError, match="report"):
        bounds.admissible(TOY, means, (Q(0), Q(1)))
    with pytest.raises(ArithmeticError, match="report"):
        bounds.admissible(TOY, [means[0], (Q(0), 2*TOY.absolute)], (Q(0), Q(0)))
    incompatible = [(Q(10), Q(10)), means[1]]
    with pytest.raises(ArithmeticError, match="common"):
        bounds.common_report(TOY, incompatible, means)
    data = pair()
    bounds.pair(TOY, data)
    for changed in ("0", "1000", "-1"):
        altered = deepcopy(data)
        altered["reports"][1] = changed
        with pytest.raises(ArithmeticError, match="report"):
            bounds.pair(TOY, altered)


def test_mass_bounds_support_and_signed_rule():
    data = pair()
    facts = bounds.audit(TOY, dict(survey=TOY.definition(), estimator=ESTIMATOR, examples=data))
    assert all(entry["status"] == "verified" for entry in facts["proofs"].values())
    assert not facts["target"] and Q(facts["ratio_lower"]) > 1
    assert Q(facts["factor_lower"])**2 <= Q(101, 100)
    assert Q(facts["factor_upper"])**2 >= 100000+21*TOY.offset
    estimate = bounds.statistic(TOY, ESTIMATOR, (Q("10"), Q("9")))
    assert estimate == (1+TOY.relative)*(20*10-9)+TOY.absolute*(20+TOY.rho)
    for atom in (["1/301", "10"], ["1/300", "-1"], ["1/300", "2"]):
        bad = dict(data, smaller=[atom])
        with pytest.raises(ArithmeticError):
            bounds.pair(TOY, bad)
    with pytest.raises(ArithmeticError):
        bounds.upper(TOY, dict(ESTIMATOR, z=["0", "-1"]))


def test_interior_violation_with_passing_endpoints():
    one = replace(TOY, radii=(20,))
    proposal = dict(x=["10"], z=["0"], t="100")
    for rate in (one.start, one.end):
        low, high = bounds.damp(rate*20)
        f = bounds.volume(rate)[0]
        assert 10*low > f[1] and 10*one.rho*high < 100*f[0]
    high, proofs = bounds.upper(one, proposal)
    assert high is None and proofs["minorant"]["status"] == "negative"


def test_reporting_floor_includes_constant_mean_over_entire_disk():
    uniform = replace(TOY, longest=0)
    low, high = bounds.analytic_floor(uniform)
    assert low == uniform.rho+uniform.offset*bounds.volume(Q(0))[0][0]
    assert high-low < Q(1, 10**50)
    relative = replace(TOY, absolute=Q(0))
    assert bounds.analytic_floor(relative) == (relative.rho, relative.rho)
    assert bounds.enclosing(Q(4), root=True, upward=True, digits=2) == "2.00"
    assert bounds.enclosing(Q(2), root=True, digits=2) == "1.41"
    assert bounds.enclosing(Q(2), root=True, upward=True, digits=2) == "1.42"
