"""Manufactured continuous-rate mixtures. No challenge cases or field records."""

from decimal import Decimal, localcontext
from fractions import Fraction
from math import exp, pi

import pytest
from scipy.integrate import quad

from benchmarks.wrapped_angular.calibration_mixture_bounds import (
    C_HI, C_LO, DISK, PI_HI, PI_LO, Problem, Slack, primal, thinning, volume, volume_curvature, witness,
)


def machin():
    """Independent series for π at higher precision."""
    def atan(q):
        return sum(Decimal((-1)**n)/Decimal(q**(2*n+1)*(2*n+1)) for n in range(125))
    return 16*atan(5)-4*atan(239)


def test_area_factor_thinning_and_finite_disk_integrals():
    with localcontext() as context:
        context.prec = 105
        reference = machin()
        assert PI_LO < reference < PI_HI
        c = Decimal("2e-5")*reference
        assert C_LO < c < C_HI
        for beta in (Fraction(0), Fraction("1e-38"), Fraction("1e-15"), Fraction("1e-12"),
                     Fraction("1e-8"), Fraction("1e-4"), Fraction(1, 300), Fraction(1, 3)):
            z = Decimal(beta.numerator)/beta.denominator
            for radius in (DISK, Decimal("1.23"), Decimal("0")):
                a, b = thinning(beta, radius)
                assert a <= (-z*radius).exp() <= b
            low, high = volume(beta)
            expected = (c*DISK**2/2 if not beta else c*(1-(1+z*DISK)*(-z*DISK).exp())/z**2)
            assert low <= expected <= high
            assert (high-low)/expected < Decimal("1e-30")
            rmax = float(DISK)
            points = ([k/float(beta) for k in (1., 3., 10., 30., 90., 250.) if k < rmax*float(beta)]
                      if beta else [])
            numerical = quad(lambda r: 2.*pi*1.e-5*r*exp(-r*float(beta)), 0., rmax,
                             epsabs=1.e-14, epsrel=2.e-12, points=points)[0]
            assert abs(numerical/float(expected)-1.) < 1.e-10
            second = quad(lambda r: 2.*pi*1.e-5*r**3*exp(-r*float(beta)), 0., rmax,
                          epsabs=1.e-14, epsrel=2.e-12, points=points)[0]
            assert second <= float(volume_curvature(beta))*(1.+1.e-12)


def test_limiting_area_and_first_two_derivatives():
    with localcontext() as context:
        context.prec = 85
        c = machin()*Decimal("2e-5")
        h = Decimal("1e-12")
        a, b, d, e = (sum(volume(Fraction(k*h)))/2 for k in range(4))
        assert abs(a/(c*DISK**2/2)-1) < Decimal("1e-60")
        first = (-3*a+4*b-d)/(2*h)
        second = (2*a-5*b+4*d-e)/(h*h)
        assert abs(first/(-c*DISK**3/3)-1) < Decimal("1e-14")
        assert abs(second/(c*DISK**4/4)-1) < Decimal("1e-14")


def test_feasible_atoms_endpoints_and_signed_combinations():
    radii = (1, 5, 10, 30)
    observations = [str(9.*exp(-r/3.)+2.*exp(-r/300.)) for r in radii]
    problem = Problem.parse(radii, observations, ".0001", 300)
    result = primal(problem, [("1/3", "9"), ("1/300", "2")])
    assert result["feasible"] and result["atoms"] == 2
    assert not primal(problem, [("1/3", "10")])["feasible"]
    with pytest.raises(ValueError, match="support"):
        primal(problem, [("0.0033333333333333333", "2")])
    with pytest.raises(ValueError, match="support"):
        primal(problem, [("1/300", "-2")])
    lower = witness(problem, "minimum", ("0.00001", "0", "0", "0"))
    upper = witness(problem, "maximum", ("1e6", "0", "0", "0"))
    assert lower["status"] == upper["status"] == "verified"
    assert Decimal(lower["objective"]) < Decimal(result["volume_low"])
    assert Decimal(upper["objective"]) > Decimal(result["volume_high"])


def test_uniform_example_and_separation_with_increasing_means():
    level = Problem.parse((2, 3), (1, 1), ".05", 0)
    fitted = primal(level, [("0", "1")])
    assert fitted["feasible"] and float(fitted["volume_low"]) == pytest.approx(pi*float(DISK)**2*1.e-5)
    rising = Problem.parse((2, 3), (1, 2), ".01", 0)
    contradiction = witness(rising, "exclude", ("-1.1", "1"))
    assert contradiction["status"] == "verified" and Decimal(contradiction["objective"]) == Decimal(".869")
    assert witness(level, "exclude", ("-1.1", "1"))["status"] == "nonpositive"
    assert witness(level, "exclude", ("1", "-1"))["status"] == "endpoint"


def test_positive_endpoints_are_insufficient_and_budgets_fall_closed():
    example = Problem.parse((1, 11, 21), ("0.5", "1", "0.2"), ".01", 0)
    coefficients = ("-.21", "1", "-1")
    slack = Slack(example, "exclude", tuple(map(Decimal, coefficients)))
    assert all(slack(beta)[0] > 0. for beta in example.domain)
    assert slack(Fraction(7, 100))[0] < 0.
    assert witness(example, "exclude", coefficients)["status"] == "endpoint"
    assert witness(example, "exclude", coefficients, max_depth=0)["status"] == "depth"
    assert witness(example, "exclude", coefficients, max_segments=1)["status"] == "budget"
    no_positive_curvature = Slack(example, "maximum", (Decimal("-1"),)*3)
    assert no_positive_curvature(Fraction(0))[1] == 0


def test_malformed_inputs_rejected_and_uniform_rate_supported():
    with pytest.raises(ValueError, match="increase"):
        Problem.parse((1, 1), (1, 2), ".01", 0)
    with pytest.raises(ValueError, match="strings"):
        Problem.parse((1., 2.), (1, 2), ".01", 0)
    with pytest.raises(ValueError, match="Positive"):
        Problem.parse((1, 2), (1, 0), ".01", 0)
    with pytest.raises(ValueError, match="tolerance"):
        Problem.parse((1, 2), (1, 2), "1", 0)
    with pytest.raises(ValueError, match="scale limit"):
        Problem.parse((1, 2), (1, 2), ".1", 2)
