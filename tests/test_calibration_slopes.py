"""Manufactured controls for exact slope envelopes and sharp error factors."""

from decimal import localcontext
from fractions import Fraction as Q
from itertools import product
from math import exp, pi, prod

import pytest
from scipy.integrate import quad

from benchmarks.wrapped_angular import calibration_slopes as exact
from benchmarks.wrapped_angular import calibration_slope_search as solver


def integrate(function, splits):
    edges = sorted({0., *map(float, splits), 35., 130., 680., 2000., float(exact.DISK)})
    area = lambda r: 2.e-5*pi*r*function(r)
    return sum(quad(area, a, b, epsabs=1.e-13, epsrel=5.e-12)[0] for a, b in zip(edges, edges[1:]))


def direct(problem, switches):
    """Compute both envelopes as pointwise extrema, with no active-ring assignment."""
    r = problem.radii
    s, f = float(problem.slow), float(problem.fast)
    u = list(map(float, switches))
    ratios = [exp(-s*x-f*(h-x)) for x, h in zip(u, problem.gaps, strict=True)]
    values = [prod(ratios[:i]) for i in range(len(r))]
    breaks = [*r, *(r[i]+x for i, x in enumerate(u)), *(r[i+1]-x for i, x in enumerate(u))]

    def field(t, a, b, pick):
        return pick(m*exp(b*max(0., x-t)-a*max(0., t-x)) for m, x in zip(values, r, strict=True))

    upper = integrate(lambda t: field(t, s, f, min), breaks)
    lower = integrate(lambda t: field(t, f, s, max), breaks)
    return upper, lower, values


def test_exact_range_and_directions_beyond_binary64():
    with localcontext() as context:
        context.prec = 104
        for x in [Q(-4250), Q(-1, 90), Q(0), Q(1, 3), Q(3700)]:
            a, b = exact.exponential(x)
            independent = solver.decimal(x).exp()
            assert 0 < solver.decimal(a) <= independent <= solver.decimal(b)
            assert b-a <= a/Q(10**60)
            for sign in (1, -1):
                value = sign*Q(independent)
                assert exact.outward(value, up=False) <= value <= exact.outward(value, up=True)
    assert exact.integral(Q(0), 1, 2, 2) == (0, 0)
    with pytest.raises(ArithmeticError, match="rational"):
        exact.exponential(.3)


@pytest.mark.parametrize("slow", [Q(0), Q(1, 30)])
def test_one_ring_includes_absolute_reporting_floor(slow):
    problem = exact.Problem((4,), slow, Q(1, 3))
    upper, lower, _ = direct(problem, [])
    receipt = exact.verify(problem, [])
    summary = receipt["summary"]
    rho = float(problem.rho)
    assert summary["target"]
    assert float(summary["ratio_lower"]) == pytest.approx(rho*upper/lower, rel=5.e-12)
    # The uncomputed additive case follows independently from a single-ring report.
    a = .005
    C = (1+rho)*a
    n = 25./lower
    report = (n+a)/(1.-float(problem.relative))
    cap = (1.+float(problem.relative))*report+a
    assert cap == pytest.approx(rho*n+C)
    assert cap*upper/25. == pytest.approx(rho*upper/lower+C*upper/25.)


def test_collapsed_range_noncontact_and_nonhomogeneous_rescaling():
    problem = exact.Problem((2, 4, 9), Q(1, 10), Q(1, 10))
    rho, rate, epsilon = float(problem.rho), .1, float(problem.relative)
    result = exact.verify(problem, ["0", "5"])["summary"]
    assert result["target"] and float(result["ratio_lower"]) == pytest.approx(rho)
    volume = integrate(lambda r: exp(-rate*r), problem.radii)
    a = .005
    C = (1+rho)*a
    first = 25./volume
    second = rho*first+C*exp(rate*problem.radii[0])
    assert second/first == pytest.approx(rho+C*exp(rate*2)*volume/25.)
    for index, r in enumerate(problem.radii):
        low = first*exp(-rate*r)
        high = second*exp(-rate*r)
        y = (low+a)/(1.-epsilon)
        cap = (1.+epsilon)*y+a
        assert high <= cap+1.e-14 and ((cap-high > 1.e-6) == bool(index))
        # Scaling down preserves the law. Scaling both reports and values
        # upward would exceed the absolute allowance at the first circle.
        assert .5*abs(high-y) <= epsilon*.5*y+a
        if not index:
            assert 2*abs(high-y) > epsilon*2*y+a


def test_transitive_bounds_match_independent_positive_quadrature():
    problem = exact.Problem((1, 6, 11), Q(1, 30), Q(1, 3))
    switches = [Q(2, 3), Q(17, 4)]
    hi, lo, values = direct(problem, switches)
    c, d, exponents = exact.partitions(problem, [str(x) for x in switches])
    for power, value in zip(exponents, values, strict=True):
        assert exp(float(power)) == pytest.approx(value, rel=1.e-14)
    for weights, target in [(c, hi), (d, lo)]:
        actual = sum(v*float(m[0]) for m, v in zip(weights, values, strict=True))
        assert actual == pytest.approx(target, rel=2.e-12)
    for vals in [[], ["-1", "4"], ["2", "6"], ["1", "2", "3"]]:
        with pytest.raises(ArithmeticError, match="switch"):
            exact.verify(problem, vals)
    # A feasible pair alone does not make its partitions a tight estimator.
    weak = exact.verify(problem, ["0", "0"])
    assert not weak["summary"]["target"] and "ratio_upper" not in weak["summary"]
    assert all(Q(d["residual_upper"]) > 0 for d in weak["trials"])


def test_signed_cone_recurrence_matches_explicit_vertices():
    p = exact.Problem((1, 3, 7, 9, 12), Q(1, 50), Q(1, 3))
    c, d = tuple(map(Q, (1, 8, 4, 3, 2))), tuple(map(Q, (4, 1, 2, 6, 1)))
    for ratio in (Q(1), Q(3, 2), Q(3)):
        b = [p.rho*x-ratio*y for x, y in zip(c, d, strict=True)]
        values = []
        for slopes in product((p.slow, p.fast), repeat=len(p.gaps)):
            q = [exp(-rate*h) for rate, h in zip(slopes, p.gaps, strict=True)]
            values.append(sum(float(w)*prod(q[:i]) for i, w in enumerate(b)))
        residual = exact.cone_limit(p, c, d, ratio)
        assert float(residual) == pytest.approx(max(values), abs=2.e-13)


def test_decimal_proposals_dominate_a_coarse_mesh_and_have_checked_rules():
    p = exact.Problem((1, 6, 11), Q(1, 30), Q(1, 3))
    steps = solver.search(p)
    assert len(steps) == 66
    record = exact.verify(p, steps[-1]["switches"])
    assert record["summary"]["target"] and record["trials"][-1]["verified"]
    coarse = [direct(p, pair)[:2] for pair in product([0., 1.25, 2.5, 3.75, 5.], repeat=2)]
    best = max(float(p.rho)*hi/lo for hi, lo in coarse)
    assert best <= float(record["summary"]["ratio_upper"])+1.e-10
    for row in (steps[0], steps[1], steps[-1]):
        ratio = float(row["trial"])
        # The independent integral includes 2π·10⁻⁵, omitted in the search.
        high, low, _ = direct(p, list(map(Q, row["switches"])))
        expected = float(p.rho)*high-ratio*low
        actual = float(row["objective"])*2.e-5*pi
        assert actual == pytest.approx(expected, abs=2.e-11)
        assert max(float(p.rho)*h-ratio*l for h, l in coarse) <= actual+2.e-11
