"""Exact arithmetic and independent attainable-law checks for the ratio theorem."""

from fractions import Fraction as Q
from math import erfc, exp, isclose, log, sqrt
from statistics import NormalDist

import pytest

from benchmarks.wrapped_angular import enco_quantile_share as arithmetic


def cdf(z):
    return erfc(-z / sqrt(2)) / 2


def shape(s, p):
    return exp(s * NormalDist().inv_cdf(p) + s*s / 2)


def volume(s, means, weights):
    """Direct probabilities and moments for threshold 1 and a discrete residual."""
    mass, mean, top = 0., 0., 0.
    assert abs(sum(weights)-1) < 1e-14 and min(weights) >= 0
    for y, w in zip(means, weights, strict=True):
        if y:
            mass += w * cdf(log(y)/s - s/2)
            top += w * y * cdf(log(y)/s + s/2)
            mean += w * y
    return mass, mean, top / mean


def left(s, alpha, r):
    z = NormalDist().inv_cdf(r)
    return alpha * exp(s*z - s*s/2) / cdf(z-s)


def right(s, alpha, r):
    z = NormalDist().inv_cdf(alpha)
    return exp(s*z + s*s/2) * cdf(-z-s) / (1-r)


def test_rational_proofs():
    bounds = arithmetic.check()
    assert bounds["body"][1] < Q(".395")
    assert bounds["psi_upper"][1] < Q(".48")
    assert bounds["psi(.80)"][0] > Q(5, 11)
    for lo, hi in bounds.values():
        assert Q(arithmetic.display(lo, False)) <= lo <= hi <= Q(arithmetic.display(hi, True))
    with pytest.raises(ArithmeticError):
        arithmetic.psi_at(Q(".80"), Q(".83"), Q(".84"))
    with pytest.raises(ArithmeticError):
        arithmetic.display(-1, True)


@pytest.mark.parametrize("z", [-8, -4, -1, 0, 1, 4, 8])
def test_enclosure_independent_numerical_sanity(z):
    lo, hi = arithmetic.cdf(z)
    assert hi-lo < Q("1e-40")
    assert isclose(cdf(z), float(lo), rel_tol=1.e-14)
    assert isclose(cdf(-z), float(1-hi), rel_tol=1.e-14)


@pytest.mark.parametrize("s", [1.e-8, .1, .5, 2.4])
def test_all_positive_single_scale(s):
    alpha = .025
    a, x, r = volume(s, [shape(s, alpha)], [1.])
    tol = 2.e-8 if s < .001 else 2.e-13
    assert abs(a-alpha) < tol and abs(r-cdf(NormalDist().inv_cdf(alpha)+s)) < tol
    assert abs(left(s, a, r)-x) < tol and abs(right(s, a, r)-x) < tol


def test_zero_residual_and_randomized_atom():
    a, x, r = volume(.5, [0, exp(.125)], [.95, .05])
    assert abs(a-.025) < 1.e-15 and abs(left(.5, a, r)-x) < 1.e-14
    assert x < right(.5, a, r) and abs(r-cdf(.5)) < 1.e-14
    # At s=0, mass .75 at zero and .25 at 1 gives a 97.5th percentile of 1.
    # Select a tenth of the upper atom. Strict exceedance alone is zero.
    x, alpha, r = Q(1, 4), Q(1, 40), Q(1, 10)
    assert r*x == alpha and 0 < (1-r)*x < 1-alpha


def solve(fn, low, high):
    """Return a sign-changing root on the positive-probability branch."""
    assert fn(low) < 0 < fn(high)
    for _ in range(80):
        mid = (low+high)/2
        if fn(mid) < 0:
            low = mid
        else:
            high = mid
    return (low+high)/2


def test_interior_and_nonattained_limits():
    a, r, s = .025, .8, .5
    z = NormalDist().inv_cdf(r)
    low, high = left(s, a, r), right(s, a, r)
    assert low < .055 < high
    # Approximate the lower boundary using two positive support points.
    def first(t, y0=1.e-12):
        p0 = cdf(log(y0)/s-s/2)
        weight = (a-p0)/(t-p0)
        return [y0, shape(s, t)], [1-weight, weight]

    # The original failed bracket used a tiny probability instead of a tiny
    # mean. For s=.5 even p0=1e-12 leaves y0 greater than .03.
    previous = shape(s, 1.e-12)
    assert .03 < previous < .04 and volume(s, *first(.95, previous))[2] < .7
    # Check a positive branch representable in probability arithmetic first.
    assert first(.95, 1.e-6)[0][0] == 1.e-6 and cdf(log(1.e-6)/s-s/2) > 0
    warm = solve(lambda u: volume(s, *first(u, 1.e-6))[2]-r, cdf(z-s), .95)
    _, xwarm, rwarm = volume(s, *first(warm, 1.e-6))
    assert low < xwarm < .055 and abs(rwarm-r) < 1.e-14
    # The final y0=1e-12 has a positive volume contribution but its event
    # probability rounds to zero. By Mills it is smaller than φ(55)/55.
    assert log(1.e-12)/s-s/2 < -55.
    level = solve(lambda u: volume(s, *first(u))[2]-r, cdf(z-s), .95)
    p1, x1, r1 = volume(s, *first(level))
    assert abs(p1-a) < 1.e-14 and abs(r1-r) < 1.e-14 and low < x1 < low+1.e-10 < xwarm
    # For the upper limit, use a large mean directly to avoid rounding
    # the high CDF to 1 before an inverse normal transform.
    y = 1.e9
    beta = cdf(log(y)/s-s/2)

    def last(e):
        p0 = (a-e*beta)/(1-e)
        return [shape(s, p0), y], [1-e, e]

    weight = solve(lambda u: volume(s, *last(u))[2]-r, 0., 2*high/y)
    p2, x2, r2 = volume(s, *last(weight))
    assert abs(p2-a) < 1.e-14 and abs(r2-r) < 1.e-14 and high-1.e-6 < x2 < high
    mix = (.055-x1)/(x2-x1)
    m1, w1 = first(level)
    m2, w2 = last(weight)
    p3, x3, r3 = volume(s, m1+m2, [(1-mix)*v for v in w1]+[mix*v for v in w2])
    assert abs(x3-.055) < 1.e-14 and abs(p3-a) < 1.e-14 and abs(r3-r) < 1.e-14

