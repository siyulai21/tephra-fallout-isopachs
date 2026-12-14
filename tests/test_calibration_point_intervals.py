"""Manufactured controls for the closed and open point-interval deductions in POINTS.md."""

from math import exp, expm1, inf, log, pi
from random import Random

import pytest
from scipy.integrate import quad


def distance(a, b):
    return abs((a-b+pi) % (2.*pi)-pi)


def angular(sites, k, theta):
    return (max(low*exp(-k*distance(a, theta)) for a, low, _ in sites),
            min(high*exp(k*distance(a, theta)) for a, _, high in sites))


def mean(function):
    return quad(function, 0., 2.*pi, epsabs=2.e-11, limit=200)[0]/(2.*pi)


def required(sites, alpha, beta):
    """Prefix and suffix form for distinct radii, without a positive volume floor."""
    result = 0.
    for ordered, rate in ((sorted(sites), beta), (sorted(sites, reverse=True), alpha)):
        largest = -inf
        for r, low, high in ordered:
            if low > 0.:
                largest = max(largest, log(low)+rate*r)
            result = max(result, largest-log(high)-rate*r)
    return result/pi


def radial(sites, alpha, beta, r):
    def multiplier(a, b, x):
        return exp(a*max(0., x-r)-b*max(0., r-x))

    return (max(low*multiplier(alpha, beta, x) for x, low, _ in sites),
            min(high*multiplier(beta, alpha, x) for x, _, high in sites))


def test_distinct_radius_requirement_against_all_ordered_pairs():
    stream = Random(41417)
    for count in (1, 3, 10, 30):
        for a, b in ((0., 0.), (0., .5), (.1, .1), (.12, .37)):
            sites = []
            for r in stream.sample(range(50, 400), count):
                x = stream.uniform(.1, 20.)
                sites.append((r, x if r % 4 else 0., x*1.2 if r % 5 else inf))
            lo = required(sites, a, b)
            all_pairs = max([0.]+[log(l/u)+a*max(r-s, 0.)-b*max(s-r, 0.)
                                  for r, l, _ in sites for s, _, u in sites if l and u < inf])
            assert lo == pytest.approx(all_pairs/pi, abs=2.e-13)

            def consistent(k):
                x = pi*k
                p, q = (expm1(x)/x, -expm1(-x)/x) if x else (1., 1.)
                rings = [(r, l*q, u*p) for r, l, u in sites]
                return all(radial(rings, a, b, r)[0] <= upper for r, _, upper in rings)

            assert consistent(lo+1.e-8)
            if lo > 1.e-8:
                assert not consistent(lo-1.e-8)
    assert required([(1., 0., inf), (2., 0., 8.)], 0., 1.) == 0.


def test_two_radii_can_admit_less_angular_variation_than_one():
    k = log(4.)/pi
    for gap in (100., 1., 1.e-8):
        assert required([(1., 1., 1.), (1.+gap, 4., 4.)], 0., 0.) == pytest.approx(k)
    # At threshold the two opposing log cones have exactly the same mean.
    first = lambda t: exp(k*distance(0., t))
    second = lambda t: 4.*exp(-k*distance(0., t))
    assert mean(first) == pytest.approx(mean(second), rel=5.e-12)
    assert first(0.) == 1. and second(0.) == 4.
    repeated = [(0., 1., 1.), (pi/3., 4., 4.)]
    assert angular(repeated, k, 0.)[0] > 1.
    lower, upper = angular(repeated, 3.*k, 0.)
    assert lower == pytest.approx(upper)
    assert angular([(0., 1., 1.), (0., 4., 4.)], 100., 0.) == (4., 1.)


def test_unequal_intervals_realize_an_interior_mean_and_both_poles():
    sites = [(0., 2., 2.5), (pi/2., .1, 1.8), (pi, 0., 2.), (pi, .5, inf)]
    k = 1.

    def profile(t):
        lower, upper = angular(sites, k, t)
        assert lower <= upper
        return .4*lower+.6*upper

    m = mean(profile)
    assert m > 0.
    for t, low, high in sites:
        assert low <= profile(t) <= high
    # Flat radial mean m. Choose profiles equal to their mean at the poles.
    for u in (0., .1, .55, 1.):
        field = lambda t: (1.-u)*m+u*profile(t)
        assert mean(field) == pytest.approx(m, rel=3.e-8)
        for i in range(20):
            t, other = i*.315, i*1.125
            assert abs(log(field(t)/field(other))) <= k*distance(t, other)+2.e-14


def test_positive_floor_and_open_upper_endpoint():
    # The only values of M compatible with zero variation are constant.
    # A strict report requires 0 < M < 1 and cannot support the closed maximum.
    disk = 20.
    top = pi*1.e-5*disk**2
    for i in range(2, 10):
        m = 1.-2.**(-i)
        volume = quad(lambda r: 2.e-5*pi*r*m, 0., disk)[0]
        assert 0. < volume < top and volume == pytest.approx(m*top)
        assert radial([(3., 0., m)], 0., 0., disk) == (0., m)
    assert radial([(3., 0., 1.)], 0., 0., disk)[1]*top == top


def test_no_information_and_rate_bounds_in_both_directions():
    a, b = .12, .25
    # Empty restrictions at every site do not force a constant mean.
    # A positive constant would violate the upper rate inequality here.
    for r in (1., 3., 7., 21.):
        assert radial([(2., 0., inf)], a, b, r) == (0., inf)
    disk = 30.
    volume = 8.
    factor = volume*a**2/(2.e-5*pi*(1.-(1.+a*disk)*exp(-a*disk)))
    assert quad(lambda r: 2.e-5*pi*r*factor*exp(-a*r), 0., disk)[0] == pytest.approx(volume)
    assert exp(-a*disk) < 1.

    def passes(lower, upper, rings):
        return all(radial(rings, lower, upper, r)[0] <= hi for r, _, hi in rings)

    data = [(1., 2., 3.), (5., 1.4, 1.5), (10., .2, .25)]
    pairs = [(x, y) for x in data for y in data if x[0] < y[0]]
    min_fast = max(log(x[1]/y[2])/(y[0]-x[0]) for x, y in pairs)
    max_slow = min(log(x[2]/y[1])/(y[0]-x[0]) for x, y in pairs)
    assert 0. < 1.01*max_slow < .99*min_fast
    assert passes(.99*max_slow, 1.01*min_fast, data)
    assert not passes(1.01*max_slow, 1.01*min_fast, data)
    assert not passes(.99*max_slow, .99*min_fast, data)
    assert not passes(0., 100., [(1., 1., 1.), (2., 2., 2.)])


def test_strict_report_may_be_irrelevant_or_forced_at_interior_volume():
    # An upper limit at 5 is slack even at the greatest possible field here.
    sites = [(1., 0., 1.), (5., 0., 2.)]
    assert radial(sites, 0., 1., 5.)[1] == 1. < 2.
    # One radius with two observations T>=1 and T<=1, K=0. Making the
    # lower report strict rules out every volume, even interior ones.
    assert angular([(0., 1., inf), (1., 0., 1.)], 0., 2.) == (1., 1.)
    means = [(1., 1., 1.)]
    lower, upper = radial(means, 0., 1., 1.)
    assert lower == upper == 1.
    assert radial(means, 0., 1., 2.)[0] < radial(means, 0., 1., 2.)[1]
    for proportion in (0., .25, .5, .75, 1.):
        assert (1.-proportion)*lower+proportion*upper == 1.
