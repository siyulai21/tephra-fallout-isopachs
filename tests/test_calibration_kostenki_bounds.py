"""Manufactured Gaussian laws, Jensen extremals, dependence and ties. No survey inputs."""

from math import exp, log, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr, ndtri
from scipy.stats import norm

from benchmarks.wrapped_angular import calibration_kostenki_bounds as b


def integrate(function, lo=-10., hi=10.):
    return quad(lambda z: norm.pdf(z)*function(z), lo, hi, epsabs=1.e-12, epsrel=1.e-12)[0]


@pytest.mark.parametrize("z,nu", [(-2., .3), (-.2, 1.4), (.7, .55), (3., 1.)])
def test_tail_partitions_and_positive_parts_touch_at_cut(z, nu):
    a, d = b.log_tail_means(nu, [ndtr(z)])
    lower, upper, cut = exp(a[0]), exp(d[0]), exp(nu*z)
    assert lower < cut < upper
    put = integrate(lambda y: cut-exp(nu*y), -10., z)
    call = integrate(lambda y: exp(nu*y)-cut, z, 10.)
    assert abs(put/(cut-lower)-ndtr(z)) < 5.e-13
    assert abs(call/(upper-cut)-ndtr(-z)) < 5.e-13
    # Strictly thin each selected tail, as needed for the LLN witness.
    p = ndtr(z)
    points = np.array([.9*p, p, 1.-.9*(1.-p)])
    left, right = b.log_tail_means(nu, points)
    assert np.all(np.diff(left) > 0.) and np.all(np.diff(right) > 0.)
    assert exp(left[0]) < lower and exp(right[2]) > upper
    assert abs(1.-ndtr(ndtri(points[-1]))-.9*(1.-p)) < 1.e-15


@pytest.mark.parametrize("m,s,nu", [(0., .7, .4), (-2., .5, .8), (3., .1, 1.4)])
def test_markov_integral_and_two_opposed_residuals(m, s, nu):
    x = .2
    law = b.Law([1.], [m], [s*s], [nu*nu])
    base = law.benchmarks(exp(x))
    z0 = (x-m-nu*nu*.5)/s
    expected = integrate(lambda z: min(1., exp(m+s*z-x+nu*nu/2.)), -10., min(max(z0, -10.), 10.))
    expected += ndtr(-z0)
    assert abs(base["markov_shared"]-expected) <= 1.e-11
    one = integrate(lambda z: ndtr((m+nu*z-x)/s))
    # Unequal section weights, with perfectly anticorrelated residuals given C.
    pair = integrate(lambda z: ndtr((m+log(.4*exp(nu*z)+.6*exp(-nu*z))-x)/s))
    assert abs(base["single"]-one) < 1.e-12
    row, runs, checks = b.evaluate(law, exp(x), [0])
    for p in (one, pair, ndtr(-z0)):
        # Independent quadrature of a near-unit probability can round above 1.
        assert row["minimum_survival"]-1.e-12 <= p <= row["maximum_survival"]+1.e-12
    assert len(runs) >= 2 and len(checks) == 2


def test_shared_field_survives_independent_limiting_average_and_changes_status():
    law = b.Law([1.], [-1.2], [.04], [1.])
    row, _, _ = b.evaluate(law, 1., [0])
    assert row["iid_limit_status"] == "high" and row["single_status"] == "covered"
    assert row["all_averages"] == "depends" and row["lower_cut"] == "both"
    assert abs(row["iid_limit"]-ndtr(-3.5)) < 1.e-14


def test_widths_nesting_and_independent_mixture_integrals():
    law = b.Law([.2, .7, .1], [1., -.4, .9], [4., .8, 1.1], [.04, .81, .3])
    bench = law.benchmarks(1.4)
    old, _ = law.brackets(1.4, 8, bench)
    new, limits = law.brackets(1.4, 16, bench)
    b.check_nested(old, new)
    p = bench["iid_limit"]
    assert abs(limits["plus_right"]-limits["plus_left"]-(1.-p)/16) < 1.e-15
    assert abs(limits["minus_right"]-limits["minus_left"]-p/16) < 1.e-15
    assert len(law.controls(1.4, new, range(3))) == 6
    with pytest.raises(ValueError, match="nested"):
        b.check_nested(new, old)
    with pytest.raises(ValueError, match="outside monotone"):
        law.controls(1.4, {k: v*0. for k, v in new.items()}, [1])


def test_ties_with_continuous_conditional_marginals():
    # Conditional reflection coupling under the lognormal density. The common
    # part has mass a>0, first moment d*a and can cancel exactly in the mean.
    for c in (-.5, 0., .5):
        d = exp(-c)

        def p(x):
            return norm.pdf(log(x))/x if x > 0. else 0.

        def common(x):
            return min(p(x), p(2.*d-x))

        mass = quad(common, 0., 2.*d, points=[d])[0]
        first = quad(lambda x: x*common(x), 0., 2.*d, points=[d])[0]
        assert 0. < mass < 1. and abs(first-d*mass) < 2.e-9
        assert p(1.2)-common(1.2) >= 0.
        assert abs(common(.2*d)-common(1.8*d)) < 1.e-14


def test_tail_order_protects_strict_comparisons_and_rounding_guard():
    def envelope(a, b_, c, d):
        return dict(minus_left=a, minus_right=b_, plus_left=c, plus_right=d)
    assert b.decision(envelope(0., .01, .019, .024)) == "high"
    assert b.decision(envelope(.03, .04, .8, .95)) == "covered"
    assert b.decision(envelope(.98, .983, .99, 1.)) == "low"
    assert b.decision(envelope(.9, .92, .98, .99)) == "depends"
    assert b.decision(envelope(.02, .025, .03, .04)) == "unresolved"
    assert b.refine(envelope(.02, .025, .03, .04))
    assert not b.refine(envelope(.02, .021, .03, .04))
    for p in (.025, .975):
        assert b.fixed(p) == b.fixed(p-.8e-9) == b.fixed(p+.8e-9) == "unresolved"
    with pytest.raises(ValueError):
        b.decision(envelope(.2, .3, .1, .11))


def test_equalities_telescope_even_with_near_plateau_and_very_small_weight():
    law = b.Law([1.e-100, .025, .975], [-900., 100., -100.], [1.]*3, [.1]*3)
    row, runs, _ = b.evaluate(law, 1., [])
    assert len(runs) == 3 and row["cells"] == 32768
    assert row["single_status"] == "unresolved"
    assert row["all_averages"] == "unresolved"


@pytest.mark.parametrize("position,value", [(0, 0.), (0, .25), (1, np.nan), (2, -1.), (3, 0.)])
def test_malformed_inputs(position, value):
    inputs = [[1.], [0.], [.1], [1.]]
    inputs[position] = [value]
    with pytest.raises(ValueError):
        b.Law(*inputs)


def test_extreme_tail_and_invalid_cutoffs():
    law = b.Law([1.], [1000.], [1.], [.5])
    assert law.benchmarks(1.)["markov_global"] == 1.
    with pytest.raises(ValueError):
        law.sums(0., 100)
    with pytest.raises(ValueError):
        law.sums(1., 1)
    with pytest.raises(ValueError):
        b.log_tail_means(sqrt(.6), [.4, 1.])
