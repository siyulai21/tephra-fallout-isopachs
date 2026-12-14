"""Checks of both sides of the implicit ceiling, including deterministic and tiny tails."""

import numpy as np
import pytest
from scipy.special import log_ndtr, logsumexp, ndtr

from benchmarks.wrapped_angular.enco_rearrangement import (
    SCORES, STEPS, coefficients, crossing, tangents,
)
from benchmarks.wrapped_angular.enco_rearrangement_check import (
    independent, one_normal, opposed, scalar_limit,
)


def test_marginal_tangents_bound_the_entire_score_grid():
    s = np.array([0., 1.e-14, 1.e-8, 1.e-6, .3, 2., 10., 32., 42.])
    r, a, b, g = coefficients(s)
    np.testing.assert_array_equal(a[:, 0], 0.)
    np.testing.assert_array_equal(b[:, 0], 1.)
    np.testing.assert_array_equal(g[:, 0], r)
    np.testing.assert_array_equal(a[-1, 1:], 1.)
    np.testing.assert_array_equal(b[-1, 1:], 0.)
    assert np.all(a >= 0.) and np.all(b >= 0.) and np.max(b) <= np.exp(512.)
    assert np.all(np.diff(g, axis=0) >= 0.)
    for x in np.r_[SCORES, SCORES[:-1]+.125]:
        lhs = np.exp(log_ndtr(x+s))
        rhs = a + b*np.exp(log_ndtr(x))
        assert (lhs <= rhs*(1.+2.e-12)).all()
    # Equality on the ordinary (nonconservative) rows, including tails.
    np.testing.assert_allclose(g[:, 4:], (a+b*r[:, None])[:, 4:], rtol=2.e-12, atol=0.)


def test_all_deterministic_and_unusable_denominators():
    t = np.array([1., 2., 3.])
    result = crossing(np.zeros((2, 1)), [0., 0.], t)
    for grid in range(2):
        for end in (result.tangent, result.secant):
            np.testing.assert_array_equal(end[grid, 0], [0., -np.inf, -np.inf])
    # No subtraction where B = T or B > T. The explicit first-moment cap remains.
    log_a, log_b = np.zeros((2, 1)), np.array([[0.], [1.]])
    np.testing.assert_array_equal(tangents(log_a, log_b, np.array([0.]), np.array([-.5])), [-.5])


def test_mixed_degenerate_tail_concentration_and_zero_secant():
    s = np.array([0., .9])
    means = np.array([np.log(1.5), .2])
    levels = np.array([1., 1.5, 3., 5., 1.e100])
    br = crossing((means+.5*s*s)[:, None], s, levels)
    assert np.isneginf(br.secant[:, 0, -1]).all()
    assert np.isfinite(br.tangent).all()
    for j, t in enumerate(levels):
        expected = 0. if t <= 1.5 else log_ndtr((.2-np.log(t-1.5))/.9)
        np.testing.assert_allclose(one_normal(means, s, t), expected, rtol=1.e-12)
        implicit = scalar_limit(means+.5*s*s, s, t)
        assert expected <= implicit + 1.e-9
        assert (br.secant[:, 0, j] <= implicit+1.e-9).all()
        assert (br.tangent[:, 0, j] >= implicit-1.e-9).all()


def test_dependence_affects_the_true_tail_despite_identical_marginal_bound():
    m, s, t = np.zeros(2), np.ones(2), 3.
    parallel = one_normal(m, s, t)
    opposite = opposed(m, s, t)
    separate = independent(m, s, t)
    np.testing.assert_allclose(np.exp(parallel), ndtr(-np.log(t/2.)), rtol=1.e-12)
    np.testing.assert_allclose(np.exp(opposite), 2.*ndtr(-np.arccosh(t/2.)), rtol=1.e-12)
    assert len({parallel, opposite, separate}) == 3
    assert max(parallel, opposite, separate) < scalar_limit(.5*s*s, s, t)


def test_component_columns_mixed_scales_and_direct_implicit_roots():
    rng = np.random.default_rng(72437)
    s = np.r_[0., .02, .25, .8, 1., 3., 5., 12.]
    table = rng.normal(-3., 4., size=(len(s), 11))
    table[:, 0] = -1100.
    table[0, 0] = 0.
    table[:, 1] += 1100.
    table[2:, 2] = -900.
    levels = np.array([.5, 2., 30., 1.e6, 1.e50, 1.e300])
    br = crossing(table, s, levels)
    assert br.secant.shape == (len(STEPS), table.shape[1], len(levels))
    assert (br.secant[0] <= br.secant[1]+1.e-10).all()
    assert (br.tangent[1] <= br.tangent[0]+1.e-10).all()
    for i, values in enumerate(table.T):
        limit = np.array([scalar_limit(values, s, v) for v in levels])
        assert (br.secant[:, i] <= limit+1.e-8).all()
        assert (br.tangent[:, i] >= limit-1.e-8).all()
        for p in (1., 1.2, 1.5, 2., 5., 8., 25.):
            cap = p*(logsumexp(values+.5*(p-1.)*s*s)-np.log(levels))
            assert (limit <= cap+1.e-8).all()


def test_bad_inputs():
    for s, z in (([np.nan], [1.]), ([.3], [0., 0.]), ([-1.], [1.]), ([0.], [-33., 0.])):
        with pytest.raises(ValueError):
            coefficients(s, z)
    for table, s, levels in (([1.], [1.], [1.]), ([[np.inf]], [1.], [1.]),
                             ([[1.]], [1., 1.], [1.]), ([[1.]], [1.], [0.])):
        with pytest.raises(ValueError):
            crossing(table, s, levels)
