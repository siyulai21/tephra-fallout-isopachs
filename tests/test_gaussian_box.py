"""Positive integration, exact limits and adverse inputs for the joint event bounds."""
import numpy as np
import pytest
from scipy.special import log_ndtr, logsumexp
from scipy.stats import multivariate_normal

from benchmarks.wrapped_angular.gaussian_box import box_bounds, log_sinhc


def integrate_log_probability(lower, upper, mean, cov, order=24):
    """Direct tensor Gauss integration, independent of the conditional algebra."""
    roots, weights = np.polynomial.legendre.leggauss(order)
    ix = np.indices((order,)*len(lower)).reshape(len(lower), -1).T
    half = (upper - lower) / 2.
    nodes = lower + half * (1. + roots[ix])
    logw = np.sum(np.log(weights[ix] * half), axis=1)
    return logsumexp(logw + multivariate_normal.logpdf(nodes, mean, cov))


def test_three_dimensional_correlated_boxes():
    lo = np.array([-.2, -1., 2.])
    hi = lo + [.02, .19, .25]
    mu = np.array([[0., 0., 0.], [-2.2, 6., -2.], (lo+hi)/2])
    mean = np.broadcast_to(mu, (3, *mu.shape))
    cov = np.array([np.eye(3), [[2., .9, 0.], [.9, 1., -.4], [0., -.4, .6]],
                    [[1., -.999, 0.], [-.999, 1., 0.], [0., 0., .1]]])
    lower, upper = box_bounds(lo, hi, mean, cov)
    for i, j in np.ndindex(lower.shape):
        # The almost singular covariance puts some boxes beyond exp(-1000).
        # In the most severe corner log probabilities at orders 32 and 48
        # differed by 0.001. Check convergence at 64 and 80 before using it.
        order = 64 if (i, j) == (2, 1) else 32
        direct = integrate_log_probability(lo, hi, mean[i,j], cov[i], order)
        refined = integrate_log_probability(lo, hi, mean[i,j], cov[i], order+16)
        assert direct == pytest.approx(refined, abs=2.e-8)
        assert lower[i,j] <= refined <= upper[i,j] <= 0.


def test_one_dimensional_both_extreme_tails_and_collapsing_widths():
    means = np.array([-82., -22., .5, 23., 83.])[None, :, None]
    ordered = []
    for width in (.4, .04, .004, .0004):
        lo, hi = .5-width/2., .5+width/2.
        lower, upper = box_bounds([lo], [hi], means, [[[1.]]])
        a = np.abs(means[..., 0] - .5)
        b = log_ndtr(width/2. - a)
        exact = b + np.log(-np.expm1(log_ndtr(-width/2. - a) - b))
        assert np.all(lower <= exact + 1.e-9)
        assert np.all(upper >= exact - 1.e-9)
        ordered.append(upper-lower)
    assert (np.diff(ordered, axis=0) < 0.).all()
    np.testing.assert_allclose(lower[0, :2], lower[0, :-3:-1], atol=1.e-8)


def test_log_sinhc_near_zero_and_beyond_direct_overflow():
    z = np.array([0., 1.e-11, .00099, .001, .01, .1, 1., 35., 10000.])
    values = log_sinhc(z)
    np.testing.assert_array_equal(values, log_sinhc(-z))
    assert values[0] == 0.
    assert values[1] == pytest.approx(z[1]**2/6., rel=1.e-12, abs=0.)
    np.testing.assert_allclose(values[2:-1], np.log(np.sinh(z[2:-1])/z[2:-1]), atol=1.e-14)
    assert values[-1] == pytest.approx(z[-1] - np.log(2*z[-1]), abs=1.e-10)
    assert (values <= z**2/6. + 1.e-15).all()


@pytest.mark.parametrize("lo,hi,mu,cov", (
    ([0.], [0.], [[[0.]]], [[[1.]]]),
    ([-np.inf], [1.], [[[0.]]], [[[1.]]]),
    ([0.], [1.], [[[np.nan]]], [[[1.]]]),
    ([0.], [1.], [[[0.]]], [[[-1.]]]),
    ([0.], [1.], [[[0.]]], [[[1.]], [[1.]]]),
    ([0., 0.], [1., 1.], [[[0., .1]]], [[[1., .2], [.4, 1.]]]),
))
def test_invalid_rectangle_or_covariance_rejected(lo, hi, mu, cov):
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        box_bounds(lo, hi, mu, cov)
