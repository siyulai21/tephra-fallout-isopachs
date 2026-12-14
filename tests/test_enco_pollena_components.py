"""Positive integral, honest masking and discrete endpoint controls for Pollena."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erfcx

from benchmarks.wrapped_angular.enco_pollena_components import Forecast, gaussian_block, one_step, tail
from benchmarks.wrapped_angular.enco_pollena_mask import continuous, discrete


def test_block_predictions_use_no_held_value():
    rng = np.random.default_rng(230472)
    z = rng.normal(size=(9, 5))
    covariance = z @ z.T+np.eye(9)*.15
    permanent = np.array([0, 3, 7, 8])
    complete = np.array([1, 5, 6, 2, 4])
    values = rng.normal(size=9)
    means = rng.normal(size=(17, 9))
    for k, held in enumerate(complete):
        expected = one_step(held, values, means, covariance)
        other = np.delete(np.arange(5), k)

        def predict(y):
            a, b, c = gaussian_block(complete, permanent, y, means, covariance)
            f, g, h = gaussian_block([k], other, y[complete], b, c)
            return a+f, g[:, 0], h.item()

        result = predict(values)
        altered = values.copy()
        altered[held] = 1.e12
        for a, b, c in zip(result, predict(altered), expected, strict=True):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(a, c, rtol=1.e-12, atol=1.e-12)
    with pytest.raises(ValueError):
        gaussian_block([0], permanent, values, means, covariance)


@pytest.mark.parametrize("rate", [0., 1., 3.])
def test_conditional_tail_against_positive_untilted_mixture_integral(rate):
    fc = Forecast(np.log([.2, .45, .35]), np.array([-2., .54, 2.]), np.array([.8, .13, 1.8]))
    ell = np.log(.9)
    x = np.array([ell, ell+.2, 1., 2., 3.6])

    def density(y):
        gaussian = np.exp(-.5*(y-fc.mu)**2/fc.var)/np.sqrt(2.*np.pi*fc.var)
        return np.exp(rate*(ell-y))*np.dot(np.exp(fc.logw), gaussian)

    mass = np.array([quad(density, a, np.inf, epsabs=1.e-15, epsrel=1.e-12)[0] for a in x])
    computed = tail(fc, ell, x, rate)
    np.testing.assert_allclose(computed, np.log(mass/mass[0]), rtol=1.e-10, atol=1.e-11)
    assert computed[0] == 0. and (np.diff(computed) < 0.).all()
    # A mixture of independently normalized predictive terms ignores reweighting by the part.
    wrong = sum(np.exp(fc.logw[j]+tail(Forecast(np.zeros(1), fc.mu[[j]], fc.var[[j]]), ell, x, rate))
                for j in range(3))
    assert np.max(np.abs(wrong-np.exp(computed))) > 1.e-3


def test_severe_lower_tail_and_atoms_at_a_ratio():
    fc = Forecast(np.zeros(1), np.array([-60.]), np.array([.04]))
    ell, rate = 0., 3.
    x = np.array([.1, 1., 5.])
    z = (ell+60.+rate*.04)/np.sqrt(.08)
    y = z+x/np.sqrt(.08)
    independent = (z-y)*(z+y)+np.log(erfcx(y)/erfcx(z))
    np.testing.assert_allclose(tail(fc, ell, x, rate), independent, atol=1.e-10, rtol=0.)
    # Two historical ratios equal 1.25. Only the larger two strictly exceed it.
    pred, rank = discrete(5, 4, [5, 10, 20, 60], [4, 8, 10, 10])
    np.testing.assert_array_equal(pred, [.5, .25, .25, 0., 0.])
    assert rank["cdf_left"] == 0. and rank["cdf_right"] == .5 and rank["covered_50"]
    # A deterministic prediction of the exposed part cannot contain a positive missing thickness.
    p, details = discrete(5, 4, [1], [1])
    np.testing.assert_array_equal(p, 0.)
    assert details["cdf_left"] == details["cdf_right"] == 1.
    assert not details["covered_95"] and not details["covered_50"]
    p, details = discrete(4, 4, [1], [1])
    assert details["cdf_left"] == 0. and details["cdf_right"] == 1. and details["covered_95"]


def test_predictive_scores_respect_coverage_and_underflow():
    prob, report = continuous(np.array([-.1, -.7, -2., -50., -1000., np.log(.5)]))
    assert report["underflowed"] == 1 and prob[-1] == 0.
    assert report["covered_50"] and report["covered_95"]
    forecast = Forecast(np.array([0.]), np.array([0.]), np.array([1.]))
    with pytest.raises(ValueError):
        tail(forecast, 0., [-1.], 1.)
    with pytest.raises(ValueError):
        tail(forecast, 0., [1.], -1.)
    with pytest.raises(ValueError):
        discrete(5, 0, [1], [1])
