"""Independent checks for the conditional intercept simulation."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks.wrapped_angular.calibration_condition import (
    BUDGETS, METHODS, decision, dispersion, sample, split_covariance, summarize,
)


def test_gaussian_intercept_decomposition_and_constant_grid():
    rng = np.random.default_rng(465)
    factors = rng.normal(size=(14, 14))
    covariance = factors @ factors.T + .1*np.eye(14)
    remainder, sigma = split_covariance(covariance)
    reconstructed = remainder @ remainder.T
    reconstructed[0, 0] += sigma*sigma
    np.testing.assert_allclose(reconstructed, covariance, rtol=1e-13, atol=1e-13)
    observed = 1./np.linalg.inv(covariance)[0, 0]
    assert sigma*sigma == pytest.approx(observed, rel=1e-13)
    b = rng.normal(size=(50, 14))
    b[:, 0] = 4.
    shift = rng.standard_normal(13) @ remainder.T
    v = np.exp(b @ shift).sum()
    for z in (-1.4, 0., 2.3):
        drawn = shift.copy()
        drawn[0] += sigma*z
        expected = np.exp(b @ drawn).sum()
        assert v*np.exp(4.*sigma*z) == pytest.approx(expected, rel=1e-13)


def test_population_bins_and_conditional_sampler():
    group = SimpleNamespace(design=(1., 1., 1.), index=np.arange(3), shape=np.arange(3), beta=np.zeros((3, 2)))
    regional = SimpleNamespace(weights=np.array([.25, .5, .25]), groups=[group])
    factors = [split_covariance(np.diag([.25, 1.]))]
    first, sd = sample(regional, factors, METHODS[0], BUDGETS[0], 0, 0)
    second, _ = sample(regional, factors, METHODS[0], BUDGETS[0], 1, 0)
    assert np.all(sd == 2.) and np.all(first.beta[:, 0] == 0.)
    assert first.beta[:, 1].std() == pytest.approx(1., abs=.04)
    assert not np.allclose(first.beta, second.beta)
    np.testing.assert_array_equal(first.shape, np.repeat([0, 1, 2], [1024, 2048, 1024]))
    np.testing.assert_array_equal(first.shape, second.shape)
    np.testing.assert_allclose(first.weights.sum(), .5)


def test_constant_probability_limits_and_unchanged_refined_grid():
    n = BUDGETS[0]
    arrays = {key: np.ones((2, n//2)) for key in ("v0", "sd", "refined")}
    row = summarize(arrays, METHODS[0], n, np.exp(-1.))
    assert row["cdf"] == pytest.approx(ndtr(-1.))
    assert row["lower"] < row["cdf"] < row["upper"] and row["status"] == "inside"
    assert row["variance_ratio"] == 0. and row["max_grid_change"] == 0. and row["cdf_shift"] == 0.
    for p, status in ((.001, "below"), (.025, "unresolved"), (.999, "above")):
        assert decision(np.full((2, n//2), p))["status"] == status
    assert dispersion(np.array([[True, False], [False, False]])) == .25
