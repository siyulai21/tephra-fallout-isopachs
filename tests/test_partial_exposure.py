"""Checks independent of the observed field-survey outcomes."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from benchmarks.wrapped_angular import partial_exposure as study
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import regional


def reports(x, lower):
    n = len(x)
    return Observations(
        np.zeros((n, 2)), x, np.ones(n, bool), np.zeros(n), np.arange(n), lower_censored=lower
    )


@pytest.mark.parametrize("rate", [1.0, 3.0])
def test_fraction_density_by_independent_integration(rate):
    lo, mu, variance = 0.23, 0.93, 0.57
    sd = np.sqrt(variance)
    obs = reports([lo], [True])
    shift, factor = study.tilt(np.array([mu]), np.array([[variance]]), obs, rate)
    exact = quad(lambda y: rate * np.exp(-rate * (y - lo)) * norm.pdf(y, mu, sd), lo, np.inf, epsabs=1.0e-12)[
        0
    ]
    test = np.exp(factor) * norm.sf(lo, mu + shift.item(), sd)
    assert test == pytest.approx(exact, abs=2.0e-12)
    shift, factor = study.tilt(np.array([mu]), np.array([variance]), obs, 1.0e3)
    concentrated = np.exp(factor + norm.logsf(lo, mu + shift.item(), sd))
    assert concentrated == pytest.approx(norm.pdf(lo, mu, sd), rel=0.002)


def test_correlation_moves_the_nonminimum_reading_too():
    m = np.array([0.4, 1.7])
    C = np.array([[2.0, -0.8], [-0.8, 1.3]])
    a, b = 0.2, 1.1
    rate = 3.0
    events = reports([a, b], [True, False])
    shift, factor = study.tilt(m, C, events, rate)
    assert shift[1] == pytest.approx(2.4)

    def integral(mu, rate):
        def integrand(x):
            conditional = mu[1] + C[1, 0] * (x - mu[0]) / C[0, 0]
            sd = np.sqrt(C[1, 1] - C[0, 1] ** 2 / C[0, 0])
            weight = rate * np.exp(rate * (a - x)) if rate else 1.0
            return weight * norm.pdf(x, mu[0], np.sqrt(C[0, 0])) * norm.cdf(b, conditional, sd)

        return quad(integrand, a, np.inf, epsabs=1.0e-20, epsrel=2.0e-11)[0]

    assert integral(m, rate) == pytest.approx(np.exp(factor) * integral(m + shift, 0.0), rel=1.0e-9)
    # Ignoring the off-diagonal impact changes the likelihood substantially.
    assert abs(np.exp(factor) * integral(m + [shift[0], 0.0], 0.0) - integral(m, rate)) > 0.01


def small_observations():
    return Observations(
        np.array([[0.1, 0.2], [0.2, 1.0], [0.3, 0.4], [10.0, 5.0]]),
        [1.0, -0.2, 0.8, 1.1],
        [False, False, True, True],
        [0.05, 0.0, 0.1, 0.13],
        np.arange(2, 6),
        lower_censored=[False, False, True, False],
        interval_log_upper=[np.nan, np.nan, 2.0, np.nan],
        reported_minimum=[False, True, False, False],
    )


def test_exact_point_conditioning_and_evidence_independent_linear_system():
    data = small_observations().reported_bounds()
    geometry = study.Continuation.from_training("crosswind-polar", data.xy, 1.0, data.xy)
    group = next(study.groups_for(data, 1.0, geometry))
    idx = 5
    score, means, C = study.condition_points(data, group)
    cov = group.gram + np.diag(group.independent**2 + data.log_sd**2 + 1.0e-9)
    z = data.log_value[0]
    np.testing.assert_allclose(score[idx], norm.logpdf(z, group.mean[idx, 0], np.sqrt(cov[0, 0])))
    np.testing.assert_allclose(
        means[idx], group.mean[idx, 1:] + cov[1:, 0] / cov[0, 0] * (z - group.mean[idx, 0])
    )
    np.testing.assert_allclose(C, cov[1:, 1:] - np.outer(cov[1:, 0], cov[0, 1:]) / cov[0, 0], atol=1.0e-10)
    t = study.tilt(means, C, data.subset(data.censored), 1.0)[0]
    np.testing.assert_allclose(t, -C[:, 0])


def test_threshold_limit_with_same_components_and_both_scrambles(monkeypatch):
    data = small_observations().reported_bounds()
    for module in (study, regional):
        for name in ("GEOMETRIES", "NOISES", "SCALES", "ARCHIVES"):
            monkeypatch.setattr(module, name, getattr(module, name)[:1])
    geometry = study.Continuation.from_training("crosswind-polar", data.xy, 1.0, data.xy)
    latitude = 36.0
    with using_numerics("accelerated"):
        baseline = regional.Posterior.fit(data, latitude, power=7, continuation=geometry)
        alternative = study.finish(study.build(data, baseline.axis, geometry, 0.0), geometry, power=7)
    assert baseline.detail["retained"] == alternative.detail["retained"]
    np.testing.assert_allclose(baseline.weights, alternative.weights, rtol=1.0e-8, atol=1.0e-12)
    for (g, j, u), (h, k, v) in zip(baseline.parts, alternative.parts, strict=True):
        assert g == h and j == k
        np.testing.assert_allclose(u, v, atol=1.0e-9)
    test = study.finish(study.build(data, baseline.axis, geometry, 1.0), geometry, power=7)
    # Conditional on a completed reading, solve the original Gaussian system.
    k = 11
    group_id, j, y = test.parts[k]
    group = test.groups[group_id]
    cov = group.gram + np.diag(group.independent**2 + test.data.log_sd**2 + 1.0e-9)
    alpha = np.linalg.solve(cov, y - group.mean[j])
    expected = group.mean[j] + group.basis @ (group.basis.T @ alpha)
    actual = test.distribution(test.data.xy).means[k]
    np.testing.assert_allclose(actual, expected, rtol=1.0e-9, atol=1.0e-9)


def test_reject_invalid_rates_and_nonrelease_inputs():
    data = small_observations()
    with pytest.raises(ValueError, match="signed point"):
        study.posterior_for(data.reported_bounds(), 40.0, "crosswind-polar", "threshold")
    with pytest.raises(ValueError, match="exact points"):
        study.tilt(np.ones(4), np.ones(4), data, 1.0)
    for rate in [-1.0, np.inf, np.nan]:
        with pytest.raises(ValueError, match="rate"):
            study.tilt(np.ones(1), np.ones(1), reports([0], [True]), rate)
