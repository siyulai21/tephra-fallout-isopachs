"""Check the synthetic saturation convention against a mixed Gaussian event."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import roots_hermitenorm
from scipy.stats import norm

from benchmarks.wrapped_angular import calibration_instrument as exp
from src.empirical_isopach.core.likelihood import normal_log_event
from src.empirical_isopach.core.observations import Observations


@pytest.mark.parametrize("correlation_sign", [-1, 1])
def test_lower_and_upper_against_conditional_quadrature(correlation_sign):
    sd = np.hypot(np.array([0.85, 0.91]), np.sqrt(1e-9))
    load = np.array([0.65, correlation_sign * 0.53])
    mu = np.array([0.66, -0.36])
    limits = np.array([1.42, -1.18])
    bound = np.array([True, True])
    lower = np.array([True, False])
    z, w = roots_hermitenorm(96)
    means = mu + z[:, None] * load
    scores = normal_log_event(limits, means, sd, bound, lower)
    reflected = normal_log_event(-limits, -means, sd, bound, ~lower)
    np.testing.assert_allclose(scores, reflected, atol=1e-13, rtol=1e-13)
    got = w @ np.exp(scores.sum(axis=1)) / np.sqrt(2 * np.pi)
    var = load**2 + sd**2
    covariance = load.prod()
    other = np.sqrt(var[1] - covariance**2 / var[0])

    def conditional(x):
        mean = mu[1] + (x - mu[0]) * covariance / var[0]
        return norm.pdf(x, mu[0], np.sqrt(var[0])) * norm.cdf(limits[1], mean, other)

    reference = quad(conditional, limits[0], np.inf, epsabs=2e-14, epsrel=2e-13)[0]
    assert got == pytest.approx(reference, abs=2e-13)
    wrong = normal_log_event(limits, means, sd, bound, np.zeros(2, bool))
    assert abs(got - w @ np.exp(wrong.sum(axis=1)) / np.sqrt(2 * np.pi)) > 0.02


def fixed():
    t = np.log(np.array([0.2, 1.0, 100.0, 220.0] * 24))
    high = t >= np.log(100)
    data = Observations(
        np.column_stack([np.arange(96), np.ones(96)]), t, t == t[0], np.zeros(96), np.arange(1, 97)
    )
    capped = dataclasses.replace(data, log_value=np.minimum(t, np.log(100)), reported_minimum=high)
    return data, capped


def test_only_the_mask_changes_in_the_fit():
    data, capped = fixed()
    y = exp.ceiling(data, capped)
    np.testing.assert_array_equal(y.lower_censored, data.log_value >= np.log(100))
    np.testing.assert_array_equal(y.censored, y.lower_censored | data.censored)
    np.testing.assert_array_equal(y.log_value, capped.log_value)
    assert y.lower_censored.sum() == 48
    with pytest.raises(ValueError, match="Input pairing"):
        exp.ceiling(data, capped.subset(np.arange(95, -1, -1)))
    with pytest.raises(ValueError, match="replacements"):
        exp.ceiling(data, dataclasses.replace(capped, reported_minimum=None))
    with pytest.raises(ValueError, match="uncapped"):
        exp.ceiling(data, dataclasses.replace(capped, log_value=data.log_value))


def test_check_every_completion():
    d = exp.ceiling(*fixed())
    readings = d.log_value.copy()
    readings[d.lower_censored] += 0.5
    readings[d.censored & ~d.lower_censored] -= 0.25
    post = SimpleNamespace(data=d, parts=[(0, 0, readings)] * 8192)
    assert exp.completion(d, post)["count"] == 8192
    bad = readings.copy()
    bad[2] = d.log_value[2] - 0.25
    post.parts[248] = (0, 0, bad)
    with pytest.raises(ValueError, match="Outside observation bounds"):
        exp.completion(d, post)
