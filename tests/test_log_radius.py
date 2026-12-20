"""Independent conditioning, geometry and approximation checks for log-radius GP."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.special import softmax
from scipy.stats import multivariate_normal, norm

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import log_radius as gp, registry


def points():
    return Observations([[0, 0], [12, 6], [12, 6], [-35, 9]], np.log([90, 50, 20, 4]),
                        np.zeros(4, bool), [0, .3, .2, .1], np.arange(4),
                        reported_minimum=[False, True, False, False])


def test_point_evidence_predictions_and_mixture_order():
    # Include a singular prior Gram matrix. Compare to direct joint Gaussian conditioning.
    data = points()
    domain = EarthDomain.wgs84(45.)
    query = np.array([[12, 6], [0, 9]])
    posterior = registry()[gp.FAMILY].fit(data, 45.)
    latent = posterior.distribution(query)
    observed = posterior.distribution(query, noise=True, log_sd=[.1, .4])
    assert gp.check(posterior)
    logs, means, variances, scatters = [], [], [], []
    for scale in gp.SCALES:
        for ranges in gp.RANGES:
            f = gp._features(np.vstack((data.xy, query)), domain, scale, ranges)
            covariance = f.covariance(f)
            for scatter in gp.SCATTERS:
                matrix = covariance[:4, :4] + np.diag(scatter**2 + data.log_sd**2)
                conditional = covariance[4:, :4] @ np.linalg.inv(matrix)
                logs.append(multivariate_normal.logpdf(data.log_value, f.mean[:4], matrix))
                means.append(f.mean[4:] + conditional @ (data.log_value - f.mean[:4]))
                variances.append(np.diag(covariance[4:, 4:] - conditional @ covariance[:4, 4:]))
                scatters.append(scatter)
    weights = softmax(logs)
    keep = np.sort(np.argsort(weights)[-len(latent.weights):])
    assert weights.sum() - weights[keep].sum() == pytest.approx(posterior.discarded_mass, abs=1.e-12)
    np.testing.assert_allclose(latent.weights, weights[keep]/weights[keep].sum(), rtol=1.e-9)
    np.testing.assert_allclose(latent.means, np.array(means)[keep], atol=1.e-10)
    np.testing.assert_allclose(latent.variances, np.array(variances)[keep], atol=1.e-10)
    np.testing.assert_allclose(observed.means, latent.means)
    np.testing.assert_allclose(observed.variances - latent.variances,
                               np.array(scatters)[keep, None]**2 + np.square([.1, .4]))


def _moments(fit, mean, kernel):
    """Recover latent marginals from the stored prediction factors."""
    z = np.linalg.solve(fit.factor, fit.sqrt_w[:, None]*kernel)
    return mean + kernel @ fit.alpha, kernel.diagonal() - np.sum(z*z, axis=0)


@pytest.mark.parametrize("upper", [np.nan, .45, .10000001])
def test_one_event_after_points_matches_truncated_normal(upper):
    # The other row shares the event's location. The latent Gram matrix is
    # singular, yet both rows carry independent known measurement variance.
    interval = np.isfinite(upper)
    data = Observations([[0., 0.], [1., 0.], [0., 0.]], [.1, -.3, .5], [True, False, False],
                        [.25, .15, .2], [1, 2, 3], lower_censored=[interval, False, False],
                        interval_log_upper=[upper, np.nan, np.nan])
    kernel = np.array([[1., .6, 1.], [.6, 1., .6], [1., .6, 1.]])
    mean = np.array([.4, -.1, .4])
    sd = np.hypot(.4, data.log_sd)
    points = kernel[1:, 1:] + np.diag(sd[1:]**2)
    gain = kernel[:, 1:] @ np.linalg.inv(points)
    mu = mean + gain @ (data.log_value[1:] - mean[1:])
    cov = kernel - gain @ kernel[1:]
    sigma = np.sqrt(cov[0, 0] + sd[0]**2)
    lo, hi = (.1, upper) if interval else (-np.inf, .1)

    # Integrate the noisy event directly, then use Gaussian conditioning on
    # that reading for the latent moments at both distinct positions.
    def integrand(y):
        expected = mu + cov[:, 0]*(y-mu[0])/sigma**2
        var = cov.diagonal() - cov[:, 0]**2/sigma**2
        return norm.pdf(y, mu[0], sigma)*np.r_[1., expected, var + expected**2]

    integral, _ = quad_vec(integrand, lo, hi, epsabs=1.e-15)
    expected = integral[1:4]/integral[0]
    result = gp._condition(data, mean, kernel, .4)
    prediction, variance = _moments(result, mean, kernel)
    log_density = multivariate_normal.logpdf(data.log_value[1:], mean[1:], points)
    assert result.log_evidence == pytest.approx(log_density + np.log(integral[0]), abs=1.e-8)
    np.testing.assert_allclose(prediction, expected, atol=1.e-10)
    np.testing.assert_allclose(variance, integral[4:]/integral[0] - expected**2, atol=1.e-10)


@pytest.mark.parametrize("scatter", gp.SCATTERS)
def test_isolated_upper_and_uninformative_limit(scatter):
    data = Observations([[0., 0.], [1., 0.]], [0., 1.e3], [True, True], [0., 0.], [1, 2])
    kernel = np.array([[3.25**2, 2.], [2., 1.]])
    delta = -kernel[:, 0]*np.sqrt(2/np.pi/(kernel[0, 0]+scatter**2))
    for n in (1, 2):
        gram = kernel[:n, :n]
        result = gp._condition(data.subset(slice(n)), np.zeros(n), gram, scatter)
        assert np.exp(result.log_evidence) == pytest.approx(.5, abs=1.e-10)
        mean, variance = _moments(result, np.zeros(n), gram)
        np.testing.assert_allclose(mean, delta[:n], atol=1.e-10)
        np.testing.assert_allclose(variance, gram.diagonal()-delta[:n]**2, atol=1.e-10)
        if n == 2:
            assert result.sqrt_w[1] == 0.


def test_dependent_upper_and_interval_against_joint_quadrature():
    data = Observations([[0, 0], [1, 0], [3, 0]], [.5, -.3, .1], [False, True, True],
                        [0., .15, .25], [1, 2, 3], lower_censored=[False, False, True],
                        interval_log_upper=[np.nan, np.nan, .45])
    kernel = np.array([[1., .6, .3], [.6, 1., .5], [.3, .5, 1.]])
    noisy = kernel + np.diag(.4**2 + data.log_sd**2)
    density = multivariate_normal(np.zeros(3), noisy)
    gain = kernel @ np.linalg.inv(noisy)
    variance = (kernel - gain @ kernel).diagonal()

    # Integrate the joint density over the two noisy readings. At fixed
    # readings the exact latent distribution is a multivariate normal.
    def integrand(x, y):
        readings = np.array([.5, y, x])
        mean = gain @ readings
        return density.pdf(readings)*np.r_[1., mean, variance + mean**2]

    def over_interval(y):
        return quad_vec(integrand, .1, .45, args=(y,), epsabs=1.e-13)[0]

    integral, _ = quad_vec(over_interval, -np.inf, -.3, epsabs=1.e-12)
    expected = integral[1:4]/integral[0]
    fit = gp._condition(data, np.zeros(3), kernel, .4)
    mu, var = _moments(fit, np.zeros(3), kernel)
    assert fit.log_evidence == pytest.approx(np.log(integral[0]), abs=1.e-6)
    np.testing.assert_allclose(mu, expected, atol=1.e-6)
    np.testing.assert_allclose(var, integral[4:]/integral[0] - expected**2, atol=1.e-6)


def test_two_tied_limits_retain_measurable_approximation_error():
    # Orthant probability for two noisy readings conditional on one field.
    data = Observations(np.zeros((2, 2)), [0., 0.], [True, True], [0., 0.], [1, 2])
    var = 3.25**2
    result = gp._condition(data, np.zeros(2), np.full((2, 2), var), .2)
    exact = .25 + np.arcsin(var/(var + .2**2))/(2*np.pi)
    assert .04 < exact - np.exp(result.log_evidence) < .05


def test_slow_parallel_sites_and_nonconvergence(monkeypatch):
    # A common latent value with many separate limits can oscillate with
    # constant damping. Always check the undamped fixed point.
    n = 32
    data = Observations(np.zeros((n, 2)), np.zeros(n), np.ones(n, bool), np.zeros(n), np.arange(n))
    kernel = np.full((n, n), 3.25**2)
    result = gp._condition(data, np.zeros(n), kernel, .2)
    assert 0 < np.exp(result.log_evidence) < .5
    assert np.all(result.sqrt_w > 0)

    def alternating(*args):
        alternating.sign *= -1
        return np.ones(n), alternating.sign*np.ones(n), np.zeros(n)

    alternating.sign = 1
    monkeypatch.setattr(gp, "censored_terms", alternating)
    with pytest.raises(ArithmeticError, match="did not converge"):
        gp._condition(data, np.zeros(n), kernel, .2)


def test_poles_rotation_and_observation_contract():
    data = points()
    field = gp.fit(data, 68.)
    axis = np.array([field.domain.axis_scale, 1/field.domain.axis_scale])
    rim = axis * field.domain.rho_max
    at_rim = field.distribution(np.vstack((rim*np.eye(2), -rim*np.eye(2))))
    for array in (at_rim.means, at_rim.variances):
        np.testing.assert_allclose(array, np.tile(array[:, :1], (1, 4)), atol=1.e-10)
    rotation = np.array([[.6, -.8], [.8, .6]])

    def rotate(xy):
        return ((xy/axis) @ rotation)*axis

    other = replace(data, xy=rotate(data.xy), reported_minimum=None).subset([3, 2, 0, 1])
    query = np.array([[0., 0.], [8., -9.], [-20., 30.]])
    np.testing.assert_allclose(gp.fit(other, 68.).distribution(rotate(query)).quantiles([.05, .5, .95]),
                               field.distribution(query).quantiles([.05, .5, .95]), atol=1.e-9)
    with pytest.raises(ValueError, match="minimum"):
        gp.fit(data.reported_bounds(), 0.)
    with pytest.raises(ValueError, match="training"):
        gp.fit(data.subset([]), 0.)
    with pytest.raises(ValueError, match="physical Earth"):
        field.distribution(np.array([[2.e4, 2.e4]]))
