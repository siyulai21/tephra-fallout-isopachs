"""Independent conditioning, geometry and approximation checks for log-radius GP."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import minimize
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


def test_event_mode_matches_direct_optimization():
    data = Observations([[0, 0], [1, 0], [3, 0]], [.5, -.3, .1], [False, True, True],
                        [0., .15, .25], [1, 2, 3], lower_censored=[False, False, True],
                        interval_log_upper=[np.nan, np.nan, .45])
    kernel = np.array([[1., .6, .3], [.6, 1., .5], [.3, .5, 1.]])
    sd = np.hypot(.4, data.log_sd)

    def objective(f):
        lp = norm.logpdf(.5, f[0], sd[0]) + norm.logcdf(-.3, f[1], sd[1])
        lp += np.log(norm.cdf(.45, f[2], sd[2]) - norm.cdf(.1, f[2], sd[2]))
        return .5*f @ np.linalg.solve(kernel, f) - lp

    mode = minimize(objective, np.zeros(3), method="BFGS", tol=1.e-7)
    assert mode.success
    result = gp._condition(data, np.zeros(3), kernel, .4)
    np.testing.assert_allclose(kernel @ result.alpha, mode.x, atol=1.e-6)
    # Estimate the posterior precision independently by central differences.
    h = np.eye(3)*1.e-4
    precision = np.array([[(objective(mode.x+i+j) - objective(mode.x+i-j)
                            - objective(mode.x-i+j) + objective(mode.x-i-j))/4.e-8
                           for i in h] for j in h])
    assert result.log_evidence == pytest.approx(
        -mode.fun - .5*np.linalg.slogdet(kernel @ precision)[1], abs=1.e-6)


def test_single_upper_limit_exposes_laplace_error():
    # By symmetry the true evidence is 1/2. Convergence alone cannot certify it.
    limit = Observations([[0., 0.]], [0.], [True], [0.], [1])
    kernel = np.array([[3.**2 + 1.25**2]])
    fit = gp._condition(limit, np.zeros(1), kernel, .2)
    assert np.exp(fit.log_evidence) == pytest.approx(.33999152, abs=1.e-7)
    assert (kernel @ fit.alpha)[0] == pytest.approx(-.541457, abs=1.e-6)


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
