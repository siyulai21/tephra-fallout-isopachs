"""Independent product quadrature for mixed partial-bed observations and fresh predictions."""

import numpy as np
import pytest
from scipy.special import logsumexp, roots_legendre
from scipy.stats import multivariate_normal

from benchmarks.wrapped_angular import partial_exposure as study
from src.empirical_isopach.core.observations import Observations


def reporting_example():
    """Two points, a partial bed, one upper and one interval with unequal sensor errors."""
    xy = np.array([[-1., -.5], [.5, .5], [1., .3], [-1.3, .1], [1.2, 1.1]])
    sd = np.array([.05, .21, .14, .32, .10])
    bare = Observations(xy, np.zeros(5), np.zeros(5, bool), sd, np.arange(11, 16))
    context = study.Continuation.from_training("crosswind-polar", xy, 1.)
    group = next(g for g in study.groups_for(bare, 1., context)
                 if g.fraction == .5 and g.length == 3. and g.noise == .55)
    mu = group.mean[0]
    point = mu[:2] + [.17, -.08]
    matrix = group.basis @ group.basis.T + group.noise**2 * group.fraction * study.local_kernel(xy, xy, group.length)
    matrix += np.diag(group.noise**2 * (1.-group.fraction) + sd**2 + 1.e-9)
    projection = np.linalg.solve(matrix[:2, :2], matrix[:2, 2:]).T
    mean = mu[2:] + projection @ (point - mu[:2])
    cov = matrix[2:, 2:] - projection @ matrix[:2, 2:] + np.eye(3)*1.e-11
    scale = np.sqrt(np.diag(cov))
    limits = mean + np.array([.1, -.2, -.4])*scale
    hi = mean[2] + .35*scale[2]
    readings = Observations(
        xy, np.r_[point, limits], [False, False, False, True, True], sd, bare.row_ids,
        lower_censored=[False, False, False, False, True],
        interval_log_upper=[np.nan, np.nan, np.nan, np.nan, hi],
        reported_minimum=[False, False, True, False, False],
    ).reported_bounds()
    return context, group, readings, matrix, mean, cov


def direct(events, mean, covariance, rate, order):
    """Integrate the original density times the reporting likelihood, without shifting."""
    z, w = roots_legendre(order)
    # The two infinite tails beyond nine marginal SDs cost at most 6 Phi(-9)
    # in absolute mass since the largest density multiplier is three.
    lower, upper = mean - 9*np.sqrt(covariance.diagonal()), mean + 9*np.sqrt(covariance.diagonal())
    lower[[0, 2]] = events.log_value[[0, 2]]
    upper[1] = events.log_value[1]
    upper[2] = events.interval_log_upper[2]
    scale, shift = .5*(upper-lower), .5*(upper+lower)
    nodes = np.meshgrid(*(shift[:, None] + scale[:, None]*z), indexing="ij")
    readings = np.stack(nodes, axis=-1).reshape(-1, 3)
    weights = np.einsum("i,j,k->ijk", w, w, w).ravel()*np.prod(scale)
    density = multivariate_normal.pdf(readings, mean, covariance)
    if rate:
        density *= rate * np.exp(-rate * (readings[:, 0] - lower[0]))
    mass = weights @ density
    law = weights*density/mass
    center = law @ readings
    return np.log(mass), center, ((readings-center).T*law) @ (readings-center)


def check_predictions(post, group, obs, matrix, mean, cov, context, tolerance):
    """Test both the original location of the partial reading and an unvisited site."""
    probes = np.r_[obs.xy[[2]], [[-1.4, .3]]]
    sensor = np.array([.14, .32])
    basis = study.basis(probes, 1., group.scale, group.amplitude, group.power, "wrapped", context)
    trend = study.transported_mean(probes, 1., group.scale, context)[0]
    completed = np.r_[obs.log_value[:2], mean]
    for noise in (False, True):
        cross = basis @ group.basis.T
        variance = np.sum(basis*basis, axis=1)
        if noise:
            cross += group.noise**2 * group.fraction * study.local_kernel(probes, obs.xy, group.length)
            variance += group.noise**2 + sensor**2
        weights = np.linalg.solve(matrix, cross.T).T
        expected = trend + weights @ (completed-group.mean[0])
        variance -= (weights*cross).sum(axis=1)
        variance += np.diag(weights[:, 2:] @ cov @ weights[:, 2:].T)
        actual = post.distribution(probes, noise, sensor).moments()
        np.testing.assert_allclose(actual, [expected, variance], rtol=0., atol=tolerance)


@pytest.mark.parametrize("rate", [0., 1., 3.])
def test_joint_completions_and_predictions_against_unshifted_quadrature(rate):
    context, group, obs, matrix, conditional, covariance = reporting_example()
    events = obs.subset(obs.censored)
    logmass, mean, cov = direct(events, conditional, covariance, rate, 64)
    previous = direct(events, conditional, covariance, rate, 32)
    for high, low in zip((logmass, mean, cov), previous, strict=True):
        np.testing.assert_allclose(high, low, rtol=0., atol=1.e-10)
    logpoint = multivariate_normal.logpdf(obs.log_value[:2], group.mean[0, :2], matrix[:2, :2])
    # Two shapes exercise the batched solver. Keep one fixed component so
    # there is no screening error or uncertainty over mixture membership.
    selected = study.tilted_selection(obs, events, [group], np.array([0, 1]), (1, len(group.mean)), rate)
    source = study.Proposal(1., obs, {0: group}, selected[:1], np.ones(1), {})
    for power, tolerance in ((12, .002), (14, .0008)):
        post = study.finish(source, context, power=power)
        y = np.stack([part[2][2:] for part in post.parts])
        assert np.all(y[:, 0] >= events.log_value[0]) and np.all(y[:, 1] <= events.log_value[1])
        assert np.all(y[:, 2] >= events.log_value[2]) and np.all(y[:, 2] <= events.interval_log_upper[2])
        logz = selected[0][2]["logz"]
        logz += logsumexp([r["log_evidence_correction"] for r in post.detail["corrections"]]) - np.log(2.)
        center = post.weights @ y
        variance = ((y-center).T*post.weights) @ (y-center)
        assert abs(logz - logmass - logpoint) < 1.e-4
        np.testing.assert_allclose(center, mean, rtol=0., atol=tolerance)
        np.testing.assert_allclose(variance, cov, rtol=0., atol=tolerance)
        check_predictions(post, group, obs, matrix, mean, cov, context, tolerance)
