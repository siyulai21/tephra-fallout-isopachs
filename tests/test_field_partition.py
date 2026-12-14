"""Separate numerical, inferential and geological claims about local covariance."""
import json

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from benchmarks.wrapped_angular.field_partition import (
    check_endpoints, integrate_medians, latent, shells,
)
from benchmarks.wrapped_angular.helens_influence import (
    Conditional, conditional_law, odds_summary, shapley_bounds,
)
from benchmarks.wrapped_angular.helens_profile_fits import checked_cache, scenarios
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    DEFAULT_CONTINUATION, Continuation, basis, local_kernel, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import Group, Posterior


def small_model(fraction):
    domain = EarthDomain.wgs84(24.)
    xy = np.array([[3., 1.], [3., 1.], [4., -6.], [-2., 3.], [3., 9.]])
    axis = domain.axis_scale
    points = xy * [1./axis, axis]
    data = Observations(xy, [.4, .7, 1.2, 2., .3], [False]*5, [.5, .1, .2, 0., .4], np.arange(5))
    geo = Continuation.from_training(DEFAULT_CONTINUATION, xy, axis)
    noise, length = .55, 3.
    design = (12., 1., 2.)
    b = basis(xy, axis, *design, "wrapped", geo)
    mu = transported_mean(xy, axis, design[0], geo)
    gram = b @ b.T + noise**2*fraction*local_kernel(points, points, length)
    group = Group(*design, noise, fraction, length, mu, b, gram, 1., noise*np.sqrt(1.-fraction))
    samples = [(0, 4, data.log_value), (0, 88, data.log_value)]
    p = Posterior(axis, data, {0: group}, samples, np.array([.35, .65]), {}, "wrapped", geo)
    p._prepare()
    return p


@pytest.mark.parametrize("fraction", [0., .5, .97])
def test_partition_matches_independent_joint_gaussian(fraction):
    p = small_model(fraction)
    xy = np.array([[0., 0.], [3., 1.], [50., -10.], [3., 9.]])
    g = p.groups[0]
    metric = np.array([1./p.axis, p.axis])
    x = np.vstack((p.data.xy, xy))
    B = basis(x, p.axis, g.scale, g.amplitude, g.power, p.covariance, p.continuation)
    K = B @ B.T
    J = g.noise**2*g.fraction*local_kernel(x*metric, x*metric, g.length)
    n = len(p.data.xy)
    D = np.diag(p.data.log_sd**2 + g.independent**2 + 1.e-9)
    family = latent(p, xy)
    measurements = []
    for share in (0., .1, .5, .9, 1.):
        F, G = K + share*J, (1.-share)*J
        signal = F[:n,:n] + G[:n,:n] + D
        cross = F[n:,:n]
        coef = np.linalg.solve(signal, cross.T).T
        v = F[n:,n:] - coef @ cross.T
        target = family.distribution(share)
        mean = transported_mean(x, p.axis, g.scale, p.continuation)[[4, 88]]
        expected = mean[:, n:] + (p.data.log_value - mean[:,:n]) @ coef.T
        np.testing.assert_allclose(expected, target.means, atol=5.e-10, rtol=0.)
        np.testing.assert_allclose(target.variances, np.tile(v.diagonal(), (2,1)), atol=5.e-10, rtol=0.)
        measurements.append(multivariate_normal.logpdf(p.data.log_value, mean[0,:n], signal))
    np.testing.assert_allclose(measurements, measurements[0], atol=1.e-9, rtol=0.)
    with pytest.raises(ValueError):
        family.distribution(1.01)
    medians, _, differences = check_endpoints(p, xy, np.array([.2, .4, 0., .1]))
    assert max(differences.values()) < 1.e-9
    if fraction:
        assert np.max(np.abs(medians[0]-medians[2])) > 1.e-3
    else:
        np.testing.assert_array_equal(medians[0], medians[2])


def test_identical_constant_maps_reproduce_analytic_area_and_radial_partition():
    d = EarthDomain.wgs84(67.)
    xy = np.array([[150., -1.], [9., 10.]])
    cm = np.array([1.1, 7.3, 9.])
    rules = ((12, 8, .5), (20, 12, .25))
    result = integrate_medians(d, xy, lambda x: np.tile(np.log(cm)[:, None], (1, len(x))), rules, 17)
    edges, last = shells(d, xy)
    expected = np.pi * np.diff(edges**2)[:, None] * cm * 1.e-5
    np.testing.assert_allclose(result[-1]["layers_km3"], expected, rtol=1.e-10)
    np.testing.assert_allclose(result[-1]["outer_fraction"], 1. - (last/d.rho_max)**2, rtol=1.e-10)
    assert np.max(result[-1]["refinement"]) < 1.e-6


def test_conditional_density_factorizes_the_full_multivariate_point_likelihood():
    rng = np.random.default_rng(77392)
    a = rng.normal(size=(10, 8))
    gram = a @ a.T + .05*np.eye(10)
    y = rng.normal(size=10)
    mean = rng.normal(size=(4,10))
    for count in (1, 4, 9):
        point, mu, cov = conditional_law(y[:count], mean, gram)
        for i, m in enumerate(mean):
            expected = multivariate_normal.logpdf(y, m, gram)
            actual = point[i] + multivariate_normal.logpdf(y[count:], mu[i], cov)
            assert actual == pytest.approx(expected, abs=1.e-9)


def test_class_probability_endpoints_and_subset_interaction_sign():
    x = Conditional(np.log([[1., 1.], [2., 2.]]), None, None, np.array([12., 48.]), np.array([3., 30.]))
    bounds = odds_summary(x, np.log([.7, .3]), np.log([[.5], [.25]]), 0.)
    assert bounds["scale_48km_lo"] == pytest.approx(.5/1.5)
    assert bounds["scale_12km_hi"] == pytest.approx(1./1.5)
    assert bounds["scale_48km_hi"] == pytest.approx(2./2.5)
    effects = shapley_bounds({0:(1.,1.), 1:(3.,3.), 2:(2.,2.), 3:(7.,7.)}, 2)
    np.testing.assert_allclose(effects, [[3.5,3.5],[2.5,2.5]])
    with pytest.raises(ValueError, match="every profile"):
        shapley_bounds({0:(0.,0.)}, 2)
    conditions = list(scenarios())
    assert len(set((m, k) for _,m,k in conditions)) == len(conditions) == 12


def test_reuse_requires_exact_study_identity_and_undamaged_values(tmp_path):
    key = dict(engine="signed", mask=63)
    record = {"a":[1.,2.]}
    assert checked_cache(tmp_path, key, lambda: record) == record
    assert checked_cache(tmp_path, key, lambda: 1/0) == record
    item = next(tmp_path.glob("*.json"))
    modified = json.loads(item.read_text())
    modified["data"]["a"][0] = 4.
    item.write_text(json.dumps(modified))
    with pytest.raises(ValueError, match="checkpoint"):
        checked_cache(tmp_path, key, lambda: record)
    assert checked_cache(tmp_path, dict(key, mask=0), lambda: record) == record
