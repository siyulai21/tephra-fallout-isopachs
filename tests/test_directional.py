"""Geometry, directional coverage and inference checks for monotone thinning."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import approx_fprime

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import directional as dt, registry


def _xy(r, angle, domain):
    return np.column_stack((r*np.sin(angle)*domain.axis_scale, r*np.cos(angle)/domain.axis_scale))


def _mixed():
    return Observations([[0, 0], [5, 4], [5, 4], [2, 11], [18, 8], [38, 4]], np.log([91, 42, 38, 8, 3, 1]),
                        [0, 0, 0, 1, 1, 0], [0., .1, .3, 0., .1, .2], np.arange(6),
                        lower_censored=[0, 0, 0, 0, 1, 0], reported_minimum=[0, 1, 0, 0, 0, 0],
                        interval_log_upper=[np.nan]*4 + [np.log(5), np.nan])


def test_gap_convolution_matches_direct_integration_and_seam():
    # Two uncovered arcs, one straddling north, with repeated and nearby rays.
    bearings = np.deg2rad([72., 72., 72.000001, 210., 272.])
    theta = np.linspace(-np.pi, np.pi, 81)
    basis = dt._basis(theta)
    np.testing.assert_allclose(basis @ basis.T, np.cos((theta[:, None]-theta)/2)**12, atol=2.e-14)
    adjusted = basis @ dt._gap_coefficients(bearings)
    denominator = quad(lambda t: np.cos(t/2)**12, 0, 2*np.pi)[0]
    exact = [sum(quad(lambda x: np.cos((x-t)/2)**12, *np.deg2rad(arc))[0]
                 for arc in [(117.000001, 165.), (317., 387.)])/denominator for t in theta]
    np.testing.assert_allclose(adjusted, exact, atol=2.e-14)
    np.testing.assert_allclose(basis @ dt._gap_coefficients(bearings+2*np.pi), adjusted, atol=2.e-14)
    np.testing.assert_array_equal(dt._gap_coefficients([]), np.zeros(dt.BASIS_SIZE))
    np.testing.assert_array_equal(dt._gap_coefficients(np.arange(4)*np.pi/2), np.zeros(dt.BASIS_SIZE))


def test_parameter_gradient_including_limits_and_duplicate_locations():
    data = _mixed()
    q, theta = dt._chart(data.xy, EarthDomain.wgs84(47.))
    design = dt._design(q, theta, dt._gap_coefficients(theta[np.isfinite(q)]))
    params = np.random.default_rng(130).normal(size=dt.N_COEFFICIENTS)*.3
    sd = np.hypot(.63, data.log_sd)
    _, analytic = dt._objective(params, design, data, sd)
    numeric = approx_fprime(params, lambda x: dt._objective(x, design, data, sd)[0], 1.e-7)
    np.testing.assert_allclose(analytic, numeric, atol=2.e-5)
    _, slope = dt._profile(params, design)
    jac = dt._jacobian(slope, design[1])
    perturb = np.random.default_rng(71).normal(size=len(params))
    diff = [dt._profile(params + delta*perturb, design)[0] for delta in [-1.e-5, 1.e-5]]
    np.testing.assert_allclose((diff[1]-diff[0])/2.e-5, jac @ perturb, atol=1.e-7)


def test_fit_and_uncertainty_contract():
    data = _mixed()
    model = registry()[dt.FAMILY]
    field = model.fit(data, 64.)
    assert model.check(field) and not model.check(replace(field, converged=field.converged-1))
    permuted = replace(data, reported_minimum=None).subset(np.arange(5, -1, -1))
    other = dt.fit(permuted, 64.)
    np.testing.assert_array_equal(field.coefficients, other.coefficients)
    latent = field.distribution(data.xy)
    observed = field.distribution(data.xy, True, data.log_sd)
    np.testing.assert_array_equal(observed.means, latent.means)
    np.testing.assert_allclose(observed.variances-latent.variances,
                               (field.scatter**2 + data.log_sd**2)[None, :])
    assert np.isfinite(observed.score(data.reported_bounds())).all()
    with pytest.raises(ValueError, match="minimum"):
        dt.fit(data.reported_bounds(), 64.)
    with pytest.raises(ValueError, match="training"):
        dt.fit(data.subset([]), 64.)
    with pytest.raises(ValueError, match="factor"):
        dt.fit(data, 64., gap_factor=.5)
    with pytest.raises(ValueError, match="physical Earth"):
        field.distribution([[20000., 0.]])


def test_median_decreases_on_every_ray_with_shared_endpoints():
    field = dt.fit(_mixed(), -36.)
    radii = np.r_[0., np.geomspace(.01, field.domain.rho_max, 100)]
    theta, r = np.meshgrid(np.linspace(-np.pi, np.pi, 49), radii)
    xy = _xy(r.ravel(), theta.ravel(), field.domain)
    dist = field.distribution(xy)
    z = dist.quantile(.5).reshape(theta.shape)
    assert (np.diff(z, axis=0) < 0).all()
    np.testing.assert_allclose(z[:, 0], z[:, -1], atol=1.e-12)
    np.testing.assert_allclose(z[0], z[0, 0], atol=1.e-12)
    np.testing.assert_allclose(z[-1], z[0, 0]-27.5*np.log(2.5), atol=1.e-12)
    variance = dist.variances.reshape(theta.shape)
    np.testing.assert_allclose(variance[0], variance[-1], atol=1.e-12)


def test_radial_truncation_does_not_impose_a_gap():
    domain = EarthDomain.wgs84(32.)
    theta = np.arange(12)*np.pi/6
    data = Observations(_xy(np.linspace(1., 25., 12), theta, domain), 3+np.sin(theta),
                        np.zeros(12, bool), np.zeros(12), np.arange(12))
    base = dt.fit(data, 32., gap_factor=1.)
    adjusted = dt.fit(data, 32.)
    np.testing.assert_array_equal(base.coefficients, adjusted.coefficients)
    np.testing.assert_array_equal(base.factor, adjusted.factor)
    # A held sector must not participate in the coverage calculation.
    subset = dt.fit(data.subset(np.arange(6)), 32.)
    assert np.linalg.norm(subset.adjustment) > 0
