"""Closed-form and independent checks of the position-only radial diagnostic."""

from itertools import product

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr, roots_hermitenorm
from scipy.spatial.distance import pdist

from benchmarks.wrapped_angular.enco_radial_prior import (
    CAPS, GEOMETRIES, REACHES, RIM_DIAMETER, SCALES, TOLERANCE, Variance,
    contraction, profiles, residual, spectrum, still_air, wedge,
)
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import (
    LOCAL_DIRECTION, NORMALIZED_TRANSPORT, SHAPES, TAPERED_ADVECTION, Continuation,
    basis, heat_weights, transported_mean,
)


def test_spectrum_and_universal_variance():
    for power in (1., 2.):
        energy = heat_weights(power)**2
        np.testing.assert_allclose(spectrum(power), energy/energy.sum(), rtol=0., atol=1.e-10)
    domain = EarthDomain.wgs84(-75.)
    r = np.r_[0., np.geomspace(1.e-6, domain.rho_max, 101), RIM_DIAMETER]
    ceiling = wedge(domain.authalic_radius_km)[0]["v_upper"]
    for scale, (amp, p), inner in product(SCALES, GEOMETRIES, (0., 100., domain.rho_max)):
        v = residual(r, scale, amp, p, inner, 1.)
        assert v.total.max() <= ceiling and v.vent <= 28./3.
        assert np.all(v.covariance >= 0.) and np.all(v.increment >= 0.)
        assert v.increment[0] == 0. and v.delta[0] == 0. and v.covariance[0] == v.vent
        np.testing.assert_allclose(v.total+v.vent-2.*v.covariance, v.increment, atol=2.e-14, rtol=0.)


def test_basis_controls_poles_inner_boundary_regularization_and_pairwise_contraction():
    domain = EarthDomain.wgs84(55.)
    r = np.r_[0., .1, 3., 10.-1.e-7, 10., 10.+1.e-7, 30., 300., 1000., 10000.,
              np.nextafter(RIM_DIAMETER, 0.), RIM_DIAMETER, domain.rho_max]
    a = np.arange(len(r))*2.637
    xy = np.column_stack((r*np.sin(a)*domain.axis_scale, r*np.cos(a)/domain.axis_scale))
    for scale, geom in product(SCALES, GEOMETRIES):
        c = Continuation(LOCAL_DIRECTION, 10., (.5,)*16, .83)
        v = residual(r, scale, *geom, c.inner_radius_km, c.support)
        w = basis(xy, domain.axis_scale, scale, *geom, "wrapped", c)[:, 1:]
        for cap in (None, *CAPS):
            if cap is None:
                vec, var = w, v
            else:
                factor = contraction(v.increment, cap)
                vec = w[0]+factor[:, None]*(w-w[0])
                var = v.shrink(cap)
                np.testing.assert_array_equal(vec[0], w[0])
                assert np.all(pdist(vec) <= pdist(w)+TOLERANCE)
                assert np.max(np.exp(var.increment/2.)) <= cap
                gram = vec@vec.T
                assert np.linalg.eigvalsh(gram).min() > -1.e-10
            expected = (var.zero, var.angular, var.local, var.total, var.covariance, var.increment)
            direct = (np.sum(vec[:, :7]**2, axis=1), np.sum(vec[:, 7:119]**2, axis=1),
                      np.sum(vec[:, 119:]**2, axis=1), np.sum(vec**2, axis=1), vec@vec[0],
                      np.sum((vec-vec[0])**2, axis=1))
            np.testing.assert_allclose(expected, direct, rtol=0., atol=TOLERANCE)


def test_moments_against_direct_correlated_at_vent_and_remote_quadrature():
    z, weights = roots_hermitenorm(48)
    a, b = np.meshgrid(z, z)
    z = np.vstack((a.ravel(), b.ravel()))
    mass = np.outer(weights, weights).ravel()/(2.*np.pi)
    w = np.array([[1.1, 0.], [.4, .1], [2.8, 1.9], [1.1, 1.e-10]])
    trend = np.array([np.log(100.), 1.3, -5., 2.4])
    v = Variance(w[:, 0]**2, w[:, 1]**2, np.zeros(len(w)), w[0]@w[0], w@w[0],
                 np.sum((w-w[0])**2, axis=1))
    p = profiles(v)
    assert p["log_ratio_of_means"][1] < 0. < p["log_mean_of_ratio"][1]
    capped = []
    for prefix, cap in (("", None), ("cap2_", 2.), ("cap10_", 10.)):
        vec = w if cap is None else w[0]+contraction(v.increment, cap)[:, None]*(w-w[0])
        y = np.exp(trend[:, None]+vec@z)
        mean = y@mass
        ratios = (y/y[0])@mass
        if cap is not None:
            capped.append((mean, ratios))
        for key, value in (("log_mean_over_median", np.log(mean)-trend),
                           ("log_ratio_of_means", np.log(mean/mean[0])-trend+trend[0]),
                           ("log_mean_of_ratio", np.log(ratios)-trend+trend[0])):
            np.testing.assert_allclose(p[prefix+key], value, rtol=0., atol=TOLERANCE)
    mean, ratios = np.mean(capped, axis=0)
    np.testing.assert_allclose(np.log(mean/mean[0]), trend-trend[0]+p["mix_log_ratio_of_means"],
                               rtol=0., atol=TOLERANCE)
    np.testing.assert_allclose(np.log(ratios), trend-trend[0]+p["mix_log_mean_of_ratio"],
                               rtol=0., atol=TOLERANCE)
    assert np.max(np.exp(p["mix_log_mean_of_ratio"])) <= 6.
    assert p["mix_log_ratio_halfwidth95"][0] == 0.
    for i in range(1, len(w)):
        sigma = np.sqrt([v.shrink(cap).increment[i] for cap in CAPS])
        q = brentq(lambda t: ndtr(t/sigma).mean()-.975, 0., 10., xtol=1.e-20)
        np.testing.assert_allclose(p["mix_log_ratio_halfwidth95"][i], q, rtol=1.e-9, atol=0.)


def test_original_and_alternative_wedge_allowances_all_dilutions_and_bearings():
    radius = EarthDomain.wgs84(0.).authalic_radius_km
    bounds = wedge(radius)
    shape = np.asarray(SHAPES)
    i = np.flatnonzero((shape[:, 0] == 30.) & (shape[:, 1] == .98))
    np.testing.assert_equal(len(i), 16)
    a = shape[i, 2]
    r, theta = np.meshgrid(np.linspace(800., 900., 3), np.deg2rad([-.5, 0., .5]))
    axes = a[:, None]+theta.ravel()
    xy = (r.ravel()[None, :, None]*np.stack((np.sin(axes), np.cos(axes)), axis=-1)).reshape(-1, 2)
    for mode, unresolved in product((LOCAL_DIRECTION, NORMALIZED_TRANSPORT, TAPERED_ADVECTION), (0., 1.)):
        continuation = Continuation(mode, 0., (unresolved,)*16, 1.)
        logged = transported_mean(xy, 1., 192., continuation)
        prior = np.exp(continuation.log_shape_prior).reshape(3, -1)
        np.testing.assert_allclose(prior[:, i].sum()/4., 1./96., atol=1.e-14, rtol=0.)
        label = "archived" if mode == LOCAL_DIRECTION else mode
        floor = next(item["log_trend_lower"] for item in bounds if item["mode"] == label)
        by_axis = logged.reshape(3, len(shape), 16, -1)[:, i, np.arange(16), :]
        assert np.all(by_axis >= floor-TOLERANCE)
    assert all(item["log_excess"] > 0. for item in bounds if item["mode"] == "archived")


def test_still_air_decreases_even_when_physical_mean_increases():
    r = np.r_[0., 3., 30., 300., 1000., 6000., RIM_DIAMETER]
    xy = np.column_stack((r, np.zeros_like(r)))
    shape = np.asarray(SHAPES)
    for scale in SCALES:
        logged = transported_mean(xy, 1., scale)[shape[:, 1] == 0.]
        for row, reach in zip(logged, REACHES, strict=True):
            original = still_air(r, scale, reach)
            np.testing.assert_allclose(row-row[0], original, rtol=0., atol=TOLERANCE)
            assert np.all(np.diff(original) < 0.)
    shift = residual(r, 192., 2., 1., 0., 0.).delta
    assert (still_air(r, 192., 10000.)+shift).max() > 0.


def test_invalid_parameters_are_rejected():
    for r in ([-1., 3.], [np.nan], 42.):
        with pytest.raises(ValueError):
            residual(r, 3., 1., 1., 0., 0.)
    for cost, factor in ((-1., 2.), (0., 1.), (np.inf, 2.), (0., np.nan)):
        with pytest.raises(ValueError):
            contraction(cost, factor)
