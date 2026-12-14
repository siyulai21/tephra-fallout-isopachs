"""Analytic cases, finite probability checks, and production derivative comparisons."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from benchmarks.wrapped_angular import enco_vent as v
from benchmarks.wrapped_angular.enco_vent_check import control
from benchmarks.wrapped_angular.enco_vent_study import check_archive, coefficient_groups
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular import geometry as geo


def law(support=0., opposing=.4, mode=None):
    return geo.Continuation(mode or (geo.LOCAL_DIRECTION if support else geo.CROSSWIND_POLAR),
                            6., (opposing,)*16, support)


def test_independent_dipole_orientation_and_curvature_from_production():
    for s, u, mode in [(3., 1., None), (12., 0., geo.TAPERED_ADVECTION),
                       (192., .4, geo.NORMALIZED_TRANSPORT), (48., 0., None)]:
        row = control((s, 2., 2.), law(u, mode=mode))
        if u and s > 3.:
            assert "curvature_richardson" not in row
        else:
            assert row["curvature_richardson"] < v.TOL_DERIVATIVE
    beta = np.zeros((3, 126))
    beta[:, [120, 121]] = [4., -2.]
    base = law(1., mode=geo.TAPERED_ADVECTION)
    np.testing.assert_allclose(v.gradient(12., base, [1, 2, 3], beta), np.tile([-.5, 1.], (3, 1)))
    with pytest.raises(ValueError):
        v.curvature((12., 1., 1.), base)
    shape = np.array([0, 1, 9])  # still air, north and south
    drift = v.gradient(3., law(), shape, beta)
    np.testing.assert_allclose(drift, [[0., 0.], [0., .05], [0., -.05]], atol=1.e-16)
    assert not v.gradient(3., base, shape, beta).any()


def test_nonzero_gradient_strict_hessian_and_positive_definite_support():
    # Construct an exactly centered, nondegenerate curvature law in still air.
    shape = np.array([0, 1, 2])
    a = law()
    design = (48., 1., 1.)
    c, w = v.curvature(design, a)
    beta = np.zeros((3, 120))
    beta[0, 1:8] = -c[0]*w/(w@w)
    p = v.classes(design, a, shape, beta, np.eye(120))
    np.testing.assert_allclose(p, [[0., .5, .5], [1., 0., 0.], [1., 0., 0.]], atol=1.e-13)
    q = v.classes(design, law(1.), shape, None, None)
    np.testing.assert_array_equal(q[:, 0], 1.)
    with pytest.raises(ArithmeticError):
        v.classes(design, a, shape, beta, np.zeros((120, 120)))
    group = SimpleNamespace(design=design, beta=beta, shape=shape, covariance=np.eye(120), index=np.arange(3))
    domain = EarthDomain.wgs84(21.)
    packet = SimpleNamespace(axis=domain.axis_scale, continuation=a, covariance="wrapped", groups=[group],
                             weights=np.array([.5, .5, 0.]))
    assert check_archive(packet, a, domain, 3)["zero_weight_components"] == 1
    group.index = np.array([0, 0, 1])
    with pytest.raises(AssertionError):
        check_archive(packet, a, domain, 3)
    group.index = np.arange(3)
    group.covariance[7, 8] = .001
    with pytest.raises(ArithmeticError):
        check_archive(packet, a, domain, 3)
    group.covariance[7, 8] = 0.
    group.covariance[-1, -1] = 0.
    with pytest.raises(np.linalg.LinAlgError):
        check_archive(packet, a, domain, 3)


def test_numerical_gaussian_integration_deterministic_ties_and_ray_union():
    for mu, var, cut in [(2., 1., 2.), (-2., 1., -1.), (1.4, .32, .4), (-3., 9., np.log(10.))]:
        def density(x):
            return np.exp(-.5*(x-mu)**2/var)/np.sqrt(2.*np.pi*var)
        integral, err = quad(density, cut, np.inf, epsabs=1.e-13, epsrel=1.e-13)
        assert err < 1.e-12
        np.testing.assert_allclose(v.strict(mu, var, cut), integral, atol=1.e-12, rtol=0.)
    np.testing.assert_array_equal(v.strict(np.array([0., 1., 1., 2.]), np.array([0., 0., 1., 0.]), 1.),
                                  [0., 0., .5, 1.])
    with pytest.raises(ValueError):
        v.strict(0., -1., 0.)
    # For two rays +Z,+Z the lower bound is exact. For +Z,-Z at a
    # positive threshold the upper is exact because events are disjoint.
    p = ndtr(-1.)
    r = v.fold_rays(np.array([[p, p]]), np.ones(1))
    np.testing.assert_allclose(r, [p, p, p, p, 2.*p])
    mixed = v.fold_rays(np.array([[1., 0.], [0., 1.]]), np.array([.5, .5]))
    np.testing.assert_array_equal(mixed, [.5, .5, .5, 1., 1.])


def test_isotropic_variance_all_rays_and_curved_covariance_identity():
    domain = EarthDomain.wgs84(-48.3)
    xy = v.contrast_points(domain)
    design = (48., 2., 1.)
    for a in (law(), law(.4, mode=geo.TAPERED_ADVECTION)):
        w = geo.basis(xy, domain.axis_scale, *design, "wrapped", a)
        dw = v.differences(w)
        q, err = v.contrast_variance(w, dw, None)
        assert err < 1.e-12
        assert np.max(np.ptp(q.reshape(10, 16), axis=1)) < 1.e-12
        m = v.differences(geo.transported_mean(xy, domain.axis_scale, design[0], a).T).T
        table, _ = v.finite(m, w, dw, np.flatnonzero(v.ECCENTRICITY == 0.), np.ones(18)/18.)
        assert np.max(np.ptp(table[:, :, :16], axis=2)) < 1.e-11
        f = np.linspace(-.3, .6, dw.shape[1])
        c = np.outer(f, f)+np.eye(len(f))
        z, error = v.contrast_variance(w, dw, c)
        assert error < 1.e-12
        np.testing.assert_allclose(z, q+(dw@f)**2, atol=1.e-14)


def test_full_branch_weights_at_zero_and_resolved_support():
    for x in (0., .37, 1.):
        a = law(opposing=x)
        shape = v.prior_weights(a).reshape(3, -1)
        np.testing.assert_allclose(shape.sum(axis=1), np.array([1., x/2., x/2.])/(1.+x))
        np.testing.assert_allclose(shape[:, v.ECCENTRICITY[:294] == 0.].sum(), .25)
        total = np.zeros((4, 3))
        for design, s, w, b, c in coefficient_groups(a, None):
            total[geo.SCALES.index(design[0])] += w@v.classes(design, a, s, b, c)
        np.testing.assert_allclose(total.sum(axis=1), .25)
        np.testing.assert_allclose(total[:, 0], .25*.75)
