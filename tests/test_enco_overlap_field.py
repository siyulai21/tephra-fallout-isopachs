"""Illustrations for the post hoc exact-field argument. No archived survey input."""

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from src.empirical_isopach.models.wrapped_angular import geometry as geo


SCALE = 12.
DESIGN = (SCALE, 2., 1.)
LAW = geo.Continuation(geo.CROSSWIND_POLAR, .5, (.2,)*16, 0.)
ALTERNATE = replace(LAW, mode=geo.NORMALIZED_TRANSPORT)
SELECTION = np.flatnonzero([(e == .6 and angle == 0.) for reach, e, angle in geo.SHAPES])[:3]


def coordinates(radius, angle):
    return np.column_stack((radius*np.sin(angle), radius*np.cos(angle)))


def offset():
    reach, eccentricity, _ = np.asarray(geo.SHAPES).T
    return np.tile(geo.log_planar_amplification(SCALE, reach, eccentricity), 3)/4.


def matrix(xy, law=LAW):
    return geo.basis(xy, 1., *DESIGN, "wrapped", law)


def test_original_coordinates_exterior_limit_and_actual_inner_knot():
    xy = coordinates(np.array([1.e-12, 40., 12000.]), np.array([0., .5, -2.]))
    b = matrix(xy)
    assert b.shape == (3, 120)
    np.testing.assert_array_equal(b, matrix(xy, ALTERNATE))
    np.testing.assert_array_equal(b[:, 0], 4.)
    mu = geo.transported_mean(xy, 1., SCALE, LAW)
    revised = geo.transported_mean(xy, 1., SCALE, ALTERNATE)
    np.testing.assert_allclose(revised, mu-4.*offset()[:, None], rtol=0., atol=1.e-12)
    np.testing.assert_allclose(mu[:, 0], np.log(100.), rtol=0., atol=1.e-11)
    exterior = matrix(xy, replace(LAW, inner_radius_km=0.))
    np.testing.assert_allclose(exterior[0, 1:], 0., rtol=0., atol=1.e-22)
    assert b[0, 1] > 0.  # The actual inner radial transition need not vanish at zero.
    np.testing.assert_array_equal(exterior[1:], b[1:])
    iso = np.flatnonzero(offset() == 0.)
    np.testing.assert_array_equal(mu[iso], revised[iso])


def test_same_circle_or_quadrature_volume_with_both_ratio_signs():
    # Use unit normalizer ratio for this manufactured example. The argument
    # works for every positive normalizer ratio with the appropriate cut.
    label = SELECTION[0]
    u = offset()[label]
    assert u > 0.
    cut = -.5*u
    xy = coordinates(np.full(17, 15.), 2.*np.pi*np.arange(17)/17.)
    col = matrix(xy)[:, 1]
    np.testing.assert_allclose(col, col[0], rtol=0., atol=1.e-14)
    r = np.array([0., .125, 1., 10., 100., 400., 3500., 10000., 12742.])
    sites = coordinates(r, .3*np.arange(len(r)))
    slope = matrix(sites)[:, 1]
    assert np.all(slope > 0.)
    kernel = geo.transported_mean(sites, 1., SCALE, LAW)[label]
    target = logsumexp(kernel)+4.*cut
    for sign in (-1., 1.):
        beta = cut+sign
        assert np.sign(-u*beta-.5*u*u) == -sign
        np.testing.assert_allclose(4.*beta-4.*sign*col/col[0], 4.*cut, rtol=0., atol=1.e-13)

        def residual(t):
            return 4.*beta+logsumexp(kernel+t*slope)-target

        root = brentq(residual, -1.e7, 1.e7)
        assert abs(residual(root)) < 1.e-10 and np.sign(root) == -sign


def test_finite_design_witness_for_three_decision_cuts():
    # This is a control of a particular matrix. The generic statement
    # follows by independence and analytic zero sets, not by conditioning.
    r = np.r_[np.repeat(geo.BANDS, 17), 1., 19.1]
    a = np.r_[np.tile(2.*np.pi*np.arange(17)/17., 7), .14, .29]
    xy = coordinates(r, a)
    basis = matrix(xy)
    mu = geo.transported_mean(xy, 1., SCALE, LAW)[SELECTION]
    u = offset()[SELECTION]
    assert len(np.unique(u)) == 3 and np.all(u > 0.)

    def independent(x):
        y = x/np.linalg.norm(x, axis=0)
        assert np.linalg.svd(y, compute_uv=False)[-1] > 1.e-12

    independent(basis[:120])
    independent(np.column_stack((basis, mu[0]-mu[1])))
    for log_ratio in (0., -u[0]*u[1]/2.):
        c = log_ratio/u-u/2.
        i, j = np.argmax(c), np.argmin(c)
        assert c[i] > c[j]
        v = mu[i]-mu[j]+4.*(c[i]-c[j])
        independent(np.column_stack((basis[:120, 1:], v[:120])))
