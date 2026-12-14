"""Regression checks on the geometry and conditioning used in the field-law proof."""

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular.geometry import (
    BANDS, SCALES, SHAPES, Continuation, basis, heat_weights, transported_mean,
)
from benchmarks.wrapped_angular.calibration_occupancy_match import operators

DISK = 2.*6371.007180918
AXIS = .997


def points(r, theta):
    return np.column_stack((r*np.sin(theta)*AXIS, r*np.cos(theta)/AXIS))


@pytest.mark.parametrize("support", [0., .3])
def test_product_dilution_all_means_including_zero_variances_and_isotropic_ties(support):
    r = np.array([.01, .3, 3., 12., 100., 900., 8000.])
    theta = np.array([0., np.pi, -1., -.4, .25, .5, .9])
    xy = points(r, theta)
    mode = "local-direction" if support else "crosswind-polar"
    upwind = np.array([0., 1., .003, .9]*4)
    law = Continuation(mode, 2., tuple(upwind), support)
    reach, e, bearing = np.array(SHAPES).T[:, :, None]
    alpha = 1./((1.-e)*reach)
    H = e/(1.-e)
    U = upwind[np.rint(bearing*8/np.pi).astype(int)]
    X = np.cos(theta-bearing)
    rim = np.sqrt(1.-(r/DISK)**2)
    for scale in SCALES:
        q = np.hypot(r, scale)
        u = scale/q
        d = 1.-r*rim*X/q
        A = H*U*u*(1.-u)/8.
        ordinary = np.log(100.)+np.log((1.+alpha*q)/(1.+alpha*scale))-3.*np.log(q/scale)
        ordinary += -alpha*(q-scale)+alpha*e*r*rim*X
        expected = []
        for B in (0., H*u*(1.-u), H*(1.-u)):
            expected.append(ordinary-3.*np.log((1.+A*d**3)*(1.+B*d)))
        observed = transported_mean(xy, AXIS, scale, law)
        np.testing.assert_allclose(observed, np.concatenate(expected), rtol=1.e-12, atol=1.e-10)
        isotropic = np.flatnonzero(e[:, 0] == 0.)
        for block in (1, 2):
            np.testing.assert_array_equal(observed[isotropic], observed[isotropic+len(SHAPES)*block])


def test_inactive_dilution_does_not_alias_the_advective_vector_or_reach():
    # (reach,e) = (300,.9) has the same alpha as (30,0) in the mathematical grid.
    # Their radial logarithms agree. Their first harmonics have different slopes.
    law = Continuation("crosswind-polar", 0., (0.,)*16)
    bearing = 0.
    forward = SHAPES.index((300., .9, bearing))
    reverse = SHAPES.index((300., .9, np.pi))
    quiet = SHAPES.index((30., 0., bearing))
    r, theta = np.array([10., 10., 10.]), np.array([0., np.pi/2., np.pi])
    values = transported_mean(points(r, theta), AXIS, 12., law)
    slope = (values[forward]-values[quiet])/(r*np.sqrt(1.-(r/DISK)**2))
    np.testing.assert_allclose(slope, .9/30.*np.cos(theta), atol=1.e-14)
    np.testing.assert_allclose(values[forward]+values[reverse], 2.*values[quiet], atol=1.e-14)
    assert np.max(np.abs(values[forward]-values[quiet])) > .1


def test_cubic_conjugate_pair_and_linear_coefficient_recover_scale_eccentricity():
    leading = set()
    for s in SCALES:
        r = float(s)
        h, u = np.sqrt(1.-(r/DISK)**2)/np.sqrt(2.), 1./np.sqrt(2.)
        for H in (1.5, 9., 49.):
            A = H*.4*u*(1.-u)/8.
            # P in X has a cubic and a linear factor with real coefficients.
            d = np.polynomial.Polynomial([1., -h])
            roots = ((1.+A*d**3)*(1.+H*(1.-u)*d)).roots()
            [z] = roots[roots.imag > 0.]
            inverse_h = z.real + z.imag/np.sqrt(3.)
            assert inverse_h == pytest.approx(1./h, abs=1.e-11)
            assert (np.sqrt(3.)/(2.*h*z.imag))**3 == pytest.approx(A, abs=1.e-11)
            leading.add(H/s**3)
    assert len(leading) == len(SCALES)*3


@pytest.mark.parametrize("support", [0., .3])
def test_only_rescaling_amplitude_and_the_eighth_mode_at_both_powers(support):
    mode = "local-direction" if support else "crosswind-polar"
    # Include an annulus inside the inner radius, a transition and a null local column at s=3.
    law = Continuation(mode, 15., tuple(np.linspace(0., 1., 16)), support)
    r = np.geomspace(2., .95*DISK, 32)
    angles = np.arange(32)*np.pi/16
    xy = points(r[:, None], angles).reshape(-1, 2, 32).transpose(0, 2, 1).reshape(-1, 2)
    for s in SCALES:
        columns = []
        for p in (1., 2.):
            b = basis(xy, AXIS, s, 1., p, "wrapped", law)
            doubled = basis(xy, AXIS, s, 2., p, "wrapped", law)
            assert b.shape == (len(xy), 120+6*bool(support))
            np.testing.assert_array_equal(b[:, 0], 4.)
            np.testing.assert_allclose(b[:, 1:120]*2., doubled[:, 1:120], atol=1.e-15)
            np.testing.assert_array_equal(b[:, 120:], doubled[:, 120:])
            if support and s == 3.:
                np.testing.assert_allclose(b[:, 120:], 0., atol=1.e-15)
            # Inspect the exact columns at bearing zero, avoiding tiny DFT cancellation.
            h = r*np.sqrt(1.-(r/DISK)**2)/np.hypot(r, s)
            w = heat_weights(p)
            T = sum(h**(2*m)/m**(2*p) for m in [1, 2, 3])+1.
            W = sum(a*a*h**(2*m) for m, a in enumerate(w))
            M = h**8*np.sqrt(T/W)
            base = r[:, None]**2/(r[:, None]**2+BANDS**2)
            harmonic = b[::32, 106:113]
            np.testing.assert_allclose(harmonic, M[:, None]*w[8]*base/np.sqrt(3.), atol=1.e-18)
            np.testing.assert_allclose(b[::32, 113:120], 0., atol=1.e-18)
            columns.append(M)
        assert np.ptp(columns[0]/columns[1]) > .01
    assert abs((heat_weights(1.)[1]/heat_weights(1.)[0])**2
               -(heat_weights(2.)[1]/heat_weights(2.)[0])**2) > .01


def test_positive_reading_noise_keeps_coefficient_density_even_with_duplicate_rows():
    # Condition on the completed observations. Changing them only changes the means.
    law = Continuation("local-direction", 5., (.5,)*16, .2)
    xy = points(np.array([2., 2., 20., 70.]), np.array([.3, .3, 2., 1.]))
    b = basis(xy, AXIS, 12., 2., 2., "wrapped", law)
    N = np.diag([.3**2/2.+1.e-9]*4)+.3**2/2.*np.ones((4, 4))
    c, _, error = operators(b, b@b.T+N)
    expected = np.linalg.inv(np.eye(b.shape[1])+b.T@np.linalg.solve(N, b))
    np.testing.assert_allclose(c, expected, atol=1.e-12)
    assert error < 1.e-12 and np.linalg.eigvalsh(c)[0] > 0.
