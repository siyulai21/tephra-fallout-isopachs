"""Analytic and finite-difference controls for the synthetic centre mismatch."""

from fractions import Fraction as Q
from math import exp

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr

from benchmarks.wrapped_angular.calibration_design import EARTH, FIELDS, MODES, polar, true_log_cm
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, SCALES, Continuation, basis, transported_mean,
)


AZIMUTH = .29+np.arange(32)*2.*np.pi/32
H = 1.e-4
RADII = np.repeat([0., H, 2.*H], len(AZIMUTH))
XY = polar(RADII, np.tile(AZIMUTH, 3))


def slope(values):
    """Estimate the radial derivative after exact averaging over 32 fixed bearings."""
    a, b, c = np.asarray(values).reshape(3, len(AZIMUTH), -1).mean(axis=1)
    return ((b-a)*4.-(c-a))/(2.*H)


def context(mode, radius):
    return Continuation(mode, radius, tuple(np.linspace(0., 1., 16)),
                        0. if mode == CROSSWIND_POLAR else .8)


@pytest.mark.parametrize("name", FIELDS)
def test_shape_two_pulses_give_a_nonzero_average_log_slope(name):
    masses = []
    for pulse in FIELDS[name]:
        assert pulse.shape in (2, 11)
        if pulse.shape == 2:
            length = pulse.scale
            x = EARTH.rho_max/length
            normalizer = 1.-(1.+x)*exp(-x)
            masses.append((pulse.volume/(length**2*normalizer), length))
    assert masses
    target = -sum(a/length for a, length in masses)/sum(a for a, _ in masses)
    assert target < 0.
    for rotation in (.1, 1.8):
        derivative = slope(true_log_cm(name, XY, rotation))
        np.testing.assert_allclose(derivative, target, rtol=0., atol=1.e-9)


@pytest.mark.parametrize("mode", [*MODES, CROSSWIND_POLAR])
def test_continuations_have_zero_initial_mean_derivative_on_either_branch(mode):
    # With the inner knot at zero, the formula outside a possible central
    # continuation is being evaluated all the way to the origin.
    for knot in (0., 4.):
        current = context(mode, knot)
        for scale in SCALES:
            trend = transported_mean(XY, EARTH.axis_scale, scale, current)
            assert trend.shape == (882, len(XY))
            assert np.max(np.abs(slope(trend.T))) < 2.e-8
            for power in (1., 2.):
                b = basis(XY, EARTH.axis_scale, scale, 2., power, "wrapped", current)
                assert np.max(np.abs(slope(b))) < 2.e-8
                assert np.max(np.sum(b*b, axis=1)) < 40.


def test_inner_radial_continuation_is_quadratic_in_squared_radius():
    for knot in (Q(1, 100), Q(9), Q(80)):
        for band in (Q(9), Q(240), Q(10**8)):
            for x in (Q(0), knot/3, knot):
                d = (knot-x)/(knot+band)
                step = x/(x+band)+band/(x+band)*d**3
                assert step == 1-band/(knot+band)*(1+d+d**2)
                assert 0 <= step <= 1


def test_variance_floor_cannot_activate_in_the_exact_law():
    assert 1/(Q(1, 16)+96/Q(".045")) > Q(".0004")
    # An independent, weaker estimate follows from the design norm. The
    # squared row norm is at most the intercept, seven angular sums and the
    # three local sine/cosine pairs. C >= I/(1+40*n/lambda_min(Sigma)).
    assert 16+7*Q(4, 3)*Q(85, 36)+Q(49, 36) < 40
    assert 16/(1+40*96/Q(".045")) > Q(".00018") > Q("1e-12")
    # Even retaining only the positive numerical diagonal is sufficient here.
    assert 16/(1+40*96/Q("1e-9")) > Q("1e-12")


def test_quantile_with_changing_mean_and_variance():
    # Two distinct locations and two nonconstant first harmonics in log-SD.
    direction = np.tile(AZIMUTH, 3)
    x = RADII*np.cos(direction)
    y = RADII*np.sin(direction)
    mu = np.array([x+2.*y-1., .4-.9*x])
    sd = np.exp(np.array([.1+.8*y, -.1+.12*x-.2*y]))
    weights = [.36, .64]

    def solve(level):
        def root(k):
            return brentq(lambda u: weights @ ndtr((u-mu[:, k])/sd[:, k])-level,
                          -20., 20., xtol=5.e-15)

        return np.array([root(k) for k in range(len(RADII))])

    for q in [.025, .5, .975]:
        predicted = solve(q)
        assert abs(slope(predicted)[0]) < 1.e-8
        assert np.ptp(predicted[len(AZIMUTH):2*len(AZIMUTH)]) > H*1.e-2


def test_fixed_cusp_slope_without_an_annular_error_floor():
    d = .5
    for width in (.4, .04, .004):
        r = np.r_[0., width, np.linspace(2., 8., 1000)]
        error = d*r*np.exp(-r/width)
        assert np.max(error) == pytest.approx(d*width/exp(1.))
        assert np.max(error[r >= 2.]) <= 2.*d*exp(-2./width)
        # Normalization with respect to any discrete probability changes
        # log thickness by a constant between zero and the maximum error.
        shift = -np.log(np.exp(-error).mean())
        assert 0. <= shift <= error.max()
        assert np.max(np.abs(shift-error)) <= error.max()
