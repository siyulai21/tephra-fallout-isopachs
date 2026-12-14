"""Closed controls of angular and coupled projections, independent of fitted maps."""

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_design import SEEDS
from benchmarks.wrapped_angular.calibration_oracle import Basis, fourier, grid, norm_limit, primal_dual


def test_ninth_harmonic_is_orthogonal_to_the_full_ring_span():
    angles = 2.*np.pi*(np.arange(48)+.5)/48
    roots = np.full(96, 1./np.sqrt(96.))
    rings = fourier(angles, roots, 8)
    target = np.column_stack((np.sin(angles*9), np.cos(angles*8), 2.*np.sin(angles*3)))
    values = np.vstack((target, -target))*roots[:, None]
    np.testing.assert_allclose(rings.errors(values), [1./np.sqrt(2.), 0., 0.], atol=3.e-14)


def test_nonuniform_ring_weights_and_analytic_normalization():
    g = grid("secondary", SEEDS[0], 24)
    assert g.checks["angular_relative_error"] < 1.e-8
    assert g.checks["weight_error"] < 1.e-12 and g.checks["radial_cdf_error"] < 1.e-10
    assert g.checks["smallest_bearing_mass"] > 0.
    values = np.outer(np.arange(24), np.cos(3*g.angles)-.5*np.sin(g.angles)).ravel()
    rings = fourier(g.angles, g.roots, 3)
    assert rings.errors((g.roots*values)[:, None])[0] < 1.e-12


def test_singular_system_interior_boundary_and_exterior_optima():
    exact = [np.sqrt(41.), 4., 2.]
    y = np.array([[6., 2., .5], [4., -4., 0.]])
    bounds = primal_dual(np.array([2., 0.]), y, np.array([9., 0., 4.]), 1.)
    np.testing.assert_allclose(bounds.upper, exact, rtol=0., atol=1.e-13)
    np.testing.assert_allclose(bounds.lower, exact, rtol=0., atol=1.e-13)
    np.testing.assert_allclose(bounds.coordinates, [[1., 1., .25], [0., 0., 0.]], atol=1.e-13)
    assert bounds.multipliers[0] == pytest.approx(8.)


@pytest.mark.parametrize("width", [2, 3])
def test_the_prior_radius_uses_the_full_dimension_including_a_zero_column(width):
    x = np.eye(4, width)
    x[:, 2:] = 0.
    y = np.array([[3., 6.], [4., 8.], [0., 1.], [2., 3.]])
    out = Basis(x).evaluate(y)
    radius = norm_limit(width)
    assert out.quality["active"] == out.quality["qr_rank"] == 2
    assert out.quality["columns"] == width
    np.testing.assert_allclose(out.qr_error, [2., np.sqrt(10.)])
    np.testing.assert_allclose(out.ball_beta[:2], [.6*radius, .8*radius])
    np.testing.assert_allclose(out.ball_beta[2:], 0.)
    target = np.hypot(y[:2].T @ np.array([.6, .8])-radius, out.qr_error)
    np.testing.assert_allclose(out.ball.lower, target)
    np.testing.assert_allclose(out.ball.upper, target)
    assert out.quality["ball_direct_rms"] == pytest.approx(target[0])
