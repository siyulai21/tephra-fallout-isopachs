"""Unit checks on the numerical contour challenge and its frozen development choice."""

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.calibration_design import FIELDS, true_km3
from benchmarks.wrapped_angular.calibration_quadrature import D, RADII, net, radial, stage
from benchmarks.wrapped_angular.calibration_resolution import interval, reference
from benchmarks.wrapped_angular.calibration_runs import STUDY


@pytest.mark.parametrize("name", RADII)
def test_inverse_distributions_and_jacobians(name):
    u = np.array([.01, .17, .5, .88, .987])
    r, derivative = radial(name, u)
    assert np.all(np.diff(r) > 0.) and np.all(derivative > 0.)
    left, _ = radial(name, u - 1e-6)
    right, _ = radial(name, u + 1e-6)
    np.testing.assert_allclose((right - left) / 2e-6, derivative, rtol=1e-6)
    ends, _ = radial(name, np.array([0., 1.]))
    np.testing.assert_allclose(ends, [0., D], atol=1e-10, rtol=1e-12)
    if name == "mixture":
        log_cdf = np.log1p(r / 8.) / np.log1p(D / 8.)
        rational_cdf = (r / (r + 128.)) / (D / (D + 128.))
        np.testing.assert_allclose(.5 * (log_cdf + rational_cdf), u, atol=1e-11, rtol=0.)


def test_equal_area_net_strata():
    for name in ("sobol", "lattice"):
        u, v = net(2048, name, 620003)
        for coordinate in (u, v):
            bins = np.floor(coordinate * 2048).astype(int)
            np.testing.assert_array_equal(np.sort(bins), np.arange(2048))


def test_radial_crossing_interpolation():
    low, high = interval(np.array([-1., 1., 3., 0., 1.]), np.array([3., -1., 2., 0., 1.]), 1.)
    np.testing.assert_allclose(low, [.5, 0., 0., 0., 0.])
    np.testing.assert_allclose(high, [1., 0., 1., 0., 1.])


@pytest.mark.parametrize("shape", FIELDS)
def test_reference_areas_and_volumes_are_monotone(shape):
    contours = list(reference(shape, 192, .33).values())
    assert contours[0]["total_km3"] == pytest.approx(true_km3(shape), rel=.002)
    assert all(0. < row["rotated_iou"] < 1. for row in contours)
    for key in ("area_km2", "volume_km3"):
        assert np.all(np.diff([r[key] for r in contours]) < 0.)


def test_reference_refinement_and_development_choice():
    rows = pd.read_csv(STUDY / "synthetic/resolution.csv")
    assert len(rows) == 96
    assert abs(rows.coarse_area_km2 / rows.area_km2 - 1.).max() < .002
    assert abs(rows.total_km3 / rows.true_total_km3 - 1.).max() < .0002
    assert abs(rows.rotated_iou - rows.coarse_rotated_iou).max() < .0001
    selection = stage(STUDY / "resolution")
    assert set(selection) == {"2048", "8192"}
