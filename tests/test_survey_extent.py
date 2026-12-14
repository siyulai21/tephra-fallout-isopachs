"""Spatial extrapolation checks with closed-form volumes and independent integrals."""

import numpy as np
import pytest
from scipy.integrate import quad

from benchmarks.wrapped_angular.survey_extent import assess, radial_integral, Footprint
from src.empirical_isopach.visualization.deposit_field import PolarField


@pytest.mark.parametrize("y0,y1", [(0., 0.), (2., 2.0000001), (3., -2.), (-200., 2.), (2., -200.)])
def test_radial_integral_limits(y0, y1):
    r0, r1 = 2., 8.
    result = radial_integral(*[np.array([v]) for v in (r0, r1, y0, y1)])
    expected = quad(lambda x: x * np.exp(y0 + (y1 - y0) * (x - r0) / (r1 - r0)), r0, r1)[0]
    assert result[0] == pytest.approx(expected, rel=1.e-12)


def constant_disk():
    return PolarField(np.array([0., 1., 2., 5., 10.]), np.full((5, 48), 1.), 1.)


def test_only_measured_hull_and_all_sites_are_nested():
    sites = np.array([[-2., -2.], [2., -2.], [2., 2.], [-2., 2.], [2., 2.]])
    got = assess(constant_disk(), sites, np.array([True, True, True, False, True]))
    assert got['unique_positions'] == 4 and got['measured_positions'] == 3
    assert got['hull_km2'] == pytest.approx(16.)
    assert got['measured_hull_km2'] == pytest.approx(8.)
    assert got['grid_km3'] == pytest.approx(.01 * np.pi)
    assert got['outside_hull_fraction'] == pytest.approx(1 - 16/(100 * np.pi))
    assert got['outside_measured_hull_fraction'] == pytest.approx(1 - 8/(100 * np.pi))
    assert got['inside_nearest_fraction'] == pytest.approx(.08)
    assert got['beyond_farthest_fraction'] == pytest.approx(.92)


@pytest.mark.parametrize("angle", [0., .01, 1.57, 2.63, 6.28])
def test_off_axis_rectangle_does_not_include_vent_or_invent_area(angle):
    sites = np.array([[-1., 4.], [1., 4.], [1., 8.], [-1., 8.]])
    a, b = np.cos(angle), np.sin(angle)
    rotated = sites @ np.array([[a, -b], [b, a]])
    got = assess(constant_disk(), rotated, np.array([True, True, False, False]))
    assert got['outside_hull_fraction'] == pytest.approx(1 - 8/(100 * np.pi))
    assert got['outside_measured_hull_fraction'] == pytest.approx(1.)
    assert got['measured_hull_km2'] == 0.
    assert got['inside_nearest_fraction'] == pytest.approx(.17)
    assert got['beyond_farthest_fraction'] == pytest.approx(.35)


def test_collinear_and_vent_stations():
    xy = np.array([[0., 0.], [1., 1.], [5., 5.]])
    got = assess(constant_disk(), xy, np.zeros(3, bool))
    assert got['outside_hull_fraction'] == got['outside_measured_hull_fraction'] == 1.
    assert got['inside_nearest_fraction'] == 0.
    assert Footprint.from_sites(xy).area == 0.
    with pytest.raises(ValueError, match="outside"):
        assess(constant_disk(), xy * 2., np.ones(3, bool))
