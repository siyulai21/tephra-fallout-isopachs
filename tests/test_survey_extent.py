"""Spatial extrapolation checks with closed-form volumes and independent integrals."""

import numpy as np
import pytest
from scipy.integrate import quad

from benchmarks.wrapped_angular.survey_extent import assess, radial_integral, Footprint, thin_regions
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_integrals import largest_gap, within_cells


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


@pytest.mark.parametrize("log10_cm", [-1., 0., .01])
def test_thin_partition_excludes_plateaus_at_threshold(log10_cm):
    field = constant_disk()
    field.log10_cm[:] = log10_cm
    sites = np.array([[-1., 4.], [1., 4.], [1., 8.], [-1., 8.]])
    stats = assess(field, sites, np.ones(4, bool))
    got = thin_regions(field, sites, stats)
    rate = 1.e-5 * 10**log10_cm if log10_cm < 0 else 0.
    assert got["thin_inside_hull_km3"] == pytest.approx(8 * rate)
    assert got["thin_between_km3"] == pytest.approx((65 * np.pi - 8) * rate)
    assert got["thin_beyond_farthest_km3"] == pytest.approx(35 * np.pi * rate)
    assert got["area_ge_1cm_km2"] == pytest.approx(100 * np.pi if log10_cm >= 0 else 0.)


def test_thin_rings_split_at_farthest_site_and_both_radial_crossings():
    r = np.arange(4.)
    field = PolarField(r, np.tile([1., -1., 1., -1.], (8, 1)).T, 1.)
    sites = np.array([[0., 1.2]])
    stats = assess(field, sites, np.array([True]))
    got = thin_regions(field, sites, stats)

    def volume(a, b):
        return 2.e-5 * np.pi * quad(lambda x: x * 10**np.interp(x, r, field.log10_cm[:, 0]),
                                   a, b, points=[1.])[0]

    assert got["area_ge_1cm_km2"] == pytest.approx(np.pi * (.5**2 + 2.5**2 - 1.5**2))
    assert got["thin_inside_hull_km3"] == 0.
    assert got["thin_between_km3"] == pytest.approx(volume(.5, 1.2), rel=1.e-11)
    assert got["thin_beyond_farthest_km3"] == pytest.approx(volume(1.2, 1.5) + volume(2.5, 3.), rel=1.e-11)


def test_thin_sector_includes_periodic_seam():
    # A triangular wave in log thickness. Half the disk is thin, including half of
    # the last sector. The average thickness in that half is 0.9 / log(10) cm.
    field = PolarField(np.array([0., 1.]), np.array([[-1., 1.], [-1., 1.]]), 1.)
    sites = np.array([[0., .5]])
    got = thin_regions(field, sites, assess(field, sites, np.array([True])))
    assert got["area_ge_1cm_km2"] == pytest.approx(np.pi / 2)
    assert got["thin_km3"] == pytest.approx(1.e-5 * .5 * np.pi * .9 / np.log(10.), rel=1.e-9)
    assert got["thin_beyond_farthest_fraction"] == pytest.approx(.75 * .9 / 9.9)


@pytest.mark.parametrize("bearings,start,width", [
    ([45., 75., 122.], 122., 283.), ([321., 10., 321.], 10., 311.),
    ([0., 180.], 0., 180.), ([90., 90.], 90., 360.),
])
def test_gap_volume_on_constant_disk(bearings, start, width):
    angles = np.radians(bearings)
    sites = np.vstack(([0., 0.], np.column_stack([np.sin(angles), np.cos(angles)])))
    result = largest_gap(constant_disk(), sites)
    assert result["start_deg"] == pytest.approx(start)
    assert result["width_deg"] == pytest.approx(width)
    assert result["fraction"] == pytest.approx(width/360.)
    assert result["gap_km3"] == pytest.approx(.01*np.pi*width/360.)


def test_gap_volume_follows_directional_thickness_across_seam():
    field = constant_disk()
    field.log10_cm[1:] += np.cos(field.angles)
    sites = np.array([[1., 0.], [0., -1.], [-1., 0.]])
    north = largest_gap(field, sites)
    south = largest_gap(field, -sites)
    assert north["fraction"] > .8
    assert north["fraction"] + south["fraction"] == pytest.approx(1.)
    assert north["gap_km3"] + north["remainder_km3"] == pytest.approx(within_cells(field)[0])
    assert largest_gap(field, [[0., 0.]]) is None
