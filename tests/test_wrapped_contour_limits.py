"""Map contour limits use the accepted survey and connected vent footprint."""

from types import SimpleNamespace

import numpy as np

from src.empirical_isopach.visualization.contour_limits import inner_contour, outer_contour
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_maps import intermediate_half_width, proximal_half_width


def test_off_centre_full_frame_keeps_three_distinct_scales():
    full = np.array([-47.9, -90.4, 110.1, 39.4])
    mid = intermediate_half_width(60, full)
    assert 120 < 2 * mid < 158
    assert intermediate_half_width(10, full) == np.sqrt(10 * 110.1)


def test_sparse_cluster_wider_than_the_full_outline():
    full = np.array([-73.67, -27.77, 13.08, 13.15])
    span = max(full[2:] - full[:2])
    for requested in (span/2, 70., 100.):
        half = proximal_half_width(requested, full)
        assert 0 < half < intermediate_half_width(half, full) < span/2
        assert proximal_half_width(half, full) == half
    assert proximal_half_width(15., full) == 15.


def observations(xy):
    return SimpleNamespace(xy=np.asarray(xy), row_ids=np.arange(2, 2 + len(xy)))


def test_outer_contour_uses_90_percent_and_the_one_centimetre_floor():
    data = observations(np.zeros((10, 2)))
    field = SimpleNamespace(central=lambda xy: np.log10([8] * 8 + [4, 0.25]))
    outer = outer_contour(field, data)
    assert (outer["level_cm"], outer["inside"], outer["next_level_inside"]) == (4, 9, 8)
    assert outer["target_met"]

    data = observations(np.zeros((11, 2)))
    field = SimpleNamespace(central=lambda xy: np.log10([4] * 9 + [1, 0.25]))
    outer = outer_contour(field, data)
    assert (outer["level_cm"], outer["inside"], outer["minimum_enclosed"]) == (1, 10, 10)

    field = SimpleNamespace(central=lambda xy: np.full(len(xy), np.log10(0.5)))
    outer = outer_contour(field, data)
    assert (outer["level_cm"], outer["inside"], outer["target_met"]) == (1, 0, False)


def test_innermost_contour_requires_a_site_in_the_vent_component():
    profile = np.array([32, 32, 4, 4, 16, 16, 0.25])
    field = PolarField(np.arange(len(profile)), np.repeat(np.log10(profile)[:, None], 24, axis=1), 1.0)
    data = observations([[0, 2.5], [0, 4.5]])
    inner = inner_contour(field, data, outer_contour(field, data))
    assert inner == {"level_cm": 4.0, "inside": 2, "row_ids": [2, 3]}

    remote = observations([[0, 4.5]])
    inner = inner_contour(field, remote, outer_contour(field, remote))
    assert inner == {"level_cm": None, "inside": 0, "row_ids": []}


def test_vent_component_connects_across_the_periodic_bearing_seam():
    thickness = np.full((5, 16), 1.1)
    thickness[0] = 20
    thickness[1, -1] = 20
    thickness[2, [-1, 0, 1]] = 20
    thickness[3, [0, 1]] = 20
    field = PolarField(np.arange(5), np.log10(thickness), 1.0)
    data = observations([[2.8 * np.sin(0.1), 2.8 * np.cos(0.1)], [0, -2]])
    assert inner_contour(field, data, outer_contour(field, data))["level_cm"] == 16
