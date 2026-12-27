"""Map contour limits use the accepted survey and connected vent footprint."""

from types import SimpleNamespace

import numpy as np

from src.empirical_isopach.visualization.contour_limits import inner_contour, outer_contour
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_maps import FMT, intermediate_half_width, proximal_half_width


def test_fractional_kilometres_are_distinct_and_accurate():
    assert [FMT(x) for x in (-3, -1.5, 0, 1.5, 3)] == ["-3", "-1.5", "0", "1.5", "3"]
    assert [FMT(x) for x in (-1e-15, .3 * 3, 1500.)] == ["0", "0.9", "1,500"]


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


def test_outer_contour_uses_90_percent_and_the_half_centimetre_floor():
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
    assert (outer["level_cm"], outer["inside"], outer["target_met"]) == (.5, 11, True)
    assert outer_contour(field, data, archived=True)["level_cm"] == 1.
    field = SimpleNamespace(central=lambda xy: np.log10([4] * 9 + [.4, .25]))
    outer = outer_contour(field, data)
    assert (outer["level_cm"], outer["inside"], outer["target_met"]) == (.5, 9, False)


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


def test_contour_evidence_on_qualifiers_and_distinct_frames():
    from src.empirical_isopach.core.observations import Observations
    from src.empirical_isopach.visualization.deposit import directional_summary, direction_note

    # At 4 cm the north ray reaches 2 km. Other rays reach just 1 km.
    field = PolarField(np.array([0., 1., 2., 3.]), np.log10(
        [[16.]*4, [8., 4., 4., 4.], [4., 2., 2., 2.], [2., 1., 1., 1.]]), 1.)
    data = Observations(
        [[0, 2], [0, -2], [-2, 0], [0, 1], [0, 1], [0, 1], [0, -2], [0, 1]],
        np.log([4., 4., 8., 2., 3., 2., 6., 1.]),
        [False]*4 + [True]*4, np.zeros(8), np.arange(8),
        lower_censored=[False]*5 + [True]*3,
        interval_log_upper=np.log([np.nan]*5 + [6., 7., 2.]),
        reported_minimum=[False, False, True] + [False]*5,
    )
    views = dict(proximal=dict(visible_levels_cm=[8]), full=dict(visible_levels_cm=[4, 8]))
    result = directional_summary(field, data, views)
    a, b = result["contours"]
    assert a["views"] == ["full"] and b["views"] == ["proximal", "full"]
    assert a["bearing_deg"] == 0. and a["longest_radius_km"] == 2.
    assert a["measured"] == 2 and a["missed_measured"] == 1
    assert a["minima"] == a["missed_minima"] == 1
    assert a["limit_or_range_conflicts"] == 3 and a["thinner_measured_inside"] == 1
    assert "1/2" in direction_note(result)
    field.log10_cm[:] = field.log10_cm[:, :1]
    assert directional_summary(field, data, views)["contours"][0]["bearing_deg"] is None
