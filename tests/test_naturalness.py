"""Synthetic controls for the field evidence and complete footprints in review."""

import json

import numpy as np
import pytest
from shapely import Polygon, Point

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import naturalness
from src.empirical_isopach.models.review import support
from src.empirical_isopach.visualization.deposit_field import PolarField


def evidence(xy):
    n = len(xy)
    return Observations(xy, np.zeros(n), np.zeros(n, bool), np.zeros(n), np.arange(n))


def ellipse(x, y):
    r = np.linspace(0., 12., 241)
    theta = np.arange(720) * np.pi/360
    scale = np.hypot(np.sin(theta)/x, np.cos(theta)/y)
    return PolarField(r, 1. - r[:, None]*scale, 1.2)


def test_scale_direction_and_equal_area_coverage_are_different_questions():
    # A station repeated on the north flank is one site. The vent has no bearing.
    data = evidence([[0., 0.], [0., 1/1.2], [0., 1/1.2]])
    def measure(x, y):
        return support(ellipse(x, y), data, {}, [1.])["contours"][0]["footprint"]
    circle = measure(2., 2.)
    assert circle["axis_deg"] is None
    assert circle["area_km2"] == pytest.approx(4*np.pi, rel=2e-5)
    assert circle["sectors"]["N"]["sites"] == circle["sectors"]["N"]["at_least_level"] == 1
    assert circle["sectors"]["N"]["farthest_site_km"] == pytest.approx(1.)
    assert circle["sectors"]["S"]["farthest_site_km"] is None
    assert circle["empty_sector_fraction"] == pytest.approx(7/8)
    assert circle["beyond_survey_fraction"] == pytest.approx(3/32, abs=3e-6)
    # Complete angular coverage with a sharp distance cutoff.
    t = np.arange(8)*np.pi/4
    coast = evidence(np.c_[1.2*np.sin(t), np.cos(t)/1.2])
    full = support(ellipse(2., 2.), coast, {}, [1.])["contours"][0]["footprint"]
    assert full["empty_sector_fraction"] == 0
    assert full["beyond_survey_fraction"] == pytest.approx(.75, abs=2e-5)
    north, east = measure(1., 3.), measure(3., 1.)
    assert north["minor_major_ratio"] == pytest.approx(1/3, abs=3.e-5)
    shift = naturalness.contrast(north, east)
    assert shift["area_ratio"] == pytest.approx(1.)
    assert shift["axis_turn_deg"] == pytest.approx(90.)
    tangent = np.tan(np.pi/8)
    expected = 2*(np.arctan(3*tangent) - np.arctan(tangent/3))/np.pi
    assert shift["sector_redistribution"] == pytest.approx(expected, abs=3.e-5)
    grow = naturalness.contrast(north, measure(2., 6.))
    assert grow["area_ratio"] == pytest.approx(4., rel=1.e-4)
    assert grow["sector_redistribution"] < 1.e-4


def test_hole_is_not_an_island_and_bounds_must_confirm_the_threshold():
    # An annulus with another island and pocket inside it, plus a disjoint high.
    rings = [Point(0, 0).buffer(r) for r in (4., 3., 2., .5)] + [Point(6, 0).buffer(.5)]
    z = PolarField(np.arange(10.), np.full((10, 8), -1.), 1.)
    data = Observations([[0., 0.], [1., 0.], [1., 0.], [2.5, 0.], [2.5, 0.], [6., 0.], [6., 0.]],
                        np.log([.5, 1., 1., .1, .25, .25, 1.5]),
                        [False, True, True, True, True, True, True], np.zeros(7), np.arange(7),
                        lower_censored=[False, False, True, True, True, True, True],
                        interval_log_upper=np.log([np.nan, np.nan, 2., .9, 1.5, 1.5, np.nan]),
                        reported_minimum=[True, False, False, False, False, False, False])
    f = naturalness.footprint(rings, z, data, 1.)
    assert not f["vent_inside"]
    assert f["area_km2"] == pytest.approx((16-9+4-.25+.25)*np.pi, rel=.002)
    assert [a["at_least_level_rows"] for a in f["detached"]] == [[], [2], [6]]
    assert [a["below_level_rows"] for a in f["pockets"]] == [[3], []]
    assert f["sectors"]["E"]["at_least_level"] == 2
    assert f["sectors"]["E"]["farthest_at_least_km"] == 6.
    assert sum(k["area_km2"] for k in f["sectors"].values()) == pytest.approx(f["area_km2"])


def test_spacing_ignores_later_lobes_and_keeps_missing_levels():
    data = evidence([[0., 1.]])
    r = np.linspace(0., 10., 401)
    theta = np.arange(240)*np.pi/120
    x, y = r[:, None]*np.sin(theta), r[:, None]*np.cos(theta)
    z = np.maximum(2.1-r[:, None], .7-np.hypot(x, y-6.))
    field = PolarField(r, z, 1.)
    report = support(field, data, {}, [10., 1., 1000., 2000.])
    json.dumps(report, allow_nan=False)
    hi, lo, missing, higher = report["contours"]
    assert lo["footprint"]["detached"][0]["at_least_level_rows"] == []
    t = hi["from_thinner"]["change"]
    assert t["spacing_km_p10_p50_p90"] == pytest.approx([1.]*3)
    assert t["rays"] == 240 and t["recurring_deficit_fraction"] == pytest.approx(0.)
    assert missing["footprint"]["status"] == "missing"
    assert missing["from_thinner"]["change"] is higher["from_thinner"]["change"] is None
    # A closed hole inside a field extending to the rim cannot define a high footprint.
    assert naturalness.footprint([Point(0, 0).buffer(1)], PolarField(r, -z, 1.), data, 1.) == dict(status="rim")


def test_recurring_cleft_requires_the_same_flank_of_the_vent_component():
    p = Polygon([(-2,-2), (2,-2), (2,2), (.25,2), (0,1), (-.25,2), (-2,2)])
    data = evidence([[0., 1.]])
    field = ellipse(1., 2.)
    def deficit(second):
        rows = [dict(level_cm=t, footprint=naturalness.footprint([poly], field, data, t))
                for t, poly in [(1., p), (2., second)]]
        naturalness.transitions(rows, field)
        return rows[1]["from_thinner"]["change"]["recurring_deficit_fraction"]
    small = np.array(p.exterior.coords)*.25
    assert deficit(Polygon(small)) == pytest.approx(.25/16.)
    assert deficit(Polygon(-small)) == pytest.approx(0.)


def test_plain_angular_baseline_distinguishes_fit_and_signed_fallback(monkeypatch):
    from src.empirical_isopach.models import Model, review
    from src.empirical_isopach.models.wrapped_angular import reach

    wrapped = ellipse(1., 2.)
    fitted = ellipse(3., 1.)
    meta = {"vent_lonlat": [0., 0.]}
    model = Model("candidate", "", lambda data, lat: object(), lambda _: False)

    def signed(record, root, meta, baseline):
        assert baseline == "wrapped-angular-covariance"
        return wrapped, dict(median_grid_sha256="wrapped")

    def run(angles):
        y = np.radians(angles)
        data = evidence(np.c_[np.sin(y), np.cos(y)])
        monkeypatch.setattr(review, "audited_data", lambda path: (data, meta))
        return review.pair({"path": "toy"}, model, None, baseline="angular-reach")[2:]

    monkeypatch.setattr(review, "_baseline", signed)
    monkeypatch.setattr(review, "sample_field", lambda *args, **kwargs: fitted)
    monkeypatch.setattr(reach, "fit", lambda data, lat: pytest.fail("unnecessary refit"))
    fields, receipt = run(range(0, 360, 30))
    assert fields[0] is wrapped and receipt["median_grid_sha256"] == "wrapped"
    assert not receipt["angular_reach_active"] and not receipt["candidate_checks_passed"]
    monkeypatch.setattr(reach, "fit", lambda data, lat: object())
    monkeypatch.setattr(review, "wrapped_checks", lambda fit: True)
    fields, receipt = run([0., 10., 20., 30.])
    assert fields[0] is fitted and receipt["median_grid_sha256"] is None
    assert receipt["angular_reach_active"]
    monkeypatch.setattr(review, "wrapped_checks", lambda fit: False)
    with pytest.raises(ValueError, match="numerical"):
        run([0., 10., 20., 30.])


def test_measured_reversal_requires_replicated_ranges_and_unambiguous_limits():
    # Four sites on opposing flanks. The high sector has a minimum,
    # the low sector has an upper limit. Swap either qualifier to remove support.
    from dataclasses import replace
    data = Observations([[1., 0.], [1.1, 0.], [-1., 0.], [-1.1, 0.]],
                        np.log([4., 3., .3, .4]), [False, False, False, True], np.zeros(4),
                        np.arange(4), reported_minimum=[True, False, False, False])
    theta = np.arange(240)*np.pi/120
    field = PolarField(np.array([0., 1., 2.]), np.array([np.zeros(240), -np.sin(theta), -np.ones(240)]), 1.)
    check = lambda d: naturalness._reversals(field, d, [1.])
    case, = check(data)
    assert case["thick_sector"] == "E" and case["thin_sector"] == "W"
    assert case["thick_rows"] == [0, 1] and case["thin_rows"] == [2, 3]
    assert not check(data.subset([0, 0, 2, 3]))
    assert not check(replace(data, lower_censored=data.censored))
    assert not check(replace(data, xy=data.xy * np.array([1., 1., 1.6, 1.6])[:, None]))


@pytest.mark.parametrize("shape", ["single", "fork", "secondary", "diffuse"])
def test_allow_physical_lobes_but_stop_oscillating_or_reversed_fields(shape):
    from benchmarks.wrapped_angular import calibration_design as design
    seed = design.SEEDS[0]
    bearing = design.layout(seed)[0]
    data = dict(design.surveys(shape, seed))["inspected"]
    r = np.r_[0., np.geomspace(.01, design.EARTH.rho_max, 192)]
    radius, angle = np.meshgrid(r, np.arange(240)*np.pi/120, indexing="ij")

    def measure(rr, theta):
        xy = design.polar(rr.ravel(), theta.ravel())
        z = design.true_log_cm(shape, xy, bearing).reshape(rr.shape) / np.log(10.)
        field = PolarField(r, z, design.EARTH.axis_scale)
        return support(field, data, {}, 2.**np.arange(7))["geological_screen"]

    assert measure(radius, angle)["disposition"] == "inspect"
    assert measure(radius, angle+np.pi)["measured_reversals"]
    assert measure(radius*(1+.25*np.cos(12*angle)), angle)["repeated_oscillation_cm"]


def test_extreme_unobserved_extension_requires_a_repeated_level():
    field = ellipse(6., 6.)
    data = evidence([[.4, 0.], [.5, 0.]])
    report = support(field, data, {}, [.5, 1., 2.])
    assert report["geological_screen"]["extreme_extension_cm"] == [[1., 2.]]
    assert support(field, data, {}, [.5, 1.])["geological_screen"]["disposition"] == "inspect"


def test_inward_run_spacing_wraps_at_the_seam():
    from src.empirical_isopach.models.review import _inward_spacing
    t = np.zeros(100)
    t[[98, 99, 0, 1, 2]] = -30.
    assert _inward_spacing(t) is None
    t[[9, 10, 11, 52, 53]] = -20.
    for j in range(len(t)):
        assert _inward_spacing(np.roll(t, j)) == pytest.approx(.10)


def test_separated_wind_lobes_merit_inspection_without_veto(monkeypatch):
    from benchmarks.wrapped_angular import calibration_design as design
    pulses = tuple(design.Pulse(12., 2, 36., offset, 0., 12.) for offset in [0., 120., 240.])
    monkeypatch.setitem(design.FIELDS, "three", pulses)
    seed = 760211
    data = next(design.surveys("three", seed))[1]
    r = np.r_[0., np.geomspace(.01, design.EARTH.rho_max, 192)]
    radius, angle = np.meshgrid(r, np.arange(240)*np.pi/120, indexing="ij")
    z = design.true_log_cm("three", design.polar(radius.ravel(), angle.ravel()), design.layout(seed)[0])
    field = PolarField(r, z.reshape(radius.shape) / np.log(10.), design.EARTH.axis_scale)
    screen = support(field, data, {}, 2.**np.arange(7))["geological_screen"]
    assert screen["review_lobes_cm"]
    assert screen["disposition"] == "inspect"
