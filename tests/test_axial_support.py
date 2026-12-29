"""Directional support, moving joins and consistency of the resulting areas."""

import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.empirical_isopach.core.catalog import data_directory, datasets
from src.empirical_isopach.core.phases import read_phases
from src.empirical_isopach.joint_sps import axial, evidence, review
from src.empirical_isopach.joint_sps.export import export
from src.empirical_isopach.publication.segmented import SegmentedMap, target_root
from src.empirical_isopach.thickness_area import terminal
from src.empirical_isopach.visualization.deposit_field import PolarField


def test_an_equal_area_circle_needs_no_extra_forward_witness():
    radius = np.array([10., 10., 10., 10.])
    no_sites = np.zeros(4)
    assert axial.margin(radius, np.pi * 100., no_sites) == pytest.approx(0.)
    # Double the tip and halve the equivalent half-width at fixed area.
    long = np.array([20., 5., np.nan, 5.])
    assert axial.margin(long, np.pi * 100., no_sites) == pytest.approx(15.)
    flank = np.array([0., 100., 0., 100.])
    assert axial.margin(long, np.pi * 100., flank) == pytest.approx(15.)
    flank[0] = 15.
    assert axial.margin(long, np.pi * 100., flank) == pytest.approx(0.)


def plume(advance, scale=1., turns=0, count=13):
    # A continuously shrinking, elongated lobe. Its tip falls from 16 km
    # by one km per rank. The vent remains enclosed throughout the test.
    r = np.linspace(0., 25., 201)
    angle = np.arange(72) * np.pi / 36.
    z = (10. + 6. * np.cos(angle) - r[:, None]) * np.log10(2.) / 4.
    field = PolarField(scale * r, np.roll(z, turns, axis=1), 1.1)
    u = turns * np.pi / 36.
    xy = advance * scale * np.array([[np.sin(u), np.cos(u)]]) * [field.axis, 1. / field.axis]
    return SimpleNamespace(field=field, observations=SimpleNamespace(xy=xy),
                           terminal=dict(screen="extended-perimeter", outer_cm=1.,
                                         outer_sqrt_area_km=np.sqrt(field.area(1.)), bracketed_ranks=count))


def test_join_is_fractional_rotation_and_length_invariant():
    a = axial.select(plume(7.))
    b = axial.select(plume(7., scale=5., turns=17))
    assert not a["limited"]
    assert 0. < a["shift"] < 8.
    assert abs(a["shift"] - round(a["shift"])) > .01
    assert a["shift"] == pytest.approx(b["shift"], abs=1.e-6)
    assert a["shift"] < axial.select(plume(6.99))["shift"] < a["shift"] + .1
    assert axial.select(plume(17.)) is None


def test_insufficient_band_is_flagged_and_no_sparse_or_limit_only_upgrade():
    assert axial.select(plume(1., count=6))["limited"]
    assert axial.select(plume(1., count=5)) is None
    c = plume(1.)
    for tier in ("one-sided scenario", "sparse-brackets", "short-brackets"):
        c.terminal["screen"] = tier
        assert axial.select(c) is None


def test_anchor_flows_to_the_area_law_and_integral_once():
    record = next(d for d in datasets() if d["slug"] == "glacier-peak-g")
    table = read_phases(data_directory() / record["phases_file"])
    _, single, _, _, _ = evidence.reconstruct(table, resolution=(161, 240))
    base = single.components[0]
    for mode in ("geometry", "conditioned", "weighted"):
        fit = axial.continue_model(single, mode)
        c = fit.components[0]
        t = c.terminal
        assert c.field is base.field
        assert t["outer_cm"] > base.terminal["outer_cm"]
        assert t["axial"]["remaining_gap_km"] == pytest.approx(0., abs=.2)
        assert axial.continue_model(fit, mode).components[0] is c
        assert review.quadrature(c) == pytest.approx(c.volume(), rel=2.e-5)
        if mode == "weighted":
            info = t["axial"]
            assert 0. < info["weight"] < info["exposed_fraction"] < 1.
            assert info["weight"] == pytest.approx(info["exposed_fraction"] * info["excess_growth"])
            x, drop = t["profile"]
            assert x[0] == drop[0] == 0.
            assert np.all(np.diff(x) > 0.) and np.all(np.diff(drop) > 0.)
            assert np.allclose(terminal.profile_drop(t, x), drop)
            for i in [1, len(x)//2, -2]:
                cm = t["outer_cm"] * np.exp(-drop[i])
                assert target_root(cm, t) == pytest.approx(x[i] + t["outer_sqrt_area_km"])
            scaled = SegmentedMap.from_component(c, np.log(1.7))
            level = t["outer_cm"] / 3.
            native = scaled.native_cm(1.7 * level)
            assert c.field.area(native / 1.7) == pytest.approx(target_root(level, t)**2, rel=.003)
            assert scaled.transform(np.log10(native)) == pytest.approx(np.log10(1.7 * level))
            with pytest.raises(ValueError, match="Earth"):
                terminal.segmented_tail(t, 100.)
            # Fail closed when the earlier join cannot meet the support requirement.
            limited = replace(c, terminal=dict(t, axial=dict(info, limited=True)))
            assert axial.weighted(base, limited, 0.) is base
        grid = SegmentedMap.from_component(c, 0.)
        for level in (t["outer_cm"], t["outer_cm"]/4.):
            target = target_root(level, t)
            assert c.field.area(grid.native_cm(level)) == pytest.approx(target**2, rel=.003)
    assert "axial" not in base.terminal
    with pytest.raises(ValueError):
        axial.continue_model(single, "invalid")


def test_experimental_join_and_sparse_budgets_describe_the_export(tmp_path):
    export("laacher-see", tmp_path, axial_support="geometry")
    report = json.loads((tmp_path / "fields.json").read_text())
    info = report["experiment"]
    assert info["axial_support"] == "geometry"
    assert set(info["changed_fields"]) == {"Unassigned"}
    field = info["changed_fields"]["Unassigned"]
    assert field["original_join_cm"] == pytest.approx(.36645, abs=.001)
    assert field["join_cm"] == pytest.approx(1.19816, abs=.001)
    v = report["volumes_km3"]
    assert v["Joint"] == pytest.approx(v["Unassigned"] + v["Subtotal"])
    with (tmp_path / "sections.csv").open() as stream:
        by_id = {row["SectionID"]: row for row in csv.DictReader(stream)}
    budgets = report["update"]["joint"]["sparse"]["local_budgets"]
    assert budgets
    for budget in budgets:
        row = by_id[budget["section"]]
        assert budget["map_sum_cm"] == pytest.approx(float(row["Joint_cm"]))
        assert budget["carrier_cm"] == pytest.approx(float(row["Unassigned_cm"]))


def test_weighted_export_records_profile_and_sparse_sum(tmp_path):
    report = export("laacher-see", tmp_path, axial_support="weighted")
    field = report["experiment"]["changed_fields"]["Unassigned"]
    x = np.array(field["sqrt_area_increment_km"])
    drops = np.array(field["log_drop"])
    assert 0. < field["weight"] < 1.
    assert (drops[1] - drops[0]) / x[1] == pytest.approx(field["final_rate_per_km"])
    meta = json.loads((tmp_path / "fields.json").read_text())
    assert meta["experiment"] == report["experiment"]
    v = report["volumes_km3"]
    assert v["Joint"] == pytest.approx(v["Unassigned"] + v["Subtotal"])


def test_growth_direction_requires_asymmetry_and_rotates_with_the_field():
    c = plume(10.)
    axis, _, distance, reach = axial._growth_axis(c.field, 1.)
    assert axis == pytest.approx([0., 1.])
    assert distance > 0.
    assert reach == pytest.approx(16.)
    rotated = plume(10., scale=4., turns=18)
    axis2, _, distance2, reach2 = axial._growth_axis(rotated.field, 1.)
    assert axis2 == pytest.approx([1., 0.])
    assert [distance2, reach2] == pytest.approx([4.*distance, 4.*reach])
    circle = replace(c.field, log10_cm=np.tile(c.field.log10_cm[:, :1], (1, 72)))
    assert axial._growth_axis(circle, 1.) is None


def test_only_definite_thick_and_thin_bounds_support_a_directional_contrast():
    from src.empirical_isopach.core.observations import Observations

    along, across = np.array([3., 0.]), np.array([0., 5.])
    d = Observations(xy=np.column_stack((across, along)), log_value=np.log([2., .5]),
                     censored=np.array([False, True]), log_sd=np.zeros(2), row_ids=np.arange(2),
                     reported_minimum=np.array([True, False]))

    def lengths(data):
        return axial._contrast(data, along, across, 1., 0.)

    assert lengths(d) == pytest.approx((2., 2.))
    # Neither an upper bound above the join nor a minimum below it establishes a side.
    assert lengths(replace(d, censored=~d.censored,
                           reported_minimum=~d.reported_minimum)) == (0., 0.)
    intervals = replace(d, log_value=np.log([.75, .1]), censored=np.ones(2, bool),
                        lower_censored=np.ones(2, bool),
                        reported_minimum=None, interval_log_upper=np.log([3., 2.**-.5]))
    assert lengths(intervals) == pytest.approx((0., 1.))
    # Ending at the same radius in every direction gives no flank contrast.
    across[1] = 3.
    assert lengths(d) == pytest.approx((2., 0.))


def test_directional_refit_preserves_anchor_and_maps_the_integrated_continuation():
    record = next(d for d in datasets() if d["slug"] == "glacier-peak-g")
    table = read_phases(data_directory() / record["phases_file"])
    _, single, _, _, _ = evidence.reconstruct(table)
    base = single.components[0]
    c = axial.continue_model(single, "directional").components[0]
    assert c.terminal["outer_cm"] == base.terminal["outer_cm"]
    info = c.terminal["axial"]
    assert 0. < info["gain"] < 1.
    assert info["exposure"] > 1.
    assert c.volume() < .75 * base.volume()
    assert review.quadrature(c) == pytest.approx(c.volume(), rel=2.e-5)
    assert axial.directional(c) is c

    # Rotate both field and sampling geometry in the equal-area chart. The
    # response must be independent of compass direction and component IDs.
    turn = 53
    angle = base.field.angles[turn]
    co, si = np.cos(angle), np.sin(angle)
    units = np.array([base.field.axis, 1. / base.field.axis])
    xy = ((base.observations.xy / units) @ [[co, -si], [si, co]]) * units
    stations = replace(base.observations, xy=xy, row_ids=np.arange(len(xy)))
    rotated = replace(base.field, log10_cm=np.roll(base.field.log10_cm, turn, axis=1))
    control = axial.directional(replace(base, name="Control", owner="Control",
                                        field=rotated, observations=stations))
    assert control.volume() == pytest.approx(c.volume(), rel=1.e-8)
    assert control.terminal["axial"]["gain"] == pytest.approx(info["gain"])
    assert np.all(c.field.log10_cm <= base.field.log10_cm)
    back = np.cos(c.field.angles - np.arctan2(info["east"], info["north"])) <= 0.
    np.testing.assert_array_equal(c.field.log10_cm[:, back], base.field.log10_cm[:, back])
    protected = c.field.radii <= info["front_km"]
    np.testing.assert_array_equal(c.field.log10_cm[protected], base.field.log10_cm[protected])
    grid = SegmentedMap.from_component(c, 0.)
    old = SegmentedMap.from_component(base, 0.)
    for cm in (.01, .1, .5, 1.):
        assert np.all(grid.outer_crossings(cm) <= old.outer_crossings(cm) + 1.e-5)
        assert grid.area(cm) == pytest.approx(target_root(cm, c.terminal)**2, rel=.003)


def test_directional_joint_export_changes_only_supported_fields(tmp_path):
    control = export("laacher-see", tmp_path / "control", axial_support="directional")
    assert control["experiment"]["changed_fields"] == {}
    report = export("novarupta-1912", tmp_path / "case", axial_support="directional")
    fields = report["experiment"]["changed_fields"]
    assert set(fields) == {"Single", "Unassigned"}
    for field in fields.values():
        assert field["original_join_cm"] == field["join_cm"]
        assert np.all(np.diff(field["log_drop"]) > 0.)
        assert np.all(np.diff(field["sqrt_area_increment_km"]) > 0.)
    v = report["volumes_km3"]
    assert v["Joint"] == pytest.approx(v["Subtotal"] + v["Unassigned"])
    with (tmp_path / "case" / "sections.csv").open() as stream:
        for row in csv.DictReader(stream):
            total = float(row["Subtotal_cm"]) + float(row["Unassigned_cm"])
            assert float(row["Joint_cm"]) == pytest.approx(total)
