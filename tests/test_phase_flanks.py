"""Spatial and stratigraphic controls for the conditional phase hypotheses."""
from dataclasses import replace
import json

import numpy as np
import pytest

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading, design
from src.empirical_isopach.core.sections import reduce_sections
from src.empirical_isopach.models import footprints, joint_review, phase_budget, phase_flanks, unresolved_ash
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_integrals import within_cells


EARTH = EarthDomain.wgs84(42.)


def sites(r, degrees):
    t = np.deg2rad(degrees)
    return np.c_[r*np.sin(t)*EARTH.axis_scale, r*np.cos(t)/EARTH.axis_scale]


def fan(degrees=(-15, -7, 0, 7, 15)):
    r = np.repeat([8., 16., 32., 64.], len(degrees))
    x = sites(r, np.tile(degrees, 4))
    return Observations(x, 5.-np.log(r), r < 0., r*0., np.arange(len(r)))


def mesh():
    r = np.r_[0., np.geomspace(.01, EARTH.rho_max, 84)]
    return PolarField(r, np.zeros((len(r), 72)), EARTH.axis_scale)


def test_measurements_forward_corridor_and_convexity():
    data = fan()
    guard = phase_flanks.learn(data, EARTH)
    assert guard is not None
    x = footprints._chart(data.xy, EARTH)
    np.testing.assert_allclose(guard.squared(x), 0., atol=1.e-22)
    rays = footprints._chart(sites(500., [-14., 0., 14., 90., 180., 270.]), EARTH)
    extra = guard.squared(rays)
    assert (extra[:3] == 0.).all() and (extra[3:] > 0.).all()
    random = np.random.default_rng(988).normal(size=(500, 2))*100.
    p = np.array([3., 1., 3., 1., .4, -.5, 1.8, .2, -.7])
    raw = footprints.profile(random, p)
    z = footprints.profile(random, p, guard=guard)
    assert np.all(z <= raw) and np.any(z < raw)
    mid = footprints.profile((random[1:]+random[:-1])/2., p, guard=guard)
    assert np.all(mid >= np.minimum(z[1:], z[:-1]))


def test_missing_axial_sampling_and_surrounding_survey_abstain():
    # Two parallel flank surveys without a continuing axial station.
    assert phase_flanks.learn(fan((-26, -23, -20, 20, 23, 26)), EARTH) is None
    assert phase_flanks.learn(fan(np.arange(0, 360, 15)), EARTH) is None
    assert phase_flanks.learn(fan(), EARTH, membership=np.full(20, .15)) is None


def test_fitted_axis_can_turn_with_distance():
    angles = np.arange(-20., 141., 10.)
    data = fan(angles)
    p = np.array([6., np.log(3.), np.log(32.), 1., 1.73, 2., .1, 0., 0.])
    original = footprints.Shape(EARTH, p, -20., False)
    data.log_value = original.log_cm(data.xy)
    shape, = footprints.infer(data, EARTH)
    model = replace(shape, guard=phase_flanks.learn(data, EARTH))
    angles = np.arange(360)
    axes = [np.argmax(model.log_cm(sites(r, angles))) for r in (8., 32., 64.)]
    assert axes[0] < axes[1] < axes[2] and axes[2]-axes[0] > 4


def test_normalization_gradient_with_guard_and_tail():
    data = fan()
    guard = phase_flanks.learn(data, EARTH)
    fit = unresolved_ash.Conditional(data, data.log_value, guard).constrain(EARTH, 5.)
    p = np.array([3., 1., 3., 1., .4, -.5, 1.8, .2, -.7])
    x = np.array([[0., 0.], [2., 12.], [60., 50.], [-200., 60.]])
    _, gradient = fit.response(x, p, 0.)
    for j, step in enumerate(np.eye(9)*1.e-5):
        delta = fit.response(x, p+step, 0.)[0]-fit.response(x, p-step, 0.)[0]
        np.testing.assert_allclose(gradient[:, j], delta/2.e-5, atol=1.e-7)


def test_only_bounded_positive_excesses_steer_the_fit():
    data = Observations(np.zeros((6, 2)), np.log([8., 1., 6., 4., 5., 4.]),
                        [0, 0, 1, 1, 0, 1], np.zeros(6), np.arange(6),
                        lower_censored=[0, 0, 0, 1, 0, 1],
                        interval_log_upper=np.log([np.nan]*3+[8., np.nan, 9.]),
                        reported_minimum=[0, 0, 0, 0, 1, 0])
    support = unresolved_ash._support(data, np.log([3., 2., 1., 3., 1., 6.]))
    np.testing.assert_array_equal(support.row_ids, [0, 3])
    np.testing.assert_allclose(np.exp(support.log_value), [5., 1.])
    assert np.exp(support.interval_log_upper[1]) == pytest.approx(5.)
    assert data.censored[2] and data.reported_minimum[4]


def make_table():
    data = fan()
    i = np.arange(len(data.xy))
    totals = sites(np.repeat([90., 115., 180., 290.], 5), np.tile([-20., 0., 20., 40., 60.], 4))
    xy = np.vstack([data.xy, totals])
    values = np.r_[data.log_value, data.log_value-1.]
    obs = Observations(xy, values, values < -100., values*0., np.arange(len(xy)))
    rows = tuple(Reading(str(j), f"s{j}", "A" if j < len(i) else "ALL",
                         "single_phase" if j < len(i) else "cumulative_all", "certain",
                         (float(np.exp(v)),), "partial" if j < len(i) else "complete")
                 for j, v in enumerate(values))
    return PhaseTable(obs, rows, (0., 42.), "synthetic")


@pytest.mark.parametrize("transport,continued", [(False, False), (True, False), (True, True)])
def test_conditional_fit_keeps_fields_separate_and_matches_volume(tmp_path, monkeypatch, transport, continued):
    table = make_table()
    sec = reduce_sections(table)
    grid = mesh()
    study = design(table, ("A",))
    assert phase_budget.direct(study, 0, True).sum() == 20
    assert phase_budget.direct(study, 0, False).sum() == 40
    monkeypatch.setattr(joint_review, "_plate", lambda *args, **kw: None)
    out = tmp_path / "check"
    report = joint_review._shape_review(table, study, grid, sec, out, (), None, flanks=True,
                                        ash=True, transport=transport, continuation=continued)
    if transport:
        assert report["phase_transport"]
        assert report["phases"]["A"]["transport"]["strength"] > 0.
        assert report["unresolved_ash"]["closure"]["transport"]["strength"] > 0.
    assert json.loads((out/"review.json").read_text())["open_budget"]
    control = phase_budget.fit(table, ("A",), within_cells(grid)[0])
    assert report["comparison"]["same_inventory"]
    for row in report["section_fit"]["stacks"]:
        assert row["lower_excess_across_fits_cm"] == pytest.approx(
            row["value_cm"] - max(row["mapped_sum_cm"], row["original_mapped_sum_cm"]))
    assert report["constraints"] == {"package": 20, "cap": 20}
    assert len(report["phases"]["A"]["evidence"]) == 20
    assert report["unresolved_ash"]["positive_positions"] == 20
    assert report["unresolved_ash"]["closure"]["review"]["geological_screen"]["disposition"] == "withhold"
    with np.load(out/"fields.npz") as f:
        assert list(f["names"]) == ["A"]
        assert list(f["scenario_names"]) == ["A"]
        np.testing.assert_array_equal(f["phase_log10_cm"][0], control.grids(grid)["A"].log10_cm)
        assert not np.array_equal(f["phase_log10_cm"], f["scenario_phase_log10_cm"])
        assert ("unresolved_continued_log10_cm" in f) == continued
        if continued:
            info = report["unresolved_ash"]["continued"]
            tail = f["unresolved_continued_log10_cm"]
            assert np.all(tail <= f["unresolved_excess_log10_cm"])
            assert info["fitted_km3"] == pytest.approx(within_cells(replace(grid, log10_cm=tail))[0])
            assert 0. <= info["beyond_sections_km3"] <= info["fitted_km3"]
            assert all("unresolved_continued_cm" in row for row in report["section_fit"]["stacks"])
        z = f["unresolved_closure_log10_cm"]
        assert not np.array_equal(z, f["unresolved_excess_log10_cm"])
        volume = within_cells(replace(grid, log10_cm=z))[0]
        assert volume == pytest.approx(report["budget"]["difference_km3"])
        np.testing.assert_array_equal(f["sequence_log10_cm"], grid.log10_cm)


def test_open_budget_without_positive_support_or_difference_abstains():
    table = make_table().select(np.arange(40) < 20)
    sec = reduce_sections(table)
    model = phase_budget.fit(table, ("A",), 10., open_budget=True)
    scenarios, info = unresolved_ash.fit(table, sec, model, mesh())
    assert not scenarios and info["positive_positions"] == 0
    tight = replace(model, reference_km3=1.e-8)
    assert "No positive" in unresolved_ash.fit(table, sec, tight, mesh())[1]["reason"]
    with pytest.raises(ValueError, match="open phase"):
        unresolved_ash.fit(table, sec, replace(model, open_budget=False), mesh())
    with pytest.raises(ValueError, match="phase-shapes"):
        joint_review.run("synthetic", ("A",), "unused", phase_flanks=True)
