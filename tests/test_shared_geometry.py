"""Controls for distance-dependent sharing and supported exponential volumes."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading, design
from src.empirical_isopach.models import phase_volume as pv, shared
from src.empirical_isopach.visualization.deposit_field import PolarField


def example():
    labels = ["A", "B", "A", "A+B", "undifferentiated", "A|B", "A", "ALL", "B"]
    upper = np.arange(len(labels)) == 6
    interval = np.arange(len(labels)) == 4
    minimum = np.arange(len(labels)) == 7
    points = [[1, 1], [1, 1], [1, 1], [4, 2], [8, 3], [-3, 4], [-4, 1], [-5, 2], [8, 1]]
    y = [3, 5, 7, 3, 2, 4, 5, 1, 2]
    d = Observations(points, np.log(y), upper | interval, np.zeros(len(y)), np.arange(len(y)),
                     interval, np.where(interval, np.log(3.), np.nan), minimum)
    rows = tuple(Reading(str(i), str(max(1, i)), k, "single_phase",
                         "ambiguous" if "|" in k else "certain", (y[i],))
                 for i, k in enumerate(labels))
    return design(PhaseTable(d, rows, (0., 0.), "test"), ("A", "B"))


def test_partial_floors_do_not_create_whole_beds_or_mix_sections():
    study = example()
    env, whole = shared.section_background(study)
    np.testing.assert_allclose(np.exp(env.log_value), [8, 7, 3, 2, 4, 1, 2])
    np.testing.assert_array_equal(whole, [1, 0, 1, 1, 0, 1, 0])
    np.testing.assert_array_equal(env.reported_minimum, [0, 1, 0, 0, 1, 1, 1])
    assert env.interval.sum() == 1
    assert np.exp(env.interval_log_upper[env.interval][0]) == pytest.approx(3)
    assert study.table.data.censored[6]  # partial ceiling only informs the component
    assert study.assumed_totals == ("4",)


def test_radius_changes_freedom_only_in_adaptive_model():
    st = example()
    fixed = shared.Geometry.from_training(st, "fixed")
    varying = shared.Geometry.from_training(st, "adaptive")
    r = [2., 1000.]
    np.testing.assert_allclose(*fixed.freedom(r))
    assert np.all(varying.freedom(r)[0] > varying.freedom(r)[1])
    assert fixed.freedom(r)[0, 0] == pytest.approx(2/10)  # duplicated position counts once
    assert not shared.Geometry.from_training(st, "common").freedom(r).any()
    with pytest.raises(ValueError):
        shared.Geometry.from_training(st, "unknown")


def test_gradient_covered_events_and_marginalized_alternatives():
    st = example()
    geometry = shared.Geometry.from_training(st, "adaptive")
    z = np.linspace(2., .2, len(st.operators))
    objective, _, v = shared._objective(st, geometry, z)
    x = np.linspace(-.4, .6, len(v))
    numeric = approx_fprime(x, lambda w: objective(w)[0], 1e-7)
    np.testing.assert_allclose(objective(x)[1], numeric, atol=2e-5)
    p = shared.calibrate(st, z)
    xy = st.table.data.xy
    expected = z + geometry.features(xy)[0] @ p.correction
    np.testing.assert_allclose(np.logaddexp.reduce(p.phase_logs(z, xy), axis=1), expected)
    with pytest.raises(ValueError, match="background"):
        shared.calibrate(st, z[:-1])


def analytic():
    r = np.r_[0., np.geomspace(.01, 12742., 192)]
    g = PolarField(r, np.repeat((np.log10(100.)-r[:, None]/(10*np.log(10.))), 120, 1), 1.)
    a = np.arange(144)*2*np.pi/16
    distance = np.repeat(np.arange(2., 47., 5.), 16)
    xy = np.column_stack((np.sin(a), np.cos(a)))*distance[:, None]
    data = Observations(xy, np.log(100.)-distance/10, np.zeros(144, bool), np.zeros(144), np.arange(144))
    return g, data


def test_known_exponential_split_and_refit():
    g, data = analytic()
    band = pv.select_band(g, data)
    assert band.screen == "majority"
    v = 2*np.pi*100*10**2*1.e-5
    assert band.volume() == pytest.approx(v, rel=1.e-9)
    assert band.mapped_core_estimate() == pytest.approx(v, rel=1.e-7)
    layers = [replace(g, log10_cm=g.log10_cm+np.log10(q)) for q in (.25, .75)]
    allocation, shares, weights = pv.allocate(band, g, layers)
    np.testing.assert_allclose(allocation, np.array([.25, .75])*v)
    np.testing.assert_allclose(shares[:, 0], .25)
    assert weights.sum() == pytest.approx(v)
    fit = pv.match(g, data, band, 1.21*v)
    assert fit.status == "matched"
    assert fit.scale == pytest.approx(1.1)
    assert fit.field.radii[-1] == g.radii[-1]
    assert fit.achieved.volume() == pytest.approx(1.21*v)
    np.testing.assert_allclose(pv.sum_at(layers, data.xy), data.log_value/np.log(10.))


def test_no_substitute_for_missing_or_infeasible_support():
    g, data = analytic()
    assert pv.select_band(g, data.subset(np.arange(5))) is None
    b = pv.select_band(g, data)
    for band, target in [(None, 1.), (b, None), (b, 0.), (b, 100*b.volume())]:
        result = pv.match(g, data, band, target)
        assert result.field is g and result.status != "matched"
    with pytest.raises(ValueError, match="common grid"):
        pv.guide(example(), [g, pv.dilate(g, 1.05)])


def test_single_phase_preserves_background_and_units():
    g, d = analytic()
    rows = tuple(Reading(str(i), str(i), "ALL", "cumulative_all", "certain", (float(np.exp(z)),))
                 for i, z in enumerate(d.log_value))
    st = design(PhaseTable(d, rows, (0., 0.), "test"), ["single"])
    p = shared.calibrate(st, d.log_value)
    grids = shared.partition_grid(g, p)
    np.testing.assert_allclose(grids[0].log10_cm, g.log10_cm)
    guide = pv.guide(st, grids)
    assert guide.matches[0].scale == pytest.approx(1.)
    assert guide.targets[0] == pytest.approx(guide.total.volume())


def test_audited_unknown_component_and_interval_are_one_floor():
    st = example()
    # Two disjoint beds with unresolved correlation. Only the lower endpoint
    # of the second contributes to the floor on the complete eruption.
    rows = (Reading("x", "pit", "local", "single_phase", "unknown", (18.,)),
            Reading("y", "pit", "coarse", "single_phase", "ambiguous", (8., 11.)))
    data = Observations([[3., 4.], [3., 4.]], np.log([18., 8.]), [False, True], [0., 0.],
                        [12, 13], [False, True], [np.nan, np.log(11.)])
    source = PhaseTable(data, rows, st.table.vent, "other")
    floors = shared.partial_evidence(st, source, ["pit"])
    assert floors.evidence == (("x", "y"),)
    assert floors.operators == (((0, 1),),)
    assert floors.table.data.reported_minimum.all()
    assert np.exp(floors.table.data.log_value[0]) == pytest.approx(26)
    assert np.exp(source.data.interval_log_upper[1]) == pytest.approx(11)
    assert st.table.readings == example().table.readings
    z = np.zeros(len(st.operators))
    geo = shared.Geometry.from_training(st, "adaptive")
    for sensitivity in (False, True):
        arg = (floors, [0.])
        fun, _, start = shared._objective(st, geo, z, arg, sensitivity)
        trial = np.linspace(-.3, .2, len(start))
        check = approx_fprime(trial, lambda v: fun(v)[0], 1e-7)
        np.testing.assert_allclose(fun(trial)[1], check, atol=2e-5)
        old = shared.calibrate(st, z)
        new = shared.calibrate(st, z, partial=arg, one_sided=sensitivity)
        assert (new.phase_logs([0.], data.xy[:1]) > old.phase_logs([0.], data.xy[:1])).all()
    for changed in (replace(rows[0], evidence="0"), replace(rows[0], scope="cumulative_all"),
                    replace(rows[0], attribution="ambiguous", phases="A|B")):
        with pytest.raises(ValueError):
            shared.partial_evidence(st, replace(source, readings=(changed, rows[1])), ["pit"])
    with pytest.raises(ValueError):
        shared.partial_evidence(st, replace(source, data=replace(data, censored=[True, True])),
                                ["pit"])


def test_reviewed_whole_keeps_ambiguous_range_and_partial_is_not_a_total(monkeypatch):
    st = example()
    rows = list(st.table.readings)
    rows[4] = Reading("4", "4", "ALL", "cumulative_all", "unknown", (2., 3.))
    rows[8] = Reading("8", "8", "undifferentiated", "phase_subset", "unknown", (2.,))
    table = replace(st.table, readings=tuple(rows))
    main, floors = shared.prepare(table, st.names, whole_sections=["4"], partial_sections=["8"])
    assert not main.assumed_totals
    assert main.table.readings[4].attribution == "unknown"
    assert main.operators[4] == ((0, 1),)
    assert main.table.data.interval[4]
    assert floors.evidence == (("8",),)
    assert floors.table.data.reported_minimum[0]
    with pytest.raises(ValueError):
        shared.prepare(table, st.names, whole_sections=["8"])
    with pytest.raises(ValueError):
        shared.prepare(table, st.names, whole_sections=["4"], partial_sections=["4"])
    grid, _ = analytic()
    monkeypatch.setattr(shared, "fit_background",
                        lambda study: (grid, np.ones(len(study.operators))))
    layers, plan = pv.reconstruct(main, floors, one_sided=True)
    assert len(layers) == len(plan.matches) == 2
    assert plan.total is None and plan.targets is None


def test_recombination_checks_volume_on_a_common_physical_mesh():
    g, data = analytic()
    rows = tuple(Reading(str(i), str(i), "ALL", "cumulative_all", "certain", (float(np.exp(z)),))
                 for i, z in enumerate(data.log_value))
    study = design(PhaseTable(data, rows, (0., 0.), "test"), ["first", "second"])
    layer = replace(g, log10_cm=g.log10_cm-np.log10(2.))
    guide = pv.guide(study, [layer, layer])
    assert guide.total is not None and not guide.all_matched
    total, b = guide.recheck_total(study)
    assert b.volume() == pytest.approx(guide.total.volume())
    expanded = pv.dilate(layer, 1.2)
    changed = replace(guide, matches=(guide.matches[0], replace(guide.matches[1], field=expanded)))
    grid, after = changed.recheck_total(study)
    assert after.volume() > b.volume()
    assert grid.radii[-1] == g.radii[-1] and len(grid.radii) % 2 == 1
    xy = np.column_stack((grid.radii[::10], np.zeros(len(grid.radii[::10]))))
    np.testing.assert_allclose(grid.at_xy(*xy.T), pv.sum_at([layer, expanded], xy))
