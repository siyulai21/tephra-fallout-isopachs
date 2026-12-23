"""Condition on the entire original deposit even at unsampled locations."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import logsumexp

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading, design
from src.empirical_isopach.models import fractions
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_integrals import within_cells


def study(rows, names=("A", "B")):
    records = []
    for i, (label, x, y, cm) in enumerate(rows):
        scope = "cumulative_all" if label == "ALL" else "single_phase"
        attribution = "ambiguous" if "|" in label else "certain"
        records.append(Reading(str(i), str(i), label, scope, attribution, (cm,)))
    n = len(rows)
    data = Observations([(x, y) for _, x, y, _ in rows], np.log([r[-1] for r in rows]),
                        np.zeros(n), np.zeros(n), np.arange(n))
    return design(PhaseTable(data, tuple(records), (0., 48.), "toy"), names)


def field():
    earth = EarthDomain.wgs84(48.)
    r = np.r_[0., np.geomspace(.1, earth.rho_max, 60)]
    angles = 2*np.pi*np.arange(48)/48
    z = 2. - np.log10(1. + (r[:, None]/20.)**3) * (1. + .2*np.sin(angles))
    return PolarField(r, z, earth.axis_scale)


DATA = [("A", 3., 2., 20.), ("B", 3., 2., 75.), ("A", -24., 0., 30.),
        ("B", -24., 0., 5.), ("A", 0., 76., .2), ("B", 9., -8., 64.)]


@pytest.mark.parametrize("mode", ["profile", "directional", "anchored", "constant"])
def test_closure_at_unsampled_points_and_on_common_quadrature(mode):
    g = field()
    before = g.log10_cm.copy()
    d = study(DATA)
    m, info = fractions.reconstruct(d, g, mode=mode)
    np.testing.assert_array_equal(g.log10_cm, before)
    xy = np.array([[0., 0.], [6.1, -2.], [-.01, 5.], [210., -99.], [0., -10000.]])
    total = np.log(10.) * g.at_xy(*xy.T)
    log_cm = m.phase_logs(xy, total)
    assert np.all(log_cm < total[:, None])
    np.testing.assert_allclose(logsumexp(log_cm, axis=1), total, atol=1.e-12)
    vol = [r["conditional_km3"] for r in info["phases"].values()]
    assert sum(vol) == pytest.approx(within_cells(g)[0], rel=1.e-12)
    assert all(r["geometry"]["resolved_levels"] > 0 for r in info["phases"].values())
    with pytest.raises(ValueError, match="Earth chart"):
        m.grids(replace(g, axis=.8))
    with pytest.raises(ValueError, match="outside"):
        m.phase_logs([[20000, 0]], [1.])


def test_totals_are_constant_in_the_fraction_likelihood():
    d = study(DATA)
    z = np.log([100., 100., 35., 35., 1., 70.])
    more = study([*DATA, ("ALL", 3500., -23., 2.)])
    for mode in ("directional", "anchored"):
        a = fractions.fit(d, z, mode=mode)
        b = fractions.fit(more, np.r_[z, 12.], mode=mode)
        np.testing.assert_array_equal(a.coefficients, b.coefficients)
        assert (a.centre, a.radius, a.anchor) == (b.centre, b.radius, b.anchor)
    with pytest.raises(ValueError, match="single fixed"):
        fractions.fit(d, np.arange(len(z)))
    with pytest.raises(ValueError, match="total alone"):
        fractions.fit(study([("ALL", 1., 0., 3.)]), [2.])
    one = fractions.fit(study([("ALL", 1., 0., 3.)], ("A",)), [2.])
    np.testing.assert_array_equal(one.phase_logs([[2., 1.]], [3.]), [[3.]])


def test_profile_preserves_level_sets_and_anchored_preserves_peak():
    g = field()
    d = study(DATA)
    z = np.log(10.) * g.at_xy(*d.table.data.xy.T)
    m = fractions.fit(d, z, mode="profile")
    levels = np.linspace(-12., 10., 251)
    xy = np.column_stack((10*np.sin(levels), 10*np.cos(levels)))
    a = m.phase_logs(xy, levels)
    np.testing.assert_allclose(a, m.phase_logs(-xy, levels))
    assert np.all(np.diff(a, axis=0) > 0)
    assert np.ptp(a[:, 0]-a[:, 1]) > .1
    anchored = fractions.fit(d, z, mode="anchored")
    default, _ = fractions.reconstruct(d, g)
    np.testing.assert_array_equal(default.coefficients, anchored.coefficients)
    assert default.anchor == fractions.fit(d, z).anchor == anchored.anchor
    # Test the extreme allowed coefficients in opposing directions.
    anchored = replace(anchored, coefficients=np.outer([0., .25, .75, .75], [1., -1.]))
    assert np.all(np.diff(anchored.phase_logs(np.full_like(xy, 200.), levels), axis=0) > 0)
    for part in anchored.grids(g):
        assert np.argmax(part.log10_cm) == np.argmax(g.log10_cm)


def test_unobserved_phase_branches_have_the_same_fit_and_different_tails():
    s = study([("A", 5., 4., 24.), ("A", 2., 2., 55.), ("ALL", 150., 0., .4)])
    g = field()
    lean, report = fractions.reconstruct(s, g, ghost="B", tail_slope=-.9)
    rich, _ = fractions.reconstruct(s, g, ghost="B", tail_slope=.9)
    xy = s.table.data.xy[:2]
    z = np.log(10.) * g.at_xy(*xy.T)
    np.testing.assert_allclose(lean.phase_logs(xy, z), rich.phase_logs(xy, z))
    assert rich.volumes(g)[1] > lean.volumes(g)[1]
    ghost = report["phases"]["B"]
    assert ghost["geological_screen"]["disposition"] == "withhold"
    assert ghost["grid_peak"]["nearest_row"] is None
    assert ghost["direct_locations"] == 0
    assert ghost["geometry"]["resolved_levels"] > 0
    with pytest.raises(ValueError, match="direct"):
        fractions.fit(s, [2., 3., 0.], ghost="A")
    with pytest.raises(ValueError, match="slope"):
        fractions.fit(s, [2., 3., 0.], ghost="B", tail_slope=1.1)


def test_section_discrepancy_retains_interval_floor_and_excludes_ceiling():
    d = study([("A", 2., 1., 60.), ("B", 2., 1., 60.), ("A", 2., 1., 150.)])
    table = d.table
    table.data.censored[1:] = True
    table.data.lower_censored[1] = True
    table.data.interval_log_upper[1] = np.log(100.)
    records = tuple(replace(r, section="pair") if i < 2 else r for i, r in enumerate(table.readings))
    _, report = fractions.reconstruct(design(replace(table, readings=records), d.names), field())
    conflict, = report["section_excess"]
    assert conflict["lower_sum_cm"] == pytest.approx(120.)
    assert conflict["evidence"] == [("0",), ("1",)]


def test_mixture_event_gradient_with_replicates_and_bounds():
    d = study([("A|A+B", 0., 1., 4.), ("A", 0., 2., 5.), ("A", 0., 2., 3.),
               ("A+B", 1., 5., 1.), ("B|ALL", 2., 2., 1.5)], ("A", "B", "C"))
    data = d.table.data
    data.censored[[0, 3]] = True
    data.lower_censored[0] = True
    data.interval_log_upper[0] = np.log(5.)
    data.reported_minimum[1] = True
    start = np.zeros((2, 3))
    fn, _ = fractions._objective(data, d.operators, np.full(5, 2.), data.xy, start, np.ones_like(start))
    p = np.linspace(-.2, .2, 6)
    step = 1.e-6
    expected = [(fn(p+h)[0]-fn(p-h)[0])/(2*step) for h in step*np.eye(6)]
    np.testing.assert_allclose(fn(p)[1], expected, rtol=1.e-6, atol=1.e-7)


@pytest.mark.parametrize("high, low, outcome", [([], [8], "withhold"), ([5], [], "withhold"),
                                                ([5], [8], "inspect")])
def test_witnesses_for_disconnected_structure_and_bends(high, low, outcome):
    footprint = dict(status="resolved", detached=[dict(at_least_level_rows=high)],
                     pockets=[dict(below_level_rows=low)])
    loop = dict(by_scale={"2pct": dict(inward_45=2)})
    screen = dict(disposition="inspect")
    report = dict(geological_screen=screen, contours=[
        dict(level_cm=0.1, footprint=footprint, loop_metrics=[loop]),
        dict(level_cm=1., footprint=dict(status="missing"), loop_metrics=None)])
    fractions._phase_screen(report, 5)
    assert screen["disposition"] == outcome
    assert screen["unwitnessed_highs_cm"] == ([] if high else [0.1])
    assert screen["unwitnessed_lows_cm"] == ([] if low else [0.1])
    assert screen["inspect_sharp_turns_cm"] == [0.1]
    screen.update(disposition="withhold")
    fractions._phase_screen(report, 5)
    assert screen["disposition"] == "withhold"
