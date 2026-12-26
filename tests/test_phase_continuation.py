"""Independent checks for distal transport and the unassigned tail sensitivity."""
from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import (
    footprints, joint_review, phase_budget, phase_core, phase_transport, unresolved_ash,
)
from src.empirical_isopach.visualization.deposit_field import PolarField
from src.empirical_isopach.visualization.deposit_integrals import within_cells

EARTH = EarthDomain.wgs84(46.)
AXIS = EARTH.axis_scale


def points(r, angle):
    return np.asarray(r)[:, None]*np.c_[AXIS*np.sin(angle), np.cos(angle)/AXIS]


def test_tail_starts_smoothly_and_adds_at_most_inverse_area_decay():
    r = np.array([0., 1., 50., 100., 100.001, 1.e6, 1.e7])
    for fraction, gain in ((.2, 0.), (.375, 1.), (.7, 2.)):
        rule = unresolved_ash.Continuation(100., fraction)
        loss = rule.loss(r)
        assert rule.strength == gain
        np.testing.assert_array_equal(loss[:4], np.zeros(4))
        assert (np.diff(loss) >= 0.).all()
        assert loss[4] < 1.e-12
        assert (loss[-1]-loss[-2])/np.log(10.) == pytest.approx(gain, abs=.001)


@pytest.mark.parametrize("radius", [0., 10., 31., 70., 121.])
def test_exterior_volume_splits_the_actual_cell(radius):
    field = PolarField(np.array([0., 10., 70., 120.]), np.zeros((4, 12)), AXIS)
    expected = np.pi*max(0., 120.**2-radius**2)*1.e-5
    assert unresolved_ash._outside(field, radius) == pytest.approx(expected)


def test_excess_preserves_positive_minima_and_intervals_but_ignores_caps():
    r = np.array([10., 20., 30., 40., 50., 60.])
    xy = points(r, r*0.)
    obs = Observations(xy, np.log([5., 4., 3., 2., 1., 6.]),
                       [0, 0, 1, 0, 1, 1], r*0., np.arange(6),
                       lower_censored=[0, 0, 1, 0, 1, 0],
                       interval_log_upper=np.log([np.nan, np.nan, 6., np.nan, 3., np.nan]),
                       reported_minimum=[0, 0, 0, 1, 0, 0])
    background = np.log([2., 1., 2., 1., 2., 2.])
    shape = footprints.Shape(EARTH, np.array([2., 3., 6., 0., 0., 0., 0., 0., 0.]), -5., False)
    radii = np.r_[0., r, 100., 300.]
    z = shape.log_cm(points(radii, radii*0.))/np.log(10.)
    grid = PolarField(radii, np.tile(z[:, None], (1, 24)), AXIS)
    free = unresolved_ash.Scenario(shape, grid, within_cells(grid)[0], 0.)
    adjusted = free.continued(obs, background)
    assert adjusted.continuation.radius_km == pytest.approx(40.)
    assert 0. < adjusted.fitted_km3 < free.fitted_km3
    actual = adjusted.log_cm(xy)
    np.testing.assert_array_equal(actual[:4], free.log_cm(xy)[:4])
    assert (actual[4:] < free.log_cm(xy)[4:]).all()
    np.testing.assert_allclose(actual, adjusted.grid.log10_cm[1:7, 0]*np.log(10.))
    assert free.continued(obs, background+[0., 0., 0., 2., 0., 0.]).continuation.radius_km == pytest.approx(30.)
    with pytest.raises(ValueError, match="already applied"):
        adjusted.continued(obs, background)


def corridor():
    r = np.repeat(np.geomspace(20., 480., 19), 7)
    xy = points(r, np.tile(np.linspace(-.06, .06, 7), 19))
    obs = Observations(xy, np.log(100./r), r < 0., r*0., np.arange(len(r)))
    t = phase_transport.corridor(obs, EARTH)
    shape = footprints.Shape(EARTH, np.array([4., 3., 5., 0., .8, 0., 1., 0., 0.]), -4., False)
    t = replace(t, coefficients=np.zeros(t.design(xy[:1]).shape[1]))
    shape = replace(shape, transport=t)
    return shape, replace(obs, log_value=shape.log_cm(xy)+.38*(r >= t.scale))


def test_crest_preserves_angular_rank_and_declines_at_large_distance():
    shape, obs = corridor()
    core = phase_core.propose(shape, obs)
    assert core is not None
    radius = np.repeat(2.*core.scale, 1000)
    peak = core.ridge(np.log(2.))
    y = np.linspace(peak-15., peak+.1, len(radius))
    gain = core.change(radius, y)
    assert gain[0] < .0001 and gain[-1] > .1
    assert np.all(np.diff(y+gain) > 0.)
    assert core.change(np.array([0.]), np.array([peak]))[0] == 0.
    assert phase_core.propose(replace(shape, transport=replace(shape.transport, zoom=2.)), obs) is None


def test_same_positions_one_distance_and_absent_excess_do_not_supply_support():
    shape, obs = corridor()
    single = obs.subset(np.tile(np.arange(-7, 0), 80))
    assert phase_core.propose(shape, single) is None
    no_excess = replace(obs, log_value=shape.log_cm(obs.xy))
    assert phase_core.propose(shape, no_excess) is None
    upper = replace(obs, censored=np.ones(len(obs.xy), bool))
    assert phase_core.propose(shape, upper) is None
    repeat = obs.subset(np.repeat(np.arange(len(obs.xy)), 2))
    assert phase_core._amplitude(shape, obs) == pytest.approx(phase_core._amplitude(shape, repeat))


def test_new_options_require_their_parent_models():
    with pytest.raises(ValueError, match="unresolved-ash"):
        joint_review.run("unused", ("A",), "unused", excess_continuation=True)
    with pytest.raises(ValueError, match="phase-transport"):
        joint_review.run("unused", ("A",), "unused", phase_core=True)
    with pytest.raises(ValueError, match="phase transport"):
        phase_budget.fit_single(corridor()[1], 46., 1., core=True)


@pytest.mark.parametrize("indent,gain", [(18., 0.), (0., .01)])
def test_bad_core_reverts_only_the_extra_correction(monkeypatch, indent, gain):
    # The first proposal passes. A second failure must retain steering.
    shape, data = corridor()
    start = replace(shape, transport=None)
    core = phase_core.propose(shape, data)
    assert core is not None
    monkeypatch.setattr(phase_core, "propose", lambda *args: core)
    monkeypatch.setattr(phase_transport, "_screen",
                        lambda candidate, t: (indent, gain) if candidate.core else (7., 0.))
    result = phase_transport.fit(start, data, core=True)
    assert result.core is None and result.transport is not None
    assert result.proposed_indent_deg == 7.
    np.testing.assert_allclose(result.log_cm(data.xy), phase_transport.fit(start, data).log_cm(data.xy))
