"""Tests for the optional steering of a directly supported phase or ash sum."""
from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.core.phases import PhaseTable, Reading
from src.empirical_isopach.models import (
    footprints, joint_review, phase_budget, phase_flanks, phase_transport, unresolved_ash,
)

EARTH = EarthDomain.wgs84(0.)
CHART = np.array([EARTH.axis_scale, 1./EARTH.axis_scale])


def survey(degrees):
    r, a = np.broadcast_arrays(np.geomspace(12., 420., 8)[:, None], np.radians(degrees))
    r, a = r.ravel(), a.ravel()
    xy = r[:, None]*np.c_[np.sin(a), np.cos(a)]
    background = 2.6-.5*np.log(r/10.)-r/65.*(2.-np.cos(a))

    def plume(turn):
        return 4.-.6*np.log(r/10.)-r/105.*(1.+10.*(1.-np.cos(a-turn)))

    truth = np.logaddexp(plume(-np.pi/3), plume(np.pi/3))
    obs = Observations(xy*CHART, np.logaddexp(truth, background), r < 0., r*0., np.arange(len(r)))
    return obs, truth, background


def test_sparse_repeats_single_ring_and_opposing_poles_do_not_steer():
    data = survey(np.arange(0., 360., 15.))[0]
    assert phase_transport.corridor(data.subset(np.tile(np.arange(12), 25)), EARTH) is None
    assert phase_transport.corridor(data.subset(np.arange(24)), EARTH) is None
    uniform = replace(data, log_value=np.zeros(len(data.xy)))
    assert phase_transport.corridor(uniform, EARTH) is None
    with pytest.raises(ValueError, match="phase-flanks"):
        joint_review.run("unused", ("A",), "unused", phase_shapes=True, phase_transport=True)


def test_periodic_coordinates_and_rotation_across_north():
    data, _, _ = survey(np.arange(-80, 90, 10))
    steering = phase_transport.corridor(data, EARTH)
    angle = np.radians(151.)
    rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    points = data.xy / CHART
    rotated = phase_transport.corridor(replace(data, xy=(points @ rotate)*CHART), EARTH)
    x = np.vstack([np.zeros((1, 2)), points, [[1.e-10, -40.], [-1.e-10, -40.]]])
    design = steering.design(x)
    np.testing.assert_allclose(design, rotated.design(x @ rotate), atol=1.e-12)
    np.testing.assert_allclose(design[-2], design[-1], atol=1.e-10)
    coef = np.linspace(-.5, .5, design.shape[1])
    change = replace(steering, coefficients=coef).change(x)
    np.testing.assert_allclose(change, design @ coef-steering.attenuation(x), atol=1.e-12)
    assert np.isfinite(change).all()


def test_conditional_gradient_with_normalizer_bounds_and_slope_penalty():
    d = survey([0.])[0]
    d.censored[0:2] = True
    d.lower_censored[1] = True
    d.interval_log_upper[1] = d.log_value[1]+.5
    d.reported_minimum[2] = True
    rng = np.random.default_rng(9931)
    score = phase_transport._objective(
        d, rng.normal(size=8), rng.normal(size=(8, 4)),
        (rng.normal(size=15), rng.normal(size=(15, 4))), d.log_value+.05,
        (rng.normal(size=20), rng.normal(size=(20, 4))))
    v = rng.normal(size=4)
    steps = np.eye(4)*1.e-5
    diff = [(score(v+x)[0]-score(v-x)[0])/2.e-5 for x in steps]
    np.testing.assert_allclose(diff, score(v)[1], rtol=1.e-6, atol=1.e-7)


def test_unassigned_fallout_can_have_two_maxima_on_a_ring():
    d, _, b = survey(np.arange(-165., 180., 15.))
    keep = d.log_value > np.log(.05)
    d, b = d.subset(keep), b[keep]
    support = unresolved_ash._support(d, b)
    guard = phase_flanks.learn(support, EARTH)
    conditional = unresolved_ash.Conditional(d, b, guard)
    shape, = footprints.infer(support, EARTH, conditional=conditional)
    base = replace(shape, guard=guard)
    field = phase_transport.fit(base, support, conditional=conditional)
    test, truth, _ = survey(np.arange(-172.5, 180., 15.))
    usable = truth > np.log(.05)
    previous = base.log_cm(test.xy)
    predicted = field.log_cm(test.xy)
    assert abs(predicted-truth)[usable].mean() < abs(previous-truth)[usable].mean()
    ring = predicted.reshape(8, -1)[4]
    assert min(ring[8], ring[15]) > max(ring[11:13]) + np.log(2.)


def test_single_unit_equals_closed_register_without_relabelling_bounds():
    d = survey(np.arange(-40., 50., 10.))[0]
    d.reported_minimum[1] = True
    d.censored[2:4] = True
    d.lower_censored[2] = True
    d.interval_log_upper[2] = d.log_value[2]+.5
    rows = tuple(Reading(str(i), str(i), "A", "single_phase", "certain",
                         (float(np.exp(v)),), "complete") for i, v in enumerate(d.log_value))
    table = PhaseTable(d, rows, (0., 0.), "synthetic")
    direct = phase_budget.fit_single(d, 0., 10., transport=True)
    full = phase_budget.fit(table, ("A",), 10., flanks=True, transport=True)
    np.testing.assert_allclose(full.logs(d.xy), direct.logs(d.xy), atol=1.e-8)
    assert direct.shapes[0].transport.summary()["reach_km"] == pytest.approx(420.)
    with pytest.raises(ValueError, match="reported minimum"):
        phase_budget.fit_single(d.reported_bounds(), 0., 10.)
    with pytest.raises(ValueError, match="phase flanks"):
        phase_budget.fit(table, ("A",), 10., transport=True)


def test_indent_screen_distinguishes_a_narrow_cut_from_an_ellipse():
    r = np.r_[0., np.geomspace(.05, 100., 140)]
    a = np.arange(180)*np.pi/90.
    ellipse = 2.-r[:, None]*(1.-.65*np.cos(a))
    cut = ellipse - 2.*r[:, None]*np.exp(50.*(np.cos(a)-1.))
    assert phase_transport._worst_indent(ellipse, r) == pytest.approx(0.)
    assert phase_transport._worst_indent(cut, r) > 45.
    assert phase_transport._worst_indent(np.roll(cut, 21, axis=1), r) > 45.


@pytest.mark.parametrize("indent, gain", [(23., 0.), (0., .012)])
def test_failed_screen_restores_original_guard_and_taper(monkeypatch, indent, gain):
    d = survey(np.arange(-45., 50., 10.))[0]
    shape, = footprints.infer(d, EARTH)
    seen = []

    def reject(*args):
        seen.append(True)
        return indent, gain

    monkeypatch.setattr(phase_transport, "_screen", reject)
    rejected = phase_transport.fit(shape, d)
    assert seen and rejected.transport is None
    assert rejected.proposed_indent_deg == indent
    assert rejected.proposed_peak_log_gain == gain
    assert rejected.guard is shape.guard
    assert rejected.taper_log_cm == shape.taper_log_cm
    np.testing.assert_array_equal(shape.log_cm(d.xy), rejected.log_cm(d.xy))
