"""Tests of the training-only SPS directional regularizer."""

import numpy as np
import pytest

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import footprints
from src.empirical_isopach.models.ring_support import RingSupport, _alignment, _lagged, _stability


def _xy(distance, angle):
    return np.asarray(distance)[..., None] * np.stack((np.sin(angle), np.cos(angle)), axis=-1)


def _rings():
    return _xy(np.geomspace(5., 300., 5)[:, None], np.arange(48)*np.pi/24)


def _initial(angle=.65, sharpness=10.):
    return np.tile(sharpness*np.cos(np.arange(48)*np.pi/24 - angle), (5, 1))


def _survey():
    r = np.array([1., 2., 3., 4., 30., 50., 70., 100., 180.])
    x = _xy(r, [.7, .6, .6, .7, .01, -.02, .02, -.01, 0.])
    return x, 4. - np.log(r)


def test_only_correct_a_crest_lagging_the_turn_in_the_survey():
    x, z = _survey()
    fit = _initial()
    ring = RingSupport.from_training(x, x, z, _rings(), fit)
    assert ring.score(fit)[0] > 0.
    # Very diffuse, centered plume and a narrow plume turning past the
    # stations. Neither displacement is evidence of proximal bias.
    for initial in (_initial(0., .1), _initial(-.65)):
        other = RingSupport.from_training(x, x, z, _rings(), initial)
        np.testing.assert_array_equal(other.precision, 0.)
        assert other.score(fit)[0] == 0.
    # Limits participate in the footprint likelihood but a single
    # measured location, even if revisited, cannot check a contrast.
    few = RingSupport.from_training(x, x[[0, 0]], z[[0, 0]], _rings(), fit)
    assert few.score(fit)[0] == 0.


def test_stability_matches_explicit_deletion_and_preserves_bearing():
    # One proximal site creates the turn. Dropping it removes support.
    unit = _xy(1., [.7, 0., 0., 0.])
    outer = np.array([[.01, .7, .85, .9]])
    inner = 1. - outer
    resolution = (2*np.pi/48)**2/12.
    fit = _xy(1., [.5])
    decisions = []
    for i in range(len(unit)):
        use = np.arange(len(unit)) != i
        near = np.average(unit[use], axis=0, weights=inner[0, use])
        far = np.average(unit[use], axis=0, weights=outer[0, use])
        decisions.append(_lagged(near, far, fit[0], resolution))
    assert decisions == [False, True, True, True]
    for power in (1., .2):
        actual = _stability(inner, outer, unit, fit*power, resolution)
        np.testing.assert_allclose(actual, np.mean(decisions))


def test_no_steering_on_a_radially_balanced_survey():
    r = np.repeat(np.geomspace(1., 200., 6), 2)
    x = _xy(r, np.tile([-.1, .1], 6))
    ring = RingSupport.from_training(x, x, np.log(r), _rings(), _initial())
    np.testing.assert_array_equal(ring.precision, 0.)


def test_log_gradient_both_sides_of_spread_and_free_amplitude():
    points, marks = _survey()
    ring = RingSupport.from_training(points, points, marks, _rings(), _initial())
    angles = np.arange(48)*np.pi/24
    z = 40.*np.cos(angles - np.linspace(0., 2., 5)[:, None])
    value, gradient = ring.score(z)
    assert value > 0.
    np.testing.assert_array_equal(gradient[:48], 0.)
    np.testing.assert_allclose(gradient.reshape(z.shape).sum(axis=1), 0., atol=1.e-12)
    v = np.random.default_rng(5).normal(size=z.shape)
    diff = (ring.score(z + v*1.e-5)[0] - ring.score(z - v*1.e-5)[0])/2.e-5
    assert diff == pytest.approx(gradient @ v.ravel(), abs=1.e-8)


def test_distance_units_orientation_and_duplicate_visits():
    p = np.array([[2., 0.], [0., 40.], [1., 70.], [0., 100.], [-2., 200.]])
    z = np.array([3., 2., 0., 1., -1.])
    r = _rings()
    one = RingSupport.from_training(p, p, z, r, _initial())
    assert one.precision.max() > 0.
    assert one.mean[-1, 0] < one.mean[0, 0]
    rot = np.array([[.6, -.8], [.8, .6]])
    ix = [3, 2, 1, 0, 4, 0, 0]
    q = 1000.*p[ix] @ rot
    two = RingSupport.from_training(q, q, z[ix], 1000.*r @ rot, _initial())
    logs = np.random.default_rng(43).normal(size=(5, 48))
    assert one.score(logs)[0] == pytest.approx(two.score(logs)[0])
    np.testing.assert_allclose(one.score(logs)[1], two.score(logs)[1], atol=1.e-10)
    single = RingSupport.from_training(p[:1], p[:0], z[:0], r, _initial())
    assert single.score(logs)[0] == 0.


def test_crosswind_gradient_discourages_following_a_flank():
    r = np.repeat(np.geomspace(20., 300., 6), 3)
    angle = np.tile([-.1, 0., .1], 6)
    x = _xy(r, angle)
    radial = 5. - np.log(r)
    radii = np.linalg.norm(_rings()[:, 0], axis=1)
    mean = np.tile([0., 1.], (len(radii), 1))
    centered = _alignment(x, radial, radii, mean)
    flank = _alignment(x, radial + 3.*np.sin(angle), radii, mean)
    assert np.all(centered > 0.)
    np.testing.assert_allclose(flank, 0., atol=1.e-9)


def test_direction_uses_positive_locations_but_only_measured_marks(monkeypatch):
    r = np.geomspace(1., 90., 12)
    xy = _xy(r, np.sin(r)*.3)
    xy[0] = 0.
    i = np.arange(len(r))
    obs = Observations(xy, 3.-np.log(r), (i == 2) | (i == 4), .2+0*r, i,
                       reported_minimum=(i == 3), lower_censored=(i == 4),
                       interval_log_upper=np.where(i == 4, 4., np.nan))
    data = footprints.FieldEvidence.from_rows(obs, [5])
    calls = []
    original = RingSupport.from_training

    def inspect(positive, measured, logs, rings, initial):
        calls.append((positive, measured, logs))
        return original(positive, measured, logs, rings, initial)

    monkeypatch.setattr(RingSupport, "from_training", staticmethod(inspect))
    earth = EarthDomain.wgs84(0.)
    footprints.infer(data, earth)
    assert not calls
    footprints.infer(data, earth, ring_support=True)
    positive, measured, logs = calls.pop()
    np.testing.assert_allclose(positive, footprints._chart(xy[(i > 0) & (i != 2)], earth))
    direct = (i == 1) | (i > 5)
    np.testing.assert_allclose(measured, footprints._chart(xy[direct], earth))
    np.testing.assert_allclose(logs, obs.log_value[direct])


def test_biased_proximal_survey_does_not_set_the_regional_axis():
    # A common radial law, near-isotropic at the source. Five proximal
    # sections all lie on one side. Distant transects straddle the true axis.
    earth = EarthDomain.wgs84(0.)
    axis = np.array([earth.axis_scale, 1./earth.axis_scale])
    r = np.r_[np.geomspace(.8, 6., 5), np.geomspace(40., 400., 18)]
    offset = np.r_[np.linspace(.6, .95, 5), np.tile([-.15, 0., .15], 6)]
    z = np.log(200.) - 1.6*np.log1p(r/10.) - 9.*r/(15.+r)*(1.-np.cos(offset))
    test = np.arange(720)*np.pi/360.
    for angle in (0., 1., 3., 5.):
        data = Observations(_xy(r, offset+angle)*axis, z, r < 0., np.full_like(r, .25), np.arange(len(r)))
        training = footprints.FieldEvidence.from_rows(data.canonical(), [])
        fit, = footprints.infer(training, earth, ring_support=True)
        peak = test[fit.log_cm(_xy(200., test)*axis).argmax()]
        assert abs(np.angle(np.exp(1j*(peak-angle)))) < .15
    with pytest.raises(ValueError, match="directly observed"):
        footprints.infer(training, earth, ring_support=True, conditional=object())


def test_pooled_directional_score_is_one_penalty_on_the_observed_sum():
    points, marks = _survey()
    ring = RingSupport.from_training(points, points, marks, _rings(), _initial())
    angle = np.arange(48)*np.pi/24
    z = (40.*np.cos(angle - np.linspace(0., 2., 5)[:, None])).ravel()
    fractions = .5 + .4*np.cos(np.tile(angle, 5))
    logs = np.vstack([z + np.log(fractions), z + np.log1p(-fractions)])
    # Inner rings do not enter the directional loss.
    logs = np.pad(logs, ((0, 0), (48, 0)), constant_values=5.)
    value, grad = footprints._pooled_ring_score(ring, logs)
    target, dz = ring.score(z)
    assert target > 0. and value == pytest.approx(target)
    np.testing.assert_allclose(grad.sum(axis=0), dz, atol=1.e-12)
    v = np.random.default_rng(534).normal(size=logs.shape)
    plus = footprints._pooled_ring_score(ring, logs+1.e-5*v)[0]
    minus = footprints._pooled_ring_score(ring, logs-1.e-5*v)[0]
    assert (plus - minus)/2.e-5 == pytest.approx(np.sum(grad*v[:, -len(z):]), abs=1.e-8)
    other, reverse = footprints._pooled_ring_score(ring, logs[::-1])
    assert other == pytest.approx(value)
    np.testing.assert_allclose(reverse, grad[::-1], atol=1.e-12)


def test_split_package_checks_a_single_observed_directional_profile(monkeypatch):
    r = np.geomspace(1., 90., 12)
    xy = _xy(np.tile(r, 2), np.repeat([-.8, .8], len(r)))
    rows = Observations(xy, np.tile(4.-np.log(r), 2), np.zeros(len(xy), bool),
                        np.full(len(xy), .2), np.arange(len(xy)))
    data = footprints.FieldEvidence.from_rows(rows)
    earth = EarthDomain.wgs84(0.)
    unsteered = footprints.infer(data, earth, bisector=0.)
    calls = []
    original = RingSupport.from_training

    def inspect(positive, measured, logs, rings, initial):
        calls.append((positive, rings, initial))
        return original(positive, measured, logs, rings, initial)

    monkeypatch.setattr(RingSupport, "from_training", staticmethod(inspect))
    pair = footprints.infer(data, earth, bisector=0., ring_support=True)
    assert len(pair) == 2 and len(calls) == 1
    positive, rings, initial = calls[0]
    np.testing.assert_allclose(positive, footprints._chart(xy, earth))
    outer = rings.reshape(-1, 2)
    expected = [footprints.profile(outer, s.params, pooled=True) for s in unsteered]
    np.testing.assert_allclose(initial[-len(outer):], np.logaddexp(*expected))
