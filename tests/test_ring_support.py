"""Tests of the training-only SPS directional regularizer."""

import numpy as np
import pytest

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import footprints
from src.empirical_isopach.models.ring_support import RingSupport


def _xy(distance, angle):
    return np.asarray(distance)[..., None] * np.stack((np.sin(angle), np.cos(angle)), axis=-1)


def _rings():
    return _xy(np.geomspace(5., 300., 5)[:, None], np.arange(48)*np.pi/24)


def test_log_gradient_both_sides_of_spread_and_free_amplitude():
    points = np.array([[.2, 5.], [-1., 8.], [2., 22.], [-.2, 48.]])
    ring = RingSupport.from_training(points, points[:0], np.array([]), _rings())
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
    one = RingSupport.from_training(p, p, z, r)
    assert one.mean[-1, 0] < one.mean[0, 0]
    rot = np.array([[.6, -.8], [.8, .6]])
    ix = [3, 2, 1, 0, 4, 0, 0]
    q = 1000.*p[ix] @ rot
    two = RingSupport.from_training(q, q, z[ix], 1000.*r @ rot)
    logs = np.random.default_rng(43).normal(size=(5, 48))
    assert one.score(logs)[0] == pytest.approx(two.score(logs)[0])
    np.testing.assert_allclose(one.score(logs)[1], two.score(logs)[1], atol=1.e-10)
    single = RingSupport.from_training(p[:1], p[:0], z[:0], r)
    assert single.score(logs)[0] == 0.


def test_crosswind_gradient_discourages_following_a_flank():
    r = np.repeat(np.geomspace(20., 300., 6), 3)
    angle = np.tile([-.1, 0., .1], 6)
    x = _xy(r, angle)
    radial = 5. - np.log(r)
    centered = RingSupport.from_training(x, x, radial, _rings())
    flank = RingSupport.from_training(x, x, radial + 3.*np.sin(angle), _rings())
    assert np.all(centered.precision > 0.)
    np.testing.assert_allclose(flank.precision, 0., atol=1.e-9)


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

    def inspect(positive, measured, logs, rings):
        calls.append((positive, measured, logs))
        return original(positive, measured, logs, rings)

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
