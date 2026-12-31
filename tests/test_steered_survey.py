"""Checks on single-field SPS including its distinction between maps and forecasts."""

from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import benchmark, phase_transport, steered_survey as survey


def observations():
    r = np.r_[1., 1.2, 1.4, 1.5, np.geomspace(18., 300., 32)]
    angle = np.linspace(-1., 1., len(r)) + np.sin(np.arange(len(r)))
    xy = r[:, None]*np.c_[np.cos(angle), np.sin(angle)]
    y = 3. - .5*np.log(r) - r/70.*(2.-np.cos(angle))
    return Observations(xy, y, r < 0., .1+0.*r, np.arange(len(r)))


def test_supported_map_is_order_invariant_and_noise_enters_once():
    d = observations()
    a = survey.candidate().fit(d, 29.)
    b = survey.fit(d.subset(np.arange(len(d.xy))[::-1]), 29.)
    assert not a.sparse and survey.checks(a)
    np.testing.assert_allclose(a.median(d.xy), b.median(d.xy))
    law = a.distribution(d.xy)
    np.testing.assert_allclose(law.quantile(.5), a.median(d.xy))
    bed = a.distribution(d.xy, noise=True, log_sd=d.log_sd)
    np.testing.assert_allclose(bed.variances[0]-law.variances[0], a.scatter**2+d.log_sd**2)
    changed = replace(a, reference=replace(a.reference, intercept=a.reference.intercept+8.))
    np.testing.assert_array_equal(changed.median(d.xy), a.median(d.xy))
    assert changed.distribution(d.xy).variances.mean() > law.variances.mean()


def test_limits_are_scored_as_events_and_ranges_keep_both_ends():
    d = observations()
    d.reported_minimum[0] = True
    d.censored[-2:] = True
    d.lower_censored[-1] = True
    d.interval_log_upper[-1] = d.log_value[-1] + .5
    field = survey.fit(d, 40.)
    scores = benchmark.scores(field, d)
    for k in ['minimum', 'upper', 'interval']:
        assert scores[k] == 1 and np.isfinite(scores[k+'_nll'])
    assert d.reported_minimum[0] and not d.censored[0]
    with pytest.raises(ValueError, match="reported minima"):
        survey.fit(d.reported_bounds(), 40.)
    with pytest.raises(ValueError, match="positive"):
        survey.fit(d.subset([-2]), 40.)


def test_sparse_training_forecasts_do_not_claim_a_direction():
    d = observations().subset([1, 7, 18])
    field = survey.fit(d, 11.)
    assert field.sparse and survey.checks(field)
    axis = field.earth.axis_scale
    x = np.array([[10.*axis, 0.], [0., -10./axis], [20.*axis, 0.]])
    a, b, c = field.median(x)
    assert a == pytest.approx(b) and a > c
    assert np.isfinite(field.quartiles(x)).all()


def test_thinning_preserves_order_and_has_no_jump_at_a_site_radius():
    d = observations()
    f = survey.fit(d, 0.)
    t = f.thinning
    r = np.r_[0., np.geomspace(.001, f.earth.rho_max, 1000)]
    level = np.full_like(r, 2.)
    low = t.apply(level, 1., r)
    high = t.apply(level+1., 1., r)
    assert (np.diff(low) <= 1.e-12).all()
    np.testing.assert_allclose(high-low, t.contrast)
    assert t.contrast > 0
    # One global amplitude anchor, independent of any particular contour.
    pivot = f.model.pivot[0]
    radius = np.median(f.earth.rho(d.xy))
    z = t.apply(np.array([pivot]), pivot, np.array([radius]))
    assert z[0] == pytest.approx(pivot)


def test_smooth_profile_survives_one_removed_proximal_reading():
    d = observations()
    d.log_value[:4] += 2.
    earth = survey.EarthDomain.wgs84(0.)
    baseline = survey._shape(d, earth)
    # Isolate the calibration from changes to the underlying geometry.
    x = np.array([[0., 0.]])
    raw = baseline.logs(x)[:, 0]
    predictions = []
    for omit in [None, 0, 1, 2, 3]:
        subset = d if omit is None else d.subset(np.arange(len(d.xy)) != omit)
        t = survey._thinning(subset, earth, baseline)
        predictions.append(t.apply(raw, baseline.pivot[0], earth.rho(x))[0])
    assert np.ptp(predictions) < np.log(2.)


def test_smaller_steering_proposals_still_require_the_bend_screen(monkeypatch):
    d = observations()
    original = survey.fit(d, 0.).model.shapes[0]
    tests = []

    def reject(shape, motion, *, near_peak=False):
        tests.append((np.linalg.norm(motion.coefficients), near_peak))
        return 21., 0.

    monkeypatch.setattr(phase_transport, "_screen", reject)
    plain = replace(original, transport=None, core=None)
    result = phase_transport.fit(plain, d, backtrack=True)
    assert result.transport is None
    assert [deep for _, deep in tests] == [False, True, True]
    np.testing.assert_allclose([v for v, _ in tests], tests[0][0]*np.array([1., .5, .25]))
    np.testing.assert_array_equal(result.log_cm(d.xy), plain.log_cm(d.xy))


def test_median_matches_one_profile_at_all_distances():
    d = observations()
    f = survey.fit(d, 0.)
    r = np.r_[0., f.earth.rho(d.xy), f.earth.rho_max]
    xy = np.c_[r*f.earth.axis_scale, np.zeros(len(r))]
    g = f.model.logs(xy)[:, 0]
    expected = f.thinning.apply(g, f.model.pivot[0], r)
    np.testing.assert_allclose(f.median(xy), expected)
    assert np.isfinite(expected).all()
    assert expected[-1] < expected[0]


def test_sharp_shelf_between_contours_and_gradual_shoulder():
    r = np.linspace(0., 4., 401)
    angle = np.arange(180)*np.pi/90.
    band = np.exp(-.5*((r[:, None]-.875)/.07)**2)

    def notch(width):
        return 3.-r[:, None]-.1*band*np.exp((np.cos(angle)-1.)/width**2)

    field = notch(.1)
    # Both adjacent probes are smooth. No thickness, distance or bearing
    # selects the additional check.
    assert phase_transport._worst_indent(field, r) < 1.
    assert phase_transport._worst_indent(field, r, fine=True) > 60.
    assert phase_transport._worst_indent(np.roll(field-2., 19, axis=1), r*4, fine=True) > 60.
    assert phase_transport._worst_indent(notch(.15), r, fine=True) < 45.


def test_shelf_projection_is_local_periodic_and_scale_independent():
    r = np.geomspace(.01, 100., 289)
    theta = np.arange(240)*np.pi/120.
    background = -np.log(r[:, None]) + np.zeros_like(theta)
    lobe = np.exp(-.5*(np.log(r[:, None])/.25)**2 + (np.cos(theta)-1.)/.18**2)
    project = survey._shelf_correction
    np.testing.assert_array_equal(project(background, background, r), 0.)
    field = background + .5*lobe
    delta = project(field, background, r)
    assert np.max(np.diff((field+delta)[:, 0])) < np.max(np.diff(field[:, 0]))
    assert delta.min() < 0. < delta.max()
    np.testing.assert_array_equal(delta[:, len(theta)//2], 0.)
    np.testing.assert_allclose(delta[:, 1], delta[:, -1], atol=1.e-12)
    rotated = project(np.roll(field, 17, axis=1)+2., background+2., 10.*r)
    np.testing.assert_allclose(rotated, np.roll(delta, 17, axis=1), atol=1.e-12)


def test_calibrated_field_reduces_a_severe_turn_and_leaves_a_broad_shoulder_alone():
    earth = survey.EarthDomain.wgs84(0.)
    steer = phase_transport.corridor(observations(), earth)
    params = np.r_[4., 0., 2., np.zeros(6)]
    shape = survey.footprints.Shape(earth, params, -2., False, transport=steer)
    profile = survey.Profile((shape,), np.zeros(1), np.zeros((1, 3)))
    thinning = survey.Thinning(np.ones(1), np.ones(1), np.zeros(1), 1.)
    r = np.r_[0., np.geomspace(.025, 5., 289)]
    a = np.arange(240)*np.pi/120.
    points = r[1:, None, None]*np.c_[np.sin(a), np.cos(a)]
    xy = np.vstack([np.zeros(2), points.reshape(-1, 2)*[earth.axis_scale, 1./earth.axis_scale]])

    def adjust(width):
        # Inject a sector where steering almost cancels the radial decay.
        band = np.exp(-.5*((r[1:, None]-1.3)/.35)**2 + (np.cos(a)-1.)/width**2)
        z = np.r_[4., (4.-r[1:, None]-.56*band).ravel()]
        return z, survey.limit_shelves(profile, thinning, xy, r, z)

    def bend(z):
        return phase_transport._worst_indent(np.r_[np.repeat(z[0], len(a)), z[1:]].reshape(len(r), -1),
                                             r, fine=True)

    previous, revised = adjust(.45)
    assert bend(previous) > 45. > bend(revised)
    assert revised[0] == revised.max() == previous[0]
    np.testing.assert_array_equal(*adjust(.9))
