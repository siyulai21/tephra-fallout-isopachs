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


def test_inner_excess_requires_distinct_sites_and_decays():
    d = observations()
    r = np.linalg.norm(d.xy, axis=1)
    residual = 3.*(r < 2.)
    scale, lift = survey._inner(d, r, residual)
    assert 0. < lift < 3. and 1.5 <= scale <= 3.1
    indices = np.r_[0, 0, 0, 0, 1, 2, np.arange(4, len(r))]
    assert survey._inner(d.subset(indices), r[indices], residual[indices])[1] == 0.
    assert survey._inner(d, r, -residual)[1] == 0.
    f = replace(survey.fit(d, 0.), scale=scale, lift=lift)
    test = np.array([[0., 0.], [100., 0.]])
    delta = f.median(test)-replace(f, lift=0.).median(test)
    assert delta[0] == pytest.approx(lift) and 0 <= delta[1] < 1.e-5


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


def test_continuation_preserves_supported_levels_and_damps_remote_tail():
    d = observations()
    f = replace(survey.fit(d, 0.), lift=0.)
    near = f.model.logs(d.xy)[:, 0]
    z = f.median(d.xy)
    np.testing.assert_allclose(z[near >= f.threshold], near[near >= f.threshold])
    assert np.all(z[near < f.threshold] < f.threshold)
    outer = np.array([[f.earth.rho_max * f.earth.axis_scale, 0.]])
    assert f.median(outer)[0] < f.threshold
