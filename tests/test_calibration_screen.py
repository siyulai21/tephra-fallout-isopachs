"""Check the sign conventions and limiting dependence cases in the screening study."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import log_ndtr, ndtr, ndtri

from benchmarks.wrapped_angular.calibration_design import FIELDS, surveys
from benchmarks.wrapped_angular.calibration_events import (
    COUNTS, adaptive, bivariate, cluster, conditional, pair_coordinates,
)
from benchmarks.wrapped_angular.calibration_screen import constructed, location_choices
from benchmarks.wrapped_angular.calibration_selection import EPS, conservative, real_result, selection
from src.empirical_isopach.core.likelihood import interval_log_probability
from src.empirical_isopach.core.observations import Observations


def test_conditional_signs_and_one_location_noise():
    data = Observations(
        xy=np.array([[0., 0.], [1., 0.], [2., 0.]]), log_value=np.array([1.5, .1, .4]),
        censored=np.array([False, True, True]), log_sd=np.array([.1, .3, 0.]), row_ids=np.arange(3),
        lower_censored=[False, True, False], interval_log_upper=[np.nan, 1.1, np.nan],
    )
    gram = np.outer([.7, .8, -.5], [.7, .8, -.5])
    noise = .5**2 + data.log_sd**2 + 1e-9
    expected = gram[0, 1:] * 1.5 / (noise[0] + .49)
    shared = gram[1:, 1:] * noise[0] / (noise[0] + .49)
    sd = np.sqrt(np.diag(shared) + noise[1:])
    _, lo, hi, lp, rho = conditional(data, np.zeros((1, 3)), gram, .5)
    np.testing.assert_allclose(lo[0], ([.1, -np.inf] - expected) / sd)
    np.testing.assert_allclose(hi[0], ([1.1, .4] - expected) / sd)
    np.testing.assert_allclose(np.exp(lp[0]), ndtr(hi[0]) - ndtr(lo[0]))
    assert rho[0] == pytest.approx(shared[0, 1] / sd.prod())
    assert rho[0] < 0.
    single = data.subset([0, 2])
    _, _, _, _, corr = conditional(single, np.zeros((1, 2)), gram[::2, ::2], .5)
    assert corr[0] == pytest.approx(shared[1, 1] / sd[1]**2)


def test_two_upper_limits_and_orthant_identity():
    rho = np.array([-.99, -.5, -.1, 0., .1, .5, .99])
    high = np.zeros((len(rho), 2))
    panel = SimpleNamespace(lower=high - np.inf, upper=high, logp=log_ndtr(high), correlation=rho)
    args = pair_coordinates(panel)
    log_joint = bivariate(args, 256)
    np.testing.assert_allclose(np.exp(log_joint), .25 + np.arcsin(rho)/(2*np.pi), atol=3e-11, rtol=0.)
    for k in range(len(rho)):
        assert adaptive(args, k, log_joint[k])["absolute_log_difference"] < 1.e-9


def test_interval_reordering_reflection_and_rare_upper_limit():
    low = np.array([1., -4., -2., 10.])
    high = np.array([1.3, .2, -.4, 10.1])
    bound = np.array([.5, 1., -41., -15.])
    rho = np.array([.6, -.85, 0., -.9])
    panel = SimpleNamespace(
        lower=np.column_stack([low - np.inf, low]), upper=np.column_stack([bound, high]),
        logp=np.column_stack([log_ndtr(bound), interval_log_probability(low, high)]), correlation=rho,
    )
    args = pair_coordinates(panel)
    np.testing.assert_allclose(args[3], np.where(low > 0., -rho, rho))
    estimates = bivariate(args, 256)
    assert estimates[2] < -800. and estimates[2] == pytest.approx(panel.logp[2].sum())
    for j, (a, b, c, r) in enumerate(zip(low, high, bound, rho, strict=True)):
        def scaled(x):
            k = (c - r*x)/np.sqrt(1.-r*r)
            return np.exp(-.5*x*x + log_ndtr(k) - estimates[j]) / np.sqrt(2*np.pi)
        assert quad(scaled, a, b)[0] == pytest.approx(1., abs=1.e-9)


def test_cluster_identity_limits_and_crossing_parameterizations():
    m = np.array(COUNTS)
    a = np.array([0., .4, .7, 0., .5, -.1])
    r = np.array([.5, 0., 1., .50000000001, .98, .1])
    mass = cluster(a, r, 256)
    np.testing.assert_allclose(mass[0], 1./(m+1), rtol=1.e-10)
    np.testing.assert_allclose(mass[3], mass[0], rtol=1.e-9)
    np.testing.assert_allclose(mass[1], ndtr(.4)**m, rtol=1.e-12)
    np.testing.assert_allclose(mass[2], ndtr(.7), rtol=1.e-12)
    for i in (4, 5):
        def direct(z):
            return np.exp(-.5*z*z) * ndtr((a[i] - np.sqrt(r[i])*z) / np.sqrt(1.-r[i]))**32 / np.sqrt(2*np.pi)
        assert mass[i, -1] == pytest.approx(quad(direct, -12., 12., epsabs=1e-14)[0], rel=1.e-8)


def test_selection_extremes_and_dependence_bounds():
    cases = list(constructed())
    assert len(cases) == 5
    result = [row[1][0] for row in cases]
    assert all(r["resolved"] and r["alternative_selected"] == 97 and r["screen_selected"] == 96 for r in result)
    assert result[0]["actual_loss"] == pytest.approx(.99*.5**32 / (.01*.99**32 + .99*.5**32))
    assert result[-1]["actual_loss"] == pytest.approx(.99*.5 / (.01*.99 + .99*.5))
    assert result[0]["nominal"] == "below" and result[-1]["numerical"] == "above"
    assert all(r["actual_loss"] <= r["loss_bound"] and r["alternative_loss"] < EPS for r in result)
    assert np.all(np.diff([r["actual_loss"] for r in result]) > 0.)
    assert conservative(np.zeros(100), np.ones(100)).all()
    point = np.linspace(-20., 0., 160)
    lp = log_ndtr(ndtri(np.linspace(.2, .8, len(point))))[:, None]
    rule = selection(point, lp)
    panel = SimpleNamespace(point=point, logp=lp, screen=rule.score, group_size=40)
    score = real_result(panel)[0]
    assert score["screen_selected"] == score["alternative_selected"] == score["joint_selected"]
    assert score["actual_loss"] == pytest.approx(score["screen_loss"])
    assert score["loss_bound"] == pytest.approx(score["screen_loss"])


def test_one_coordinate_per_cluster_and_retained_detections():
    for shape in FIELDS:
        data = dict(surveys(shape, 72437))["inspected"]
        for info, subset in location_choices(data):
            assert subset.censored.sum() == 1
            assert str(subset.row_ids[subset.censored][0]) == info["bounded_ids"]
            np.testing.assert_array_equal(subset.row_ids[~subset.censored], data.row_ids[~data.censored])
