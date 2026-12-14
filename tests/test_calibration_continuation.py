"""Manufactured likelihood, support and finite-observable controls."""

from itertools import product
from math import exp, log, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import log_ndtr, ndtr
from scipy.stats import multivariate_normal, norm

from benchmarks.wrapped_angular import calibration_continuation as audit
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, LOCAL_DIRECTION, SCALES, SHAPES, Continuation, basis, transported_mean,
)


def geometry(u, mode=LOCAL_DIRECTION):
    return Continuation(mode, 9., tuple(u), .5 if mode == LOCAL_DIRECTION else 0.)


def manufactured():
    data = Observations(xy=np.array([[1., 1.], [1., 1.], [3., 8.], [8., 1.]]),
                        log_value=np.array([4.25, 4., 4.16, 3.95]),
                        log_sd=np.array([0., .15, .4, .12]), row_ids=np.arange(4),
                        censored=np.array([False, True, True, True]),
                        lower_censored=np.array([False, False, True, True]),
                        interval_log_upper=np.array([np.nan, np.nan, np.nan, 4.5]))
    return data


@pytest.mark.parametrize("mode", [LOCAL_DIRECTION, CROSSWIND_POLAR])
def test_mean_and_prior_change_across_every_branch(mode):
    xy = np.array([[0., 0.], [1., 1.], [3., -8.], [18., 1.], [20., 100.], [500., -6.], [12742., 0.]])
    u = np.r_[0., 1.e-11, np.linspace(.11, .94, 14)]
    v = u.copy()
    v[1:] += np.linspace(1.e-13, .0005, 15)
    a, b = geometry(u, mode), geometry(v, mode)
    changes = audit.prior(a, b)
    assert changes["changed_bearings"] == 15 and changes["changed_prior_support"] == 0
    assert changes["max_common_log_change"] > 0.
    assert 0. < changes["prior_tv"] < changes["max_variance_change"]
    assert changes["max_common_log_change"] == pytest.approx(
        np.log(v[1]/u[1])+np.log1p(u[1])-np.log1p(v[1]))
    for scale in SCALES:
        left, right = [transported_mean(xy, 1., scale, config) for config in (a, b)]
        assert left.shape == right.shape == (882, len(xy))
        bound = .75*audit.MAX_ETA*changes["max_variance_change"]
        assert np.max(np.abs(right-left)) < bound+1.e-11
    assert audit.prior(a, a)["prior_tv"] == 0.


def test_box_and_analytic_joint_density_with_one_bounded_reading():
    data = manufactured()
    lower, upper = audit.box(data)
    np.testing.assert_allclose(lower, [4.25, 3., 4.16, 3.95])
    np.testing.assert_allclose(upper, [4.25, 4., 5.16, 4.5])
    state = geometry(np.linspace(.1, .9, 16))
    for j in (1, 2, 3):
        subset = data.subset([0, j])
        raw = audit.evidence_inputs(subset, 1., state)
        check = audit.evidence(raw["diagonal"], raw["residual"], raw["width"])
        mean = transported_mean(subset.xy, 1., 192., state)[SHAPES.index((10000., 0., 0.))]
        features = basis(subset.xy, 1., 192., 1., 2., continuation=state)
        covariance = features @ features.T+np.diag(subset.log_sd**2+audit.BOX_NOISE**2+1.e-9)
        y = subset.log_value
        ratio = covariance[1, 0]/covariance[0, 0]
        m = mean[1]+ratio*(y[0]-mean[0])
        sd = sqrt(covariance[1, 1]-ratio*covariance[0, 1])
        interval = ndtr((upper[j]-m)/sd)-ndtr((lower[j]-m)/sd)
        log_joint = (norm.logpdf(y[0], mean[0], sqrt(covariance[0, 0]))+log(interval)
                     +log(raw["selected_prior"])-check["log_normalization"])
        assert np.isfinite(log_joint) and check["log_floor"] < log_joint
        # Direct integration retains covariance at the repeated position too.
        direct = quad(lambda v: multivariate_normal.pdf([y[0], v], mean, covariance), lower[j], upper[j])[0]
        assert log(direct)+log(raw["selected_prior"])-check["log_normalization"] == pytest.approx(log_joint)


def test_mgf_subevent_bounds_include_a_rare_prior_label():
    for z, threshold, a, b, w in product((-13., 0., 2.), (-12., -1., 6.), (-.003, .002),
                                         (0., .0025), (-.0002, .0002)):
        p = log(.01)-.5*z*z+log_ndtr(threshold)
        q = log(.01)+w-.5*(z-a)**2+log_ndtr(threshold-b)
        d = np.hypot(a, b)
        gap = abs(w)+d*sqrt(-2.*p)
        assert -gap-.5*d*d <= q-p <= gap


def test_continuous_state_and_log_thickness_cdf_at_fixed_thresholds():
    # Shared random intercept, one point and one bounded reading at a repeated coordinate.
    variance = audit.MIN_VARIANCE
    sigma, step = sqrt(variance), 2.e-4

    def density(x, delta):
        center = x+delta
        return (norm.pdf(x, scale=4.)*exp(-.5*((.13-center)/sigma)**2)
                *(ndtr((.4-center)/sigma)-ndtr((-.16-center)/sigma)))

    def cumulative(cut, shift):
        return quad(density, -5., cut, args=(shift,), epsabs=1.e-14)[0]

    p, q = cumulative(5., 0.), cumulative(5., step)
    limits = audit.sensitivities(2, step, 0., log(p))
    assert 0. < limits["state_tv"] < limits["cdf_upper"] < .1
    for threshold in (-1., 0., .45, 1.):
        x = cumulative(threshold, 0.)/p
        assert abs(x-cumulative(threshold, step)/q) < limits["state_tv"]
        assert abs(x-cumulative(threshold-step, step)/q) < limits["cdf_upper"]
    assert audit.sensitivities(2, 0., 0., log(p))["cdf_upper"] == 0.
    assert audit.sensitivities(1, 1., 0., -1.)["state_tv"] == 1.


def test_withhold_geometry_and_support_mismatches():
    u = np.linspace(0., 1., 16)
    state = geometry(u)
    saved = audit.summary(1., state)
    raw = audit.evidence_inputs(manufactured(), 1., state)
    item = dict(saved=saved, recomputed=saved.copy(), box=raw)
    assert audit.compare(item)["cdf_upper"] == 0.
    item["recomputed"]["axis"] = 1.0000000000001
    assert audit.compare(item)["status"] == "different-geometry"
    u[0] = 1.e-12
    item["recomputed"] = audit.summary(1., geometry(u))
    observed = audit.compare(item)
    assert observed["status"] == "different-support" and observed["changed_prior_support"] > 0
    assert "state_tv" not in observed
    exact = audit.evidence([20.], [1.], [0.])
    assert exact["log_normalization"] == pytest.approx(-.5*log(2.*pi*audit.MIN_VARIANCE))
