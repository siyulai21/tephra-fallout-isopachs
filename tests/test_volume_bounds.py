"""Independent controls for Poincaré/Jensen normalization and tilted volume bounds."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import logsumexp, i0e
from scipy.stats import norm

from benchmarks.wrapped_angular.volume_bounds import (
    Limits,
    TailBound,
    log_numerator_ceiling,
    radius,
    geometry_integrals,
)
from benchmarks.wrapped_angular.volume_proposal import Contrast, D, VAR, NormalLaw, prior_law
from benchmarks.wrapped_angular.volume_labels import MODES, N_SHAPE
from benchmarks.wrapped_angular.volume_disk import Disk, LEVELS
from src.empirical_isopach.models.wrapped_angular.geometry import (
    SCALES,
    SHAPES,
    basis,
    Continuation,
    NORMALIZED_TRANSPORT,
    transported_mean,
)


def test_no_unaccounted_planar_offset():
    geo = Continuation(NORMALIZED_TRANSPORT, 18.7, (0.0,) * 16, 0.75)
    with pytest.raises(ValueError, match="planar shift"):
        geometry_integrals(12.0, geo)


@pytest.mark.parametrize("k", [0, 1])
def test_prior_supremum_and_integrated_tilt_by_positive_quadrature(k):
    law = NormalLaw(np.log([0.4, 0.6]), np.array([1.0, 7.0]), 4.0)
    for T in (-np.inf, 3.0, 12.0, 27.0):
        for d in (0.08, 0.75, 5.0):
            bound = log_numerator_ceiling(law, np.array([d**2]), k, T)[0]
            for t0 in (-8.0, 3.0, 14.0, 40.0):

                def integrand(x):
                    t = t0 + d * x
                    # Independent calculation under a standard normal working variable.
                    return (
                        np.exp(k * t - 0.5 * x * x)
                        * np.sum(law.weights * np.exp(-0.5 * ((t - law.centre) / 4.0) ** 2))
                        / (2 * np.pi * 4.0)
                    )

                mass = (
                    quad(integrand, max(-16.0, (T - t0) / d), 16.0, epsabs=1.0e-13)[0]
                    if T < t0 + 16 * d
                    else 0.0
                )
                assert mass <= np.exp(bound) * (1.0 + 1.0e-10)
    with pytest.raises(ValueError):
        log_numerator_ceiling(law, -1.0, 0.0, 1.0)


def test_single_spatially_constant_feature_and_exact_group_weights():
    law = prior_law()
    # Constant t* within each label, so Jensen on the squared offsets is exact.
    t = np.array([1.1, -2.0, 11.5])
    d2 = np.array([0.01, 1.3, 0.4])
    limits = Limits(t, t, np.zeros(3), d2)
    prob = np.array([0.25, 0.5, 0.25])
    exact = np.array([norm.pdf(x, law.centre, np.sqrt(VAR + v)).mean() for x, v in zip(t, d2, strict=True)])
    report = TailBound(np.log(prob), limits, law)
    np.testing.assert_allclose(np.exp(report.lower), prob * exact, rtol=1.0e-12)
    mask = t > 0.0
    lo, hi = report.group(mask)
    assert np.exp(lo) <= np.sum((prob * exact)[mask]) / (prob @ exact) <= np.exp(hi)
    assert report.log_tail_upper(0.0, -np.inf) == 0.0
    assert report.log_tail_upper(0.0, np.log(1.0e12)) < np.log(1.0e-6)


def test_two_cell_correlated_bed_and_repeated_locations():
    b = np.array([[-0.8], [-0.8], [0.5]])
    noise = np.diag([0.08, 0.09, 0.18]) + 0.05
    residual = np.array([0.7, 0.8, 1.4])
    c = Contrast(b, noise, residual)
    w, d2 = c.amplitude
    u = c.coefficient_mean.item()
    v = c.coefficient_covariance.item()
    g = (w @ b).item()
    assert c.base_var == pytest.approx(d2 + g * g * v)
    a = (residual - b[:, 0] * u) @ w
    assert a == pytest.approx(c.base_amp.item())
    coef = np.array([-0.8, 0.5])
    trend = np.array([-1.0, 2.5])
    R = 0.8
    lower = a + logsumexp(trend + coef * u)
    upper = a + logsumexp(trend + coef * u + 0.5 * coef**2 * v)
    law = prior_law()
    limits = Limits(lower, upper, (R + np.sqrt(c.base_var)) ** 2, d2)

    def expectation(fn):
        def integrand(t):
            z = u + t * np.sqrt(v)
            tstar = (residual - b[:, 0] * z) @ w + np.log(np.exp(trend + coef * z).sum())
            return fn(tstar) * np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi)

        return quad(integrand, -12.0, 12.0, epsabs=1.0e-12)[0]

    centre = expectation(lambda x: x)
    assert lower <= centre <= upper
    assert expectation(lambda x: (x - centre) ** 2) < limits.variance
    density = expectation(lambda x: norm.pdf(x, law.centre, np.sqrt(VAR + d2)).mean())
    assert np.exp(limits.log_weight_floor(law)) <= density


@pytest.mark.parametrize("mode", MODES)
def test_production_features_and_angular_envelopes(mode):
    geo = Continuation(mode, 18.7, tuple(np.linspace(0.0, 1.0, 16)), 0.85)
    r = np.array([0.0, 0.1, 1.0, 18.69999, 18.7, 18.70001, 192.0, 900.0, D * 0.8, D - 1.0, D])
    a = np.arange(9) * 2 * np.pi / 9
    xy = (r[:, None, None] * np.column_stack((np.sin(a), np.cos(a)))[None, :, :]).reshape(-1, 2)
    disk = Disk(geo, LEVELS[-1])
    for s in SCALES:
        for amplitude in (1.0, 2.0):
            for power in (1.0, 2.0):
                b = basis(xy, 1.0, s, amplitude, power, "wrapped", geo)[:, 1:]
                assert np.linalg.norm(b, axis=1).max() <= radius(amplitude, power, geo.support) + 1.0e-10
        lo, hi = geometry_integrals(s, geo)
        selected = np.array([branch * len(SHAPES) + i for branch in range(3) for i in (0, 1, 37, 156, 270)])
        log_v = disk.evaluate((s, 1.0, 1.0), selected, np.zeros((len(selected), 125)))
        assert np.all(log_v >= lo[selected] - 1.0e-8)
        assert np.all(log_v <= hi[selected] + 1.0e-8)
        target = transported_mean(xy, 1.0, s, geo)
        assert target.shape[0] == N_SHAPE


def test_planar_bound_by_integrating_unbounded_radial_domain():
    # Scale out the exponential amplification and integrate far past the mode,
    # including a separate infinite tail. Independent angular mean via I0.
    for s, reach, e in ((3.0, 30.0, 0.0), (48.0, 100.0, 0.9), (192.0, 30.0, 0.98), (12.0, 1.0e4, 0.6)):
        alpha = 1.0 / (reach * (1.0 - e))
        c = alpha * s * (1.0 - np.sqrt(1.0 - e * e))

        def integrand(r):
            q = np.hypot(s, r)
            x = alpha * e * r
            return (r * (1.0 + alpha * q) * (s / q) ** 3) * np.exp(x - alpha * (q - s) - c) * i0e(x)

        edges = np.r_[0.0, s * 2.0 ** np.arange(-2, 20), np.inf]
        actual = sum(
            quad(integrand, a, b, epsabs=1.0e-12, epsrel=1.0e-11)[0] for a, b in zip(edges[:-1], edges[1:])
        )
        assert abs(np.log(actual / s**2)) < 1.0e-9
