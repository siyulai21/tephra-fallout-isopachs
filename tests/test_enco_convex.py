"""Manufactured conditional distributions and comparisons with independent integrations."""

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import log_ndtr, logsumexp

from benchmarks.wrapped_angular.enco_convex import (
    coefficient_box, component_bounds, distribution, innovation_mean, maximum, signed_quotient,
)
from benchmarks.wrapped_angular.enco_convex_check import finite, geometry, matched, rare, standard
from benchmarks.wrapped_angular.enco_huilo import pair_brackets


def test_symmetric_convex_calls_but_reversed_survival_directions():
    rows = matched()
    assert len(rows) == 5
    assert rows[0]["conditional_survival"] == 1. and rows[-1]["conditional_survival"] == 0.
    assert rows[1]["conditional_survival"] > rows[1]["gaussian_survival"]
    assert rows[3]["conditional_survival"] < rows[3]["gaussian_survival"]
    assert all(x["conditional_call"] < x["gaussian_call"] for x in rows)


def test_conditioned_correlated_volume_and_scalar_functionals():
    rows = finite()
    assert len(rows) == 66
    assert max(abs(x["quadrature_error"]) for x in rows) < 1.e-11
    assert all(x["actual"] <= x["upper"]+1.e-12 for x in rows)
    assert any(x["target"] == "volume" and x["upper"] < 1. for x in rows)
    assert max(x["mean_error"] for x in rows) < 1.e-11


def test_far_orthants_in_log_space_preserve_zero_and_nonzero_correlations():
    rows = rare()
    assert min(x["log_probability"] for x in rows) < -3000.
    for rho in (-.5, 0., .5):
        series = [x for x in rows if x["rho"] == rho]
        gaps = [abs(x["asymptotic_ratio"]-1.) for x in series]
        assert gaps[2] < gaps[1] < gaps[0] and gaps[-1] < .006
    assert max(x["log_gap"] for x in rows if not x["rho"]) < 1.e-10
    assert max(x["log_gap"] for x in rows if x["rho"] > 0.) > 100.


@pytest.mark.parametrize("rho", [-.75, 0., .81])
def test_upper_and_interval_shift_box_by_separate_one_dimensional_integral(rho):
    H = standard(rho)
    lo, hi = np.array([-.9, -np.inf]), np.array([1.8, .5])
    mu = np.array([[0., 0.], [1.1, -.3], [-2., 1.], [4., 2.]])
    table = pair_brackets(mu, H, lo, hi)
    shifts = innovation_mean(mu, H, lo, hi, table[:, 2:])
    for i, m in enumerate(mu):
        # Integrate the standard-normal innovation U exactly conditional on Z.
        def integrate(function):
            def integrand(z):
                end = (hi[1]-m[1]-rho*z)/H[1, 1]
                return function(z, end)*np.exp(-.5*z*z)/np.sqrt(2.*np.pi)
            return quad(integrand, lo[0]-m[0], hi[0]-m[0], epsabs=1.e-14)[0]

        prob = integrate(lambda z, e: np.exp(log_ndtr(e)))
        x = integrate(lambda z, e: z*np.exp(log_ndtr(e)))
        u = integrate(lambda z, e: -np.exp(-.5*e*e)/np.sqrt(2.*np.pi))
        normalized = np.array([x, u])/prob
        assert np.all(normalized > shifts.lower[i]-1.e-10)
        assert np.all(normalized < shifts.upper[i]+1.e-10)
        assert np.linalg.norm(normalized) <= shifts.radius[i]+1.e-10
        if not rho:
            np.testing.assert_allclose(shifts.lower[i], normalized, atol=1.e-10, rtol=0.)


def test_unbounded_event_cancellation_and_unstable_derivative_fallback():
    H, mu = standard(.5), np.zeros((1, 2))
    whole = np.array([-np.inf, -np.inf])
    unconstrained = innovation_mean(mu, H, whole, -whole, np.zeros((1, 2)))
    np.testing.assert_array_equal(unconstrained.lower, np.zeros((1, 2)))
    assert not unconstrained.fallback.any()
    # The rounded log mass of a nine-sigma interval can be zero. Its
    # conditional shift is small, but has a definite negative sign.
    near = innovation_mean(mu, np.eye(2), whole, np.array([9., np.inf]), np.zeros((1, 2)))
    assert near.lower[0, 0] <= near.upper[0, 0] < 0. and not near.fallback.any()
    np.testing.assert_allclose(near.lower[0, 0], -np.exp(-40.5)/np.sqrt(2.*np.pi), atol=1.e-31, rtol=0.)
    # An exact symmetric interval has equal endpoint densities, as does a
    # near-centred one to plotting accuracy. The broad analytic fallback is valid.
    lo, hi = np.array([-1., -np.inf]), np.array([1., np.inf])
    for eps in [0., 1.e-10]:
        box = innovation_mean(mu+eps, H, lo, hi, np.array([[-.4, -.35]]))
        assert box.fallback.item() and np.all(box.lower < 0.) and np.all(box.upper > 0.)
        np.testing.assert_allclose(box.upper, np.sqrt(.8))
        np.testing.assert_array_equal(box.upper, -box.lower)
    # One coordinate irrelevant, the other truncated but far in the log tail.
    hi = np.array([-40., np.inf])
    p = log_ndtr(-40.)
    x = innovation_mean(mu, H, whole, hi, np.full((1, 2), p))
    assert not x.fallback.any() and x.upper[0, 1] == 0. and -40.1 < x.upper[0, 0] < -40.
    with pytest.raises(ValueError):
        innovation_mean(mu, H, whole, hi, np.full((1, 2), -np.inf))
    with pytest.raises(ValueError):
        innovation_mean(mu, np.zeros((2, 2)), whole, hi, np.full((1, 2), p))


def test_integral_inputs_cannot_truncate_nonintegral_means():
    inputs = np.zeros((1, 2), dtype=int)
    values = innovation_mean(inputs, np.eye(2, dtype=int), [-np.inf, -np.inf], [0, 0],
                             np.full((1, 2), np.log(.25)))
    for end in (values.lower, values.upper):
        assert end.dtype == np.float64
        np.testing.assert_allclose(end, -np.sqrt(2./np.pi), atol=1.e-14, rtol=0.)


def test_very_small_signed_density_and_coefficient_basis_uncertainty():
    a = np.array([-1800., -np.inf, -16., -np.inf])
    b = np.array([-np.inf, -1800., -16.+1.e-12, -np.inf])
    lo, hi, bad = signed_quotient(a, b, np.full(4, -1.), np.zeros(4))
    assert lo[0] == 0. and 0. < hi[0] <= np.exp(-700.)
    assert hi[1] == 0. and -np.exp(-700.) <= lo[1] < 0.
    assert hi[3] == lo[3] == 0.
    np.testing.assert_array_equal(bad, [False, False, True, False])
    rng = np.random.default_rng(1237)
    H = standard(-.35)
    location = rng.normal(size=(10, 2))
    lower, upper = np.array([-np.inf, -np.inf]), np.array([-.7, -.3])
    mass = pair_brackets(location, H, lower, upper)
    shift = innovation_mean(location, H, lower, upper, mass[:, 2:])
    D = rng.uniform(-.12, .12, (2, 4))
    beta = rng.normal(size=(10, 4))
    C = np.eye(4)*.3+D.T@D
    central, radius = coefficient_box(beta, D, shift)
    c = rng.normal(size=(31, 4))
    d = rng.uniform(0., .3, size=c.shape)
    base = rng.normal(size=(31, 10))
    log_m, sd = distribution(base, c, d, central, radius, C)
    for _ in range(100):
        w = c+d*rng.uniform(-1., 1., size=d.shape)
        r = rng.uniform(shift.lower, shift.upper)
        variance = np.sum((w@C)*w, axis=1)
        conditional = beta+r@D
        assert np.all(variance <= sd*sd+1.e-12)
        assert np.all(np.abs(conditional-central) <= radius+1.e-12)
        assert np.all(base+w@conditional.T+.5*variance[:, None] <= log_m+1.e-12)
    with pytest.raises(ValueError):
        distribution(base, c, d, central, radius, C+np.eye(4))


def test_degenerate_allocation_at_strict_threshold_and_independent_target():
    m, sd = distribution(np.zeros((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)),
                         np.ones((1, 1)), np.zeros((1, 1)), np.eye(1))
    values = component_bounds(m, sd, [.5, 1., 2.])
    np.testing.assert_array_equal(values["combined25"], [[0., -np.inf, -np.inf]])
    shift = innovation_mean(np.zeros((1, 2)), standard(.8), np.full(2, -np.inf),
                            np.zeros(2), np.array([[-1.1, -.8]]))
    mean, radius = coefficient_box(np.array([[.5]]), np.zeros((2, 1)), shift)
    np.testing.assert_array_equal(mean, [[.5]])
    np.testing.assert_array_equal(radius, [[0.]])


def test_box_ratio_against_all_corners_with_ties_empty_weights_and_underflow():
    rng = np.random.default_rng(327)
    for repeat in range(32):
        low = -12345.-rng.uniform(0., 10., size=6)
        high = low+rng.uniform(0., 3., size=6)
        if repeat % 3 == 0:
            low[:2] = -np.inf
            high[1] = -np.inf
        if repeat == 0:
            low[:] = -np.inf
        val = np.r_[[-np.inf, -.2, -.2, 0.], -rng.uniform(size=2)]
        answers = []
        for corner in product([False, True], repeat=len(low)):
            weights = np.where(corner, high, low)
            if np.isfinite(weights).any():
                answers.append(logsumexp(weights+val)-logsumexp(weights))
        result = maximum(low, high, val)
        assert result.log_upper <= result.log_simple+1.e-12
        np.testing.assert_allclose(result.log_upper, max(answers), atol=1.e-11, rtol=0.)
    assert maximum(np.zeros(2), np.zeros(2), np.full(2, -np.inf)).log_upper == -np.inf
    zero = maximum([-np.inf]*2, [-np.inf, 0.], [-np.inf]*2)
    assert zero.prefix == 2 and zero.log_upper == -np.inf
    with pytest.raises(ValueError):
        maximum(np.ones(2), np.zeros(2), np.full(2, -np.inf))


def test_transport_weights_and_endpoint_controls():
    rows = geometry()
    assert len(rows) == 2
    for row in rows:
        assert max(row["discrepancy"], row["kernel_excess"], row["total_error"]) < 1.e-8
