"""Checks of conditional variances and the resulting concentration comparisons."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from benchmarks.wrapped_angular.enco_precision import (
    NORMAL_WIDTH, SIGN_GUARD, TOL, Noise, central, concentration, concentration_radius,
    condition, direct, floor, location, stored,
)


def density(x, variance=1.):
    return np.exp(-.5*x*x/variance)/np.sqrt(2.*np.pi*variance)


def integrate(function, low, high):
    value, error = quad(function, low, high, epsabs=1.e-12, epsrel=1.e-12)
    assert error < 1.e-10
    return value


@pytest.mark.parametrize("count,common", [(1, 0.), (5, 0.), (5, .3)])
def test_one_reading_and_repeated_sites_with_and_without_local_noise(count, common):
    B = np.full((count, 1), 4.)
    k = Noise.from_covariance(.25*np.eye(count)+common)
    reading = B[:1]
    fit = condition(B, k, reading)
    expected = 1./(1./16.+1./(.25/count+common))
    np.testing.assert_allclose([fit.volume_variance, fit.variance.item()], expected, rtol=1.e-12)
    np.testing.assert_allclose(direct(B, k, reading), expected, rtol=1.e-12)
    packet = stored(fit.covariance, reading)
    np.testing.assert_allclose(packet.volume_variance, expected, rtol=1.e-12)


def test_complete_conditioning_in_two_spaces_and_noise_limit():
    rng = np.random.default_rng(104728)
    B = np.column_stack((np.full(9, 4.), rng.normal(size=(9, 5))))
    probes = np.column_stack((np.full(19, 4.), rng.normal(size=(19, 5))))
    rows = np.r_[probes, probes-probes[2]]
    V = rng.normal(size=(9, 2))
    noise = Noise.from_covariance(V@V.T+.6*np.eye(9))
    exact = condition(B, noise, rows)
    direct_cov = np.eye(B.shape[1])-B.T@np.linalg.solve(noise.covariance+B@B.T, B)
    np.testing.assert_allclose(exact.covariance, direct_cov, atol=1.e-13)
    np.testing.assert_allclose(exact.variance, direct(B, noise, rows), atol=1.e-13)
    np.testing.assert_allclose(exact.variance, stored(direct_cov, rows).variance, atol=1.e-13)
    assert exact.variance[21] == 0.
    assert exact.variance[:19].min() >= exact.volume_variance
    # All six coefficient coordinates are measured independently in the limit.
    assert np.linalg.matrix_rank(B) == B.shape[1]
    scale = []
    for sd in (1., .1, .01, 1.e-5):
        result = condition(B, Noise.from_covariance(sd**2*np.eye(len(B))), rows)
        scale.append(result.variance.max())
    assert np.max(np.diff(scale)) < 0. and scale[-1] < 1.e-8


def test_monotonicity_with_intercept_and_fixed_local_columns():
    rng = np.random.default_rng(9012)
    basis = np.column_stack((np.full(24, 4.), rng.normal(size=(24, 6))))
    design = np.column_stack((np.full(12, 4.), rng.normal(size=(12, 6))))
    rows = np.r_[design, design-design[-1]]
    loads = rng.normal(size=(24, 4))
    K = .2*np.eye(24)+loads@loads.T
    result = []
    for amplitude in (1., 2.):
        a = np.r_[1., np.full(4, amplitude), 1., 1.]
        result.append([condition(basis*a, Noise.from_covariance(n*n*K+.01*np.eye(24)),
                                 rows*a).variance for n in (.3, .55, 1.4)])
    for axis in (0, 1):
        assert np.min(np.diff(result, axis=axis)) >= -1.e-12


def test_concentration_ceiling_attained_for_common_centres_but_wider_when_separated():
    weights = np.array([.3, .7, 0.])
    sd = np.array([[.4, .4], [1., 1.], [1.e6, 1.e6]])
    mean = np.array([[3., -4.], [3., 4.], [-1.e9, -1.e9]])
    root = floor(weights, sd)
    np.testing.assert_allclose(root.mass, .95, atol=1.e-13)
    intervals = central(weights, mean, sd**2)
    width = intervals.high-intervals.low
    np.testing.assert_allclose(width[0], root.lower[0], atol=1.e-10, rtol=0.)
    assert width[1] > root.upper[1]+5.
    np.testing.assert_allclose(intervals.cdf_low, .025, atol=1.e-12)
    np.testing.assert_allclose(intervals.cdf_high, .975, atol=1.e-12)
    assert (root.lower > NORMAL_WIDTH*.4).all()
    np.testing.assert_array_equal(root.largest_sd, [1., 1.])
    assert np.all((root.radius > 0.) & (root.radius < TOL))
    assert (intervals.low_clearance > SIGN_GUARD).all() and (intervals.high_clearance > SIGN_GUARD).all()
    assert (intervals.width_radius <= TOL).all()


def test_mixture_concentration_inversion_sensitivity_and_deterministic_mass():
    w = np.array([.25, .25, .5])
    sd = np.array([[0., 0., 0.], [.2, 1., 0.], [3., 4., 0.]])
    # A centred mixture CDF on either side of its true root moves by
    # enough to imply a width bound, even with a deterministic atom.
    for q in (.27, .7, .95):
        root = floor(w, sd, q=q)
        np.testing.assert_array_equal(root.largest_sd, [3., 4., 0.])
        assert root.lower[-1] == root.radius[-1] == 0.
        for delta in (-1.e-6, 1.e-6):
            moved = np.maximum(0., root.lower+delta)
            value = concentration(w, sd, moved)
            radius = concentration_radius(q, value[:2], root.largest_sd[:2])
            assert np.all(radius >= abs(delta))
    # If a full quarter of the mass is deterministic, width zero
    # still qualifies at exact equality.
    same = floor(w, sd, q=.25)
    np.testing.assert_array_equal(same.lower, np.zeros(3))
    with pytest.raises(ArithmeticError, match="sensitive"):
        floor([.95, .05], np.array([[1.], [1.e8]]))
    with pytest.raises(ArithmeticError, match="survival"):
        concentration_radius(.95, [.5], [1.])
    with pytest.raises(ValueError, match="sensitivity"):
        concentration_radius(.95, [.95], [-1.])


def test_forward_residual_does_not_resolve_a_quantile_on_a_plateau():
    mean = np.array([[-100.], [100.]])
    weights = np.array([.975, 1.-.975])
    sd = np.ones_like(mean)
    # Several widely separated candidates all have zero binary64 residual.
    for x in (-20., 0., 20.):
        assert (weights @ ndtr(x-mean)).item() == .975
        with pytest.raises(ArithmeticError, match="CDF signs"):
            location(weights, mean, sd, np.array([x]), .975)
    for q in (.025, .975):
        endpoint = np.array([ndtri(q)])
        exact = np.zeros_like(mean)
        gap, radius = location(weights, exact, sd, endpoint, q)
        assert gap.item() > 1.e-10 and 2.*radius.item() <= TOL
        with pytest.raises(ArithmeticError, match="CDF signs"):
            location(weights, exact, sd, endpoint+TOL, q)
        with pytest.raises(ArithmeticError, match="horizontal"):
            location(weights, exact, sd, np.array([1.e12]), q)


def test_deterministic_mixture_mass_and_invalid_inputs():
    w = np.array([.25, .75])
    sd = np.array([[0., 0., 1.], [1., 0., 0.]])
    result = floor(w, sd, q=.5)
    np.testing.assert_allclose(result.lower, [2.*ndtri(2./3.), 0., 0.], atol=1.e-13)
    np.testing.assert_allclose(result.mass, [.5, 1., .75])
    with pytest.raises(ValueError):
        floor([.2, .75], sd)
    with pytest.raises(ValueError):
        central(w, np.zeros_like(sd), sd**2)
    with pytest.raises(ValueError):
        concentration(w, sd, -np.ones(3))
    with pytest.raises(ValueError):
        condition(np.ones((1, 2)), Noise.from_covariance(np.eye(1)), np.ones((1, 2)))


def test_interval_reading_by_integrating_both_densities():
    k = Noise.from_covariance(np.array([[.5]]))
    sd = np.sqrt(k.volume_variance)
    marginal = np.sqrt(16.5)
    low, high = -.5, 1.75
    event = ndtr(high/marginal)-ndtr(low/marginal)
    for left, right in ((-1., 1.), (1., 2.5), (-.2, .3)):
        def known(a):
            return density(a, 16.)*(ndtr((high-a)/np.sqrt(.5))-ndtr((low-a)/np.sqrt(.5)))
        def conditional(y):
            shift = y*16./16.5
            return density(y, 16.5)*(ndtr((right-shift)/sd)-ndtr((left-shift)/sd))
        first = integrate(known, left, right)/event
        second = integrate(conditional, low, high)/event
        ceiling = 2.*ndtr((right-left)/(2.*sd))-1.
        np.testing.assert_allclose(first, second, atol=1.e-12, rtol=0.)
        assert first < ceiling


def test_two_region_log_volume_by_independent_positive_quadrature():
    y = 1.5
    noise = Noise.from_covariance(np.array([[.6]]))
    B = np.array([[4., 1.]])
    terms = np.array([[4., 1.25], [4., -.75]])
    fit = condition(B, noise, terms)
    sd = np.sqrt(fit.volume_variance)
    # Integrate the scalar regional coefficient z. The known two-region areas
    # are in units of 10^5 km², so the log sum is in km³.
    def field(z):
        return np.logaddexp(np.log(2.4)+1.25*z, np.log(3.8)-.75*z)
    def conditional(t):
        def contribution(z):
            shift = field(z)+(y-z)*16./16.6
            return density(z-y/17.6, 1.-1./17.6)*ndtr((t-shift)/sd)
        return integrate(contribution, -np.inf, np.inf)
    lo, hi = [brentq(lambda t: conditional(t)-q, -12., 20.) for q in (.025, .975)]
    assert hi-lo > NORMAL_WIDTH*sd
    # Integrate the original observation density and two priors over this
    # same interval before dividing by the independent marginal density of Y.
    def joint(z):
        def density_given(a):
            return density(a, 16.)*density(y-z-a, .6)
        return density(z)*integrate(density_given, lo-field(z), hi-field(z))
    hit = integrate(joint, -np.inf, np.inf)/density(y, 17.6)
    np.testing.assert_allclose(hit, .95, atol=1.e-10, rtol=0.)
    # In an intercept-only field the conditional width vanishes if the
    # intercept itself is held fixed. The mixture argument retains it.
    fixed = np.full(10, 1.25+np.log(2.4+3.8))
    assert np.ptp(fixed) == 0. and sd > 0.
