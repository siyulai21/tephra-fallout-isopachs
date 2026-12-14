"""Independent bivariate and graph controls for the 16-ray probability bounds."""

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit, log_ndtr, ndtr

from benchmarks.wrapped_angular.enco_vent_pairs import (
    LEFT, RIGHT, N, check, difference, directions, owen, pair_bounds, probabilities, standardize,
)


def conditional(a, b, rho):
    """Independent positive integral, splitting each narrow CDF transition."""
    if abs(rho) == 1.:
        return ndtr(min(a, b)) if rho > 0. else max(0., ndtr(a)-ndtr(-b))
    s = np.sqrt((1.-rho)*(1.+rho))
    points = [-np.inf, a]
    if rho != 0.:
        jumps = (b+np.array([-14., 0., 14.])*s)/rho
        points = sorted(points+[v for v in jumps if -38. < v < a])

    def f(x):
        return np.exp(-.5*x*x)*ndtr((b-rho*x)/s)/np.sqrt(2.*np.pi)

    value, budget = np.sum([quad(f, l, h, epsabs=2.e-14, epsrel=2.e-14)
                            for l, h in zip(points[:-1], points[1:], strict=True)], axis=0)
    assert budget < 1.e-11
    return value


def test_owen_rare_formula_and_signed_pairs_by_conditional_integration():
    args = list(product((-.7, -.05, -1.e-16, 0., .12, 2.5), (-2., -.7, 0., 1.e-25, 4.)))
    x, y = np.array(args).T
    for rho in (-1., -1.+1.e-12, -.86, -.01, 0., .7, 1.-1.e-12, 1.):
        z = np.zeros((len(x), N))
        z[:, 0], z[:, 1] = x, y
        two = pair_bounds(z, np.full(len(LEFT), 1.-rho), np.full(len(LEFT), 1.+rho))
        exact = np.array([conditional(a, b, rho) for a, b in args])
        np.testing.assert_allclose(expit(two.log_odds_lower[:, 0]), exact, rtol=0., atol=1.1e-12)
        union = ndtr(x)+ndtr(y)-exact
        np.testing.assert_allclose(np.exp(two.union_lower[:, 0, 0]), union, rtol=0., atol=1.1e-12)
        np.testing.assert_allclose(np.exp(two.left_extra[:, 0]), ndtr(x)-exact, rtol=0., atol=1.1e-12)
        np.testing.assert_allclose(np.exp(two.right_extra[:, 0]), ndtr(y)-exact, rtol=0., atol=1.1e-12)
        if abs(rho) < 1.:
            both = np.array([conditional(-abs(a), -abs(b), rho) for a, b in args])
            actual = owen(-np.abs(x), -np.abs(y), np.full(len(x), 1.-rho), np.full(len(x), 1.+rho))
            np.testing.assert_allclose(actual, both, rtol=0., atol=1.e-13)


def assert_bound(z, loading, truth):
    _, minus, plus = directions(loading)
    out, selected, _, _ = probabilities(z, minus, plus)
    p = np.exp(check(out)[..., 0])
    assert np.all(p[:, 4] <= truth+1.e-11) and np.all(truth <= p[:, 5]+1.e-11)
    assert all(int(x).bit_count() == 15 for x in selected)
    return out


def test_independent_and_rank_one_controls_and_exceedance_ties():
    rng = np.random.default_rng(547)
    z = rng.normal(-1.4, .8, size=(45, N))
    assert_bound(z, np.eye(N), -np.expm1(log_ndtr(-z).sum(axis=1)))
    signs = np.repeat([1., -1.], N//2)
    truth = np.minimum(1., ndtr(z[:, :8].max(axis=1))+ndtr(z[:, 8:].max(axis=1)))
    one = assert_bound(z, signs[:, None], truth)
    # A contiguous block of equal signs admits a spanning tree exactly
    # reproducing the two one-sided maxima when it can use the required pairs.
    common = np.full((1, N), -.5)
    same = assert_bound(common, np.ones((N, 1)), np.array([ndtr(-.5)]))
    np.testing.assert_allclose(np.exp(same[0, 2:, 0]), ndtr(-.5), atol=1.e-13)
    # Subtracting the last cycle edge too would give zero on this example.
    np.testing.assert_allclose(N*ndtr(-.5)-N*ndtr(-.5), 0.)
    assert np.exp(one[:, 4, 0]).min() > 0.
    load = np.zeros((N, 3))
    sd, minus, plus = directions(load)
    mu = np.zeros((3, N))
    mu[1, 3] = .1
    mu[2] = -1.
    logs, *_ = probabilities(standardize(mu, sd), minus, plus)
    np.testing.assert_array_equal(np.exp(logs[..., 0]), np.repeat([[0.], [1.], [0.]], 6, axis=1))


def test_two_factor_angular_integral_and_rotation():
    theta = np.arange(N)*2.*np.pi/N
    coefficients = np.column_stack((np.cos(theta), np.sin(theta)))
    c = np.array([-2., 0., .03, .25, 1., 1.8, 3., 5.])
    z = -np.repeat(c[:, None], N, axis=1)
    a = np.pi/N
    exact = np.array([quad(lambda t: np.exp(-.5*(x/np.cos(t))**2), 0., a, epsabs=1.e-14)[0]/a
                      if x > 0. else 1. for x in c])
    estimate = assert_bound(z, coefficients, exact)
    for shift in (1, 4, 7):
        rotated = assert_bound(z, np.roll(coefficients, shift, axis=0), exact)
        np.testing.assert_allclose(np.exp(rotated), np.exp(estimate), atol=1.e-11, rtol=0.)
    assert estimate[3, 5, 0] < estimate[3, 1, 0] or estimate[5, 5, 0] < estimate[5, 1, 0]


def prim(weights):
    """Independent scalar Prim maximum tree on the sparse graph."""
    found = {0}
    result = 0.
    for _ in range(N-1):
        eligible = [i for i, (a, b) in enumerate(zip(LEFT, RIGHT)) if (a in found) ^ (b in found)]
        e = max(eligible, key=weights.__getitem__)
        found.update([LEFT[e], RIGHT[e]])
        result += weights[e]
    assert len(found) == N
    return result


def test_spanning_scores_match_independent_prim_and_direct_sums():
    rng = np.random.default_rng(71704)
    for rows in (np.eye(N), np.ones((N, 1)), rng.normal(size=(N, 6))):
        z = np.vstack((rng.normal(-2.6, .55, size=(60, N)), np.zeros((1, N)), np.full((1, N), -1.8)))
        _, a, b = directions(rows)
        log_bounds, bits, _, _ = probabilities(z, a, b)
        weights = expit(pair_bounds(z, a, b).log_odds_lower)
        for i, v in enumerate(weights):
            pick = np.array([(int(bits[i]) >> j) & 1 for j in range(len(v))], bool)
            assert pick.sum() == N-1
            expected = prim(v)
            np.testing.assert_allclose(v[pick].sum(), expected, rtol=0., atol=1.e-12)
            raw = ndtr(z[i]).sum()
            cycle = raw-v[:N].sum()+v[:N].min()
            np.testing.assert_allclose(np.exp(log_bounds[i, [3, 5], 0]),
                                       np.minimum(1., [cycle, raw-expected]), atol=1.e-12, rtol=0.)


def test_both_log_tails_long_after_direct_probabilities_underflow():
    z = np.repeat(np.array([-1.e5, -40., 40., 1.e5])[:, None], N, axis=1)
    _, a, b = directions(np.eye(N))
    out, _, substitutions, _ = probabilities(z, a, b)
    np.testing.assert_array_equal(substitutions, 24)
    lp = log_ndtr(z[:2, 0])
    np.testing.assert_allclose(out[:2, 4, 0], lp, rtol=1.e-13)
    np.testing.assert_allclose(out[:2, 5, 0], lp+np.log(N), rtol=1.e-13)
    np.testing.assert_allclose(out[2:, 4, 1], log_ndtr(-z[2:, 0]), rtol=1.e-13)
    assert np.isneginf(out[2:, 5, 1]).all()
    assert np.isneginf(difference(-np.inf, -np.inf))


def test_near_alignment_and_scaling():
    a = np.ones((N, 2))
    a[:, 1] = 0.
    a[1, 1] = 1.e-11
    a[2] = -a[1]
    sd, gap, other = directions(a)
    assert 0. < gap[0] < 1.e-20 and other[1] == 0.
    shift = np.broadcast_to(np.linspace(-3., .1, N), (1, N))
    z = standardize(shift, sd)
    expected = probabilities(z, gap, other)[0]
    scale = np.geomspace(.1, 1.e5, N)
    sd, gap, other = directions(a*scale[:, None])
    estimate = probabilities(standardize(shift*scale, sd), gap, other)[0]
    np.testing.assert_allclose(np.exp(estimate), np.exp(expected), atol=1.e-11, rtol=0.)
    with pytest.raises(ValueError):
        directions(np.ones((N-1, 2)))


def test_sub_ulp_cdf_gaps_are_positive_for_near_equal_rank_one_cutoffs():
    t = 1.e-20
    x = np.full((1, N), -t)
    signs = np.ones((N, 1))
    signs[1] = -1.
    _, a, b = directions(signs)
    cells = pair_bounds(x, a, b)
    expected = np.log(2.*t/np.sqrt(2.*np.pi))
    np.testing.assert_allclose(cells.union_lower[0, 0, 1], expected, rtol=0., atol=1.e-13)
    assert cells.union_lower[0, 0, 0] < 0.
    bounds, *_ = probabilities(x, a, b)
    np.testing.assert_allclose(bounds[0, 4, 1], expected, atol=1.e-13, rtol=0.)
    x[0, 1] = -2.*t
    _, a, b = directions(np.ones_like(signs))
    cells = pair_bounds(x, a, b)
    np.testing.assert_allclose(cells.left_extra[0, 0], expected-np.log(2.), rtol=0., atol=1.e-13)
    assert np.isneginf(cells.right_extra[0, 0])
