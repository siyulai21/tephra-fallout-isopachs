"""Finite-law moment, inversion and exact-probability checks of the paired CDF method."""

import numpy as np
import pytest
from scipy.special import gammaln

from benchmarks.wrapped_angular.calibration_marginal_ratio import (
    PENALTY, SLOPES, correction, limits, summarize, totals,
)


def test_finite_conditional_laws_obey_both_paired_moment_inequalities():
    probabilities = np.array([.12, .21, .43, .24])
    ratios = np.array([0., 1., .23, .95])
    cdf = np.array([0., .05, .95, 1.])
    for t in (0., .15, .5, .96, 1.):
        z = ratios*(cdf-t)
        W = z[:, None]+z[None, :]-2.*(probabilities@z)
        D = (z[:, None]-z[None, :])**2
        assert probabilities@(W*W)@probabilities == pytest.approx(probabilities@D@probabilities)
        for slope in SLOPES:
            d = correction(slope)
            assert 0. < 2.*d < slope
            for sign in (-1., 1.):
                assert probabilities@np.exp(sign*slope*W-d*D)@probabilities <= 1.+1.e-14
    with pytest.raises(ValueError, match="monotone"):
        correction(.4)


def test_grouping_preserves_denominator_and_dispersion_for_every_probe():
    rng = np.random.default_rng(391847)
    ratio = rng.random((2, 512))
    scores = rng.random((2, 512, 6, 4))
    parts = summarize(ratio, scores, 8)
    denominator, numerator, a, b, c = totals(parts)
    np.testing.assert_allclose(denominator, ratio.sum())
    for t in [0., .37, 1.]:
        z = ratio[..., None, None]*(scores-t)
        np.testing.assert_allclose(z.sum(axis=(0, 1)), numerator-t*denominator)
        np.testing.assert_allclose(((z[0]-z[1])**2).sum(axis=0), a-2.*b*t+c*t*t)
    np.testing.assert_allclose(limits(parts), limits(summarize(ratio, scores, 128)))
    with pytest.raises(ValueError, match="Invalid"):
        summarize(ratio+1., scores)
    with pytest.raises(ValueError, match="Impossible"):
        totals(dict(parts, cross=np.full_like(parts["cross"], 100.)))


def test_paired_inversion_including_degenerate_and_boundary_probabilities():
    coefficients = np.array([0., .001, .1, .5, .99, 1.])
    ratio = np.ones((2, 1024))
    known = np.broadcast_to(coefficients, (*ratio.shape, len(coefficients)))
    estimate, lo, hi = limits(summarize(ratio, known))
    # Zero discordance for every pair makes the largest lambda optimal.
    radius = PENALTY/(max(SLOPES)*ratio.size)
    np.testing.assert_allclose(estimate, coefficients)
    np.testing.assert_allclose(lo, np.maximum(0., coefficients-radius))
    np.testing.assert_allclose(hi, np.minimum(1., coefficients+radius))
    estimate, lo, hi = limits(summarize(np.zeros_like(ratio), known))
    assert np.isnan(estimate).all() and np.all(lo == 0.) and np.all(hi == 1.)


def test_exact_enumeration_of_all_bernoulli_pair_counts_against_direct_acceptance():
    # Each state has numbers of (1,1), discordant and (0,0) pairs. Evaluate the
    # exact multinomial distribution of all states without simulating any data.
    n = 40
    states = np.array([(i, j, n-i-j) for i in range(n+1) for j in range(n-i+1)])
    both, discordant, _ = states.T
    parts = dict(denominator=np.array([2.*n]), numerator=(2.*both+discordant)[None, :],
                 constant=discordant[None, :].astype(float), cross=np.zeros((1, len(states))),
                 square=np.zeros(1))
    error = .1
    penalty = np.log(2.*len(SLOPES)/error)
    _, lo, hi = limits(parts, penalty)
    for t in [.03, .11, .32, .62, .88, .95]:
        rate = np.array([t*t, 2.*t*(1.-t), (1.-t)**2])
        probability = np.exp(gammaln(n+1)-gammaln(states+1).sum(axis=1)+states@np.log(rate))
        assert probability.sum() == pytest.approx(1.)
        outside = (lo > t) | (hi < t)
        direct = np.any([s*np.abs((2*both+discordant)-2*n*t) > penalty+correction(s)*discordant
                         for s in SLOPES], axis=0)
        np.testing.assert_array_equal(outside, direct)
        assert 0. < probability[outside].sum() < error


def test_weighted_inversion_matches_the_two_signed_quadratic_constraints():
    rng = np.random.default_rng(735193)
    ratio = rng.random((2, 1024))
    probability = rng.random((2, 1024))
    estimate, lo, hi = limits(summarize(ratio, probability))
    assert lo < estimate < hi
    for edge, sign in [(lo, 1.), (hi, -1.)]:
        z = ratio*(probability-edge)
        discordance = ((z[0]-z[1])**2).sum()
        reserve = [PENALTY+correction(s)*discordance-sign*s*z.sum() for s in SLOPES]
        assert min(reserve) == pytest.approx(0., abs=1.e-11)
