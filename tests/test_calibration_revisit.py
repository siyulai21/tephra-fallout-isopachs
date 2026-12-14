"""Independent controls for repeat allocation, adaptive whitening and binary distances."""

from itertools import product

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import binom

from benchmarks.wrapped_angular.calibration_indicators import binary, covariance
from benchmarks.wrapped_angular.calibration_replicates import (
    allocation, full_information, gaussian_tv, state, tangent,
)


@pytest.mark.parametrize("fraction", [0., .5, .95])
def test_relaxation_covers_all_integer_allocations(fraction):
    delta = np.array([.4, .65, -.14])
    kernel = np.array([[1., .2, .3], [.2, 1., .45], [.3, .45, 1.]])
    summary, ledger = allocation(delta, kernel, fraction, 5)
    shared = fraction*kernel
    count = np.array([.3, 2.8, .2])
    q, gradient = state(delta, shared, 1.-fraction, count)
    ceiling = tangent(q, gradient, count, 5)
    for index in range(len(delta)):
        change = np.eye(len(delta))[index]*1.e-6
        derivative = (state(delta, shared, 1.-fraction, count+change)[0]-
                      state(delta, shared, 1.-fraction, count-change)[0])/(2.e-6)
        assert derivative == pytest.approx(gradient[index], rel=1.e-6)
    best = 0.
    for path in product(range(len(delta)), repeat=5):
        counts = np.bincount(path, minlength=len(delta))
        direct = full_information(delta, shared, 1.-fraction, path)
        assert direct == pytest.approx(state(delta, shared, 1.-fraction, counts)[0], rel=1.e-11)
        assert direct <= ceiling+1.e-10
        best = max(best, direct)
    assert summary["upper_q"]+1.e-10 >= best >= summary["greedy_q"]-1.e-10
    assert ledger["greedy"].sum() == 5 and ledger["continuous"].sum() == pytest.approx(5.)
    if not fraction:
        assert summary["single_q"] == pytest.approx(best)
        assert summary["upper_q"] == pytest.approx(best)


def test_adaptive_normal_innovation_completion():
    # A second observation uses a different information budget on each
    # side of the first threshold. Integrate the common mass under P0.
    first = .7
    branches = [(-12., 0., .2), (0., 12., .9)]

    def common(x, shift):
        l1 = first*x-.5*first*first
        normal = np.exp(-.5*x*x)/np.sqrt(2.*np.pi)
        return normal*(ndtr(l1/shift-.5*shift)+np.exp(l1)*ndtr(-l1/shift-.5*shift))

    adaptive = 1.-sum(quad(common, a, b, args=(shift,))[0] for a, b, shift in branches)
    # Completion adds independent variation .9^2-shift^2 to the last step.
    completed = 1.-sum(quad(common, a, b, args=(.9,))[0] for a, b, _ in branches)
    assert completed == pytest.approx(gaussian_tv(first**2+.9**2, 1.), abs=1.e-12)
    assert adaptive < completed


def test_threshold_marginals_and_exact_independent_ring():
    mu, nu, sd = -.5, .2, .55
    law = binary(np.full(12, mu), np.full(12, nu), np.zeros(12), sd, np.eye(12))
    counts = np.arange(13)
    p, q = ndtr(mu/sd), ndtr(nu/sd)
    exact = .5*abs(binom.pmf(counts, 12, p)-binom.pmf(counts, 12, q)).sum()
    assert law["ring_tv"] == pytest.approx(exact)
    assert law["moment_lower"] <= exact and law["pair_tv"] <= exact
    assert law["lower"] == pytest.approx(exact-law["rounding"])


def test_binary_indicators_at_median_and_correlated_pair():
    rho = .45
    corr = np.array([[1., rho], [rho, 1.]])
    matrix, law, order, conditioned = covariance(np.zeros(2), corr)
    exact = np.arcsin(rho)/(2.*np.pi)
    assert order < 1.e-12 and conditioned < 1.e-12
    np.testing.assert_allclose(matrix, [[.25, exact], [exact, .25]])
    np.testing.assert_allclose(law[0], [.25+exact, .25-exact, .25-exact, .25+exact])
    result = binary(np.array([-.2, .4]), np.array([.3, .2]), np.zeros(2), .4, corr)
    assert "ring_tv" not in result
    assert result["moment_lower"] <= result["pair_tv"] and result["single_tv"] <= result["pair_tv"]
