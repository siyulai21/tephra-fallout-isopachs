"""Verify the count inversion for stratified simulation uncertainty."""

import numpy as np
import pytest
from scipy.stats import binom

from benchmarks.wrapped_angular.calibration_precision import penalty, quantile_limits, ranks, truth_limits
from benchmarks.wrapped_angular.enco_draws import QUANTILES, RELEASE_BUDGETS


@pytest.mark.parametrize("budget", RELEASE_BUDGETS)
def test_independent_quantile_rank_check_and_simultaneous_ranges(budget):
    draws = np.random.default_rng(1943).lognormal(size=(2, budget))
    levels = np.quantile(draws, QUANTILES)
    ordinary = quantile_limits(draws, 1)
    simultaneous = quantile_limits(draws, 29)
    for q, single, multiple in zip(levels, ordinary, simultaneous, strict=True):
        assert multiple["lower_km3"] <= single["lower_km3"] <= q
        assert multiple["upper_km3"] >= single["upper_km3"] >= q
        assert multiple["factor"] >= single["factor"] >= 1.
    assert ordinary[0]["lower_rank"] + ordinary[2]["upper_rank"] == 2*budget + 1


def test_unbounded_limits_and_truth_classification():
    low, _, high = quantile_limits(np.ones((2, 4)), 29)
    assert low["lower_km3"] == 0. and high["upper_km3"] is None
    assert low["factor"] == high["factor"] == np.inf
    for count, label in [(0, "below"), (250, "unresolved"), (5000, "inside"), (9750, "unresolved"),
                         (10000, "above")]:
        out = truth_limits(count, 10000, 42)
        assert out["status"] == label
        assert out["cdf_lower"] <= count / 10000. <= out["cdf_upper"]


def test_exact_nonidentical_bernoulli_tail_probabilities():
    # Independent bin pairs p_h, with a common mean fixed at the target CDF.
    n = 400
    k = np.arange(n//2+1)
    for p in QUANTILES:
        delta = .7*min(p, 1-p)
        mass = np.convolve(binom.pmf(k, n//2, p+delta), binom.pmf(k, n//2, p-delta))
        left, right = ranks(n, p, 3)
        assert mass[:left].sum() < np.exp(-penalty(3))
        assert mass[right:].sum() < np.exp(-penalty(3))
        for i in (max(0, left-1), left, right-1, min(right, n)):
            out = truth_limits(i, n, 3)
            assert (out["cdf_lower"] <= p <= out["cdf_upper"]) == (left <= i < right)
