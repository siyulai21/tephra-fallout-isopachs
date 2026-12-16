"""Verify the count inversion for stratified simulation uncertainty."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import binom

from benchmarks.wrapped_angular import calibration_precision as precision
from benchmarks.wrapped_angular.calibration_precision import penalty, quantile_limits, ranks, truth_limits
from benchmarks.wrapped_angular.enco_draws import QUANTILES, RELEASE_BUDGETS
from src.empirical_isopach.models.wrapped_angular.field import Coefficients, RegionalField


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


def test_ranks_protect_every_current_quantile_and_look():
    draws = np.arange(1., 2049.).reshape(2, -1)
    limits = precision.finite_limits(draws, 31)
    assert [(a["lower_rank"], a["upper_rank"]) for a in limits] == [(26, 82), (936, 1113), (1967, 2023)]
    for q, a, b in zip(np.quantile(draws, QUANTILES), limits, quantile_limits(draws, 31), strict=True):
        assert b["lower_km3"] < a["lower_km3"] == a["lower_rank"] < q
        assert q < a["upper_rank"] == a["upper_km3"] < b["upper_km3"]
        assert a["factor"] == max(q/a["lower_km3"], a["upper_km3"]/q)
    draws[1, -1] = np.inf
    with pytest.raises(ValueError):
        precision.finite_limits(draws, 31)


def test_bank_membership_and_coefficients():
    def bank(ids, labels=None, change=0.):
        groups = [(p, ids, (1., 3.), ids if labels is None else labels, np.full((32, 2), p+change))
                  for p in (0, 1)]
        return SimpleNamespace(count=32, groups=groups)

    ids = np.arange(32)
    ref = bank(ids)
    assert precision.bank_check(ref, bank(ids, change=.125)) == dict(max_absolute=.125, above_1e_minus_7=64)
    assert precision.bank_check(ref, bank(ids, change=1e-8))["above_1e_minus_7"] == 0
    for altered in [bank(ids, ids[::-1]), bank(ids[::-1]), bank(ids, change=np.nan)]:
        with pytest.raises(ValueError):
            precision.bank_check(ref, altered)
    duplicate = bank(ids // 2)
    with pytest.raises(ValueError, match="coverage"):
        precision.bank_check(duplicate, duplicate)


@pytest.mark.parametrize(("saved_n", "bad_start", "stop", "passed"),
                         [(4096, False, 1024, True), (1024, True, 4096, True), (1024, True, 65536, False)])
def test_first_stop_and_fixed_replay_are_separate(monkeypatch, saved_n, bad_start, stop, passed):
    calls = []

    def sample(law, n):
        calls.append(n)
        return SimpleNamespace(weights=np.full(2*n, .5/n))

    def integral(law, bank, domain, edges, rule):
        n = bank.weights.size//2
        volume = np.full((2*n, 1), 2. if n == 256 and bad_start else 1.)
        if rule == precision.integrate.RULES[0] and not passed:
            volume *= 1.02
        return volume

    monkeypatch.setattr(precision, "legacy", sample)
    monkeypatch.setattr(precision, "quadrature", integral)
    run = precision.regenerate(None, None, None, np.ones((2, saved_n)))
    assert run["archived_budget"]["max_relative"] == 0.
    current = run["current_stop"]
    assert current["refinement"][-1]["regional_draws_per_population"] == stop
    assert current["passed"] is passed
    assert calls == [n for n in RELEASE_BUDGETS if n <= max(stop, saved_n)]


def test_factor_geometry_uses_one_covariance_factor_across_both_populations():
    g = Coefficients((1., .5, .5), np.array([0]), np.array([0]), np.zeros((1, 2)), np.diag([4., 1.]))
    law = RegionalField(0., np.ones(1), [g])
    bank = law.coherent()
    assert precision.factor_check(bank, law)["max_relative_gram"] < 1e-13
    # Rotate in whitened coordinates. Mixing raw coordinates would alter C.
    transform = np.array([[0., .5], [-2., 0.]])
    for *_, x in bank.groups:
        x[:] = x @ transform
    assert precision.bank_check(bank, law.coherent())["above_1e_minus_7"] == 64
    assert precision.factor_check(bank, law)["max_relative_gram"] < 1e-13
    # Each half still passes separately. No common factor can now fit both.
    bank.groups[1][-1][:] *= -1
    assert precision.factor_check(bank, law)["max_relative_gram"] > .1
    bank.groups[0][3][0] += 1
    with pytest.raises(ValueError, match="component identities"):
        precision.factor_check(bank, law)


def test_hidden_direction_can_change_fresh_draws_without_changing_sample():
    # One common reflection fixes 64 vectors in 65 dimensions by construction.
    g = Coefficients((1., .5, .5), np.array([0]), np.array([0]), np.zeros((1, 65)), np.eye(65))
    law = RegionalField(0., np.ones(1), [g])
    fixed = law.coherent()
    vectors = np.vstack([r[-1] for r in fixed.groups])
    direction = np.linalg.qr(vectors.T, mode="complete")[0][:, -1]
    transform = np.eye(65) - 2 * np.outer(direction, direction)
    np.testing.assert_allclose(transform @ transform.T, g.covariance, atol=1e-13)
    np.testing.assert_allclose(vectors @ transform, vectors, atol=1e-13)
    fresh = law.coherent(32, 72821).groups[0][-1]
    assert np.max(abs(fresh @ transform - fresh)) > .01


def test_changed_component_mean_despite_identical_labels():
    g = Coefficients((1., .5, .5), np.arange(2), np.zeros(2, dtype=int), np.zeros((2, 3)), np.eye(3))
    law = RegionalField(0., np.array([.4, .6]), [g])
    fixed = law.coherent()
    g.beta[0, 0] = 2.
    assert precision.bank_check(fixed, law.coherent())["above_1e_minus_7"] >= 24
    assert precision.factor_check(fixed, law)["max_relative_gram"] > .1
