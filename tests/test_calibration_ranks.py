"""Recheck the rank algorithm using exact polynomial expansion and heterogeneous atoms."""

from fractions import Fraction as F
from itertools import combinations_with_replacement

import pytest

from benchmarks.wrapped_angular import calibration_ranks as method


def distribution(probabilities):
    mass = [F(1)]
    for p in probabilities:
        left = mass + [0]
        right = [0] + mass
        mass = [x * (1 - p) + y * p for x, y in zip(left, right, strict=True)]
    return mass


def test_brackets_by_exact_expansion():
    for n in (1, 2, 7, 20, 37):
        for p in (F(1, 40), F(1, 7), F(1, 2), F(39, 40)):
            mass = distribution([p] * n)
            for targets, budgets in [(1, 1), (7, 5)]:
                tail = F(1, 40 * targets * budgets)
                left = max(i for i in range(n + 1) if i <= n * p and sum(mass[:i]) <= tail)
                right = min(i for i in range(1, n + 2) if i >= n * p + 1 and sum(mass[i:]) <= tail)
                assert method.quantile_ranks(n, p, targets=targets, budgets=budgets) == (left, right)


def test_exact_equality_and_search_seed(monkeypatch):
    # One-tailed probability of all failures for n=4 is exactly 1/16.
    # Deliberately bad proposals must give the same final ranks.
    for proposal in [0, 4]:
        monkeypatch.setattr(method.binom, "ppf", lambda *args: proposal)
        method._lower.cache_clear()
        for offset, expected in [(0, (1, 4)), (-1, (0, 5)), (1, (1, 4))]:
            alpha = F(1, 8) + F(offset, 10**20)
            assert method.quantile_ranks(4, F(1, 2), targets=1, budgets=1, error=alpha) == expected
    method._lower.cache_clear()


def test_heterogeneous_ties_and_guard():
    # Bernoulli events are 'value equals zero', with the other value one.
    # Under the pooled distribution the median is zero even at equality.
    n = 8
    p = F(1, 2)
    left, right = method.quantile_ranks(n, p, targets=1, budgets=1, error=F(1, 4))
    assert (left, right) == (2, 7)
    for bins in combinations_with_replacement((F(0), F(1, 4), p, F(3, 4), F(1)), n):
        mass = distribution(bins)
        # Misses below and above use different inequalities at an atom.
        error = sum(mass[:left]) if sum(bins) >= n * p else sum(mass[right:])
        assert error <= F(1, 8)
    # At k=1 the mean is 3/2, too close for binomial lower-tail dominance.
    scores = [F(1), F(1, 2)]
    assert sum(distribution(scores)[:2]) > sum(distribution([F(3, 4)] * 2)[:2])


def test_release_schedule():
    assert [method.quantile_ranks(2048, F(i, 40), targets=87, budgets=5) for i in (1, 20, 39)] == [
        (26, 82),
        (937, 1112),
        (1967, 2023),
    ]
    assert method.quantile_ranks(131072, F(1, 40), targets=87, budgets=5) == (3061, 3498)


def test_invalid_arguments():
    for key, bad in (
        ("targets", True),
        ("budgets", 0),
        ("n", -1),
        ("p", 0.025),
        ("p", F(1)),
        ("error", F(0)),
    ):
        args = dict(n=20, p=F(1, 40), targets=1, budgets=5)
        args[key] = bad
        with pytest.raises(ValueError):
            method.quantile_ranks(**args)
