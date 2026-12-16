"""Finite-sample Monte Carlo ranks for independent equal-probability bins.

See docs/methods/quantile-ranks.md for the assumptions and proof.
"""

from fractions import Fraction
from functools import lru_cache
from math import comb

from scipy.stats import binom


def _small_tail(n, a, b, k, limit):
    """Test the binomial(a/b) lower tail through k against floor(delta * b**n)."""
    if k < 0:
        return True
    c = b - a
    mass = comb(n, k) * a**k * c ** (n - k)
    while True:
        limit -= mass
        if limit < 0:
            return False
        # The ratio P(k-1)/P(k) = u/v is < 1 here and decreases as k falls.
        # The remaining tail is at most mass * u/(v-u), including k=0.
        u, v = k * c, (n - k + 1) * a
        if mass * u <= limit * (v - u):
            return True
        mass = mass * u // v
        k -= 1


@lru_cache(maxsize=256)
def _lower(n, p, tail):
    a, b = p.as_integer_ratio()
    stop = n * a // b
    if stop == 0:
        return 0
    # The numerical quantile only seeds a search. Certify both neighbors using
    # integer binomial masses including equalities at the nominal error level.
    start = binom.ppf(float(tail), n, float(p))
    k = max(0, min(stop, int(start)))
    limit = b**n * tail.numerator // tail.denominator
    while k and not _small_tail(n, a, b, k - 1, limit):
        k -= 1
    while k < stop and _small_tail(n, a, b, k, limit):
        k += 1
    return k


def quantile_ranks(n, p, *, targets, budgets, error=Fraction(1, 20)):
    """One-based outer ranks, with 0 and n+1 for unbounded ends.

    Each of n independent draws may have its own law. Their average CDF must
    equal the fixed target law. Supply Fraction values for p and error.
    Include all quantiles, fits and possible stopping looks to be protected.
    """
    if any(type(i) is not int or i <= 0 for i in (n, targets, budgets)):
        raise ValueError("Expected positive integer sample, target and budget counts")
    if any(not isinstance(x, Fraction) or not 0 < x < 1 for x in (p, error)):
        raise ValueError("Expected rational probabilities strictly between zero and one")
    tail = error / (2 * targets * budgets)
    return _lower(n, p, tail), n + 1 - _lower(n, 1 - p, tail)
