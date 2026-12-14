"""Sharp bounds on simultaneous reports under an explicit binary observation model.

Synthetic mathematical control. See docs/methods/joint-reports.md. No case
files, fitted models, NumPy or scipy are used. All probabilities are exact.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations
from math import comb


@dataclass(frozen=True)
class Witness:
    probability: Q
    # Entries (number of latent successes, mass). Given the count, select
    # the successful sites uniformly without replacement.
    masses: tuple[tuple[int, Q], ...]


def _prob(value):
    if not isinstance(value, (Q, int, str)) or isinstance(value, bool):
        raise TypeError("Use a fraction, integer or exact decimal string")
    x = Q(value)
    if not 0 <= x <= 1:
        raise ValueError("Probabilities must be in [0,1]")
    return x


def _left(n, m, s):
    """Match E K and E K(K-1) by a law on zero and two adjacent counts."""
    if not m:
        return {0: Q(1)}
    a = min(n - 1, 1 + s // m)
    left = (a * m - s) / a
    right = (s - (a - 1) * m) / (a + 1)
    return {0: 1 - left - right, a: left, a + 1: right}


def bounds(n, p, both, q0, q1):
    """Return least and greatest possible P(all n reports agree with target).

    p and both are average marginal and average distinct-pair joint
    probabilities of *latent* success. Reports are conditionally independent
    given the entire binary vector, with probabilities q0 or q1 according
    only to the local bit. Neither stationarity nor a Gaussian model is
    required. See the proof for when extra information can narrow the range.
    """
    q0, q1 = map(_prob, (q0, q1))
    return _solve(n, p, both, lambda j: q1**j * q0 ** (n - j), 1 if q1 >= q0 else -1)


def from_reports(n, marginal, joint, q0=0, q1=1):
    """Use moments of reported indicators, with optional known common response.

    Without a specified response law the bits are the reports themselves.
    Known response probabilities can give narrower bounds. Witness counts
    then refer to latent bits, including when those bits are unidentified.
    """
    r, t, u, v = map(_prob, (marginal, joint, q0, q1))
    if u == v:
        if r != u or t != u**2:
            raise ValueError("Inconsistent with an uninformative response")
        # Any feasible latent count law works. Choose the all-zero law.
        return bounds(n, 0, 0, u, v)
    p = (r - u) / (v - u)
    pair = (t - 2 * u * r + u * u) / (v - u) ** 2
    return bounds(n, p, pair, u, v)


def exchangeable_bounds(p, both, channels):
    """Allow a different (q0,q1) at each site. The latent vector must now be exchangeable.

    Uses O(n²) rational operations for the polynomial, plus an O(n³)
    vertex search if its count sequence changes third-difference sign.
    Suitable for small, fixed lists of sites. Never infer exchangeability
    just from a shared pair probability.
    """
    coefficients = [Q(1)]
    for u, v in channels:
        q0, q1 = map(_prob, (u, v))
        updated = [Q(0)] * (len(coefficients) + 1)
        for j, c in enumerate(coefficients):
            updated[j] += q0 * c
            updated[j + 1] += q1 * c
        coefficients = updated
    n = len(coefficients) - 1
    f = [x / comb(n, j) for j, x in enumerate(coefficients)]
    delta = f
    for _ in range(3):
        delta = [b - a for a, b in zip(delta, delta[1:])]
    direction = 1 if all(x >= 0 for x in delta) else -1 if all(x <= 0 for x in delta) else 0
    return _solve(n, p, both, f.__getitem__, direction)


def _solve(n, p, both, objective, direction):
    if type(n) is not int or n < 2:
        raise ValueError("Provide at least two sites")
    m = n * _prob(p)
    s = n * (n - 1) * _prob(both)
    k = m.numerator // m.denominator
    if not 2 * k * m - k * (k + 1) <= s <= (n - 1) * m:
        raise ValueError("Infeasible first and second moments at this number of sites")

    def witness(mass):
        support = tuple(sorted((j, w) for j, w in mass.items() if w))
        if (
            any(not 0 <= j <= n or w < 0 for j, w in support)
            or sum(w for j, w in support) != 1
            or sum(j * w for j, w in support) != m
            or sum(j * (j - 1) * w for j, w in support) != s
        ):
            raise ArithmeticError("Internal moment mismatch")
        value = sum(w * objective(j) for j, w in support)
        return Witness(value, support)

    a = witness(_left(n, m, s))
    # The upper representation follows from counting failures.
    reflected = _left(n, n - m, n * (n - 1) - 2 * (n - 1) * m + s)
    b = witness({n - j: w for j, w in reflected.items()})
    if direction:
        return (a, b) if direction > 0 else (b, a)

    # When the third differences do not have a common sign, the two
    # interpolating polynomials need not bracket every other count law.
    # Enumerate extreme supports. Zero weights allow a smaller support.
    low = high = a
    for i, j, k in combinations(range(n + 1), 3):
        u = (s + (1 - j - k) * m + j * k) / ((i - j) * (i - k))
        v = (m - k - (i - k) * u) / (j - k)
        if min(u, v, 1 - u - v) < 0:
            continue
        w = witness({i: u, j: v, k: 1 - u - v})
        if w.probability < low.probability:
            low = w
        if w.probability > high.probability:
            high = w
    return low, high


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sites", type=int, default=3)
    parser.add_argument("--p", default="1/2", help="Average probability of latent success")
    parser.add_argument("--both", default="1/4", help="Average joint probability of two latent successes")
    parser.add_argument("--q0", default="1/4", help="Report probability given latent failure")
    parser.add_argument("--q1", default="3/4", help="Report probability given latent success")
    p = parser.parse_args()
    try:
        lo, hi = bounds(p.sites, p.p, p.both, p.q0, p.q1)
    except (ValueError, ZeroDivisionError) as err:
        parser.error(str(err))
    for label, ans in (("Minimum", lo), ("Maximum", hi)):
        print(label, ans.probability, "  count masses", ", ".join(f"P({j})={w}" for j, w in ans.masses))


if __name__ == "__main__":
    main()
