"""Enumerate two attempts per site pair. See docs/methods/repeat-visits.md.

Run with python -IS benchmarks/repeat_visits.py. All probabilities in the
examples are exact. Only the expected log likelihood ratios use floats.
"""

from collections import Counter
from fractions import Fraction as Q
from math import fsum, inf, log

HALF = Q(1, 2)
RETRY = (1, 0)  # chance of a second attempt after a miss, then after a hit
PLANNED = (HALF, HALF)


def depths(hit, thick):
    """Masses of a miss, a thin bed and a thick bed. Thick is conditional on a hit."""
    return (1 - hit, hit * (1 - thick), hit * thick)


def archives(pair, rule):
    """Return the three laws for one labelled pair and its expected attempt count."""
    first, second = pair
    history, tagged, last = Counter(), Counter(), Counter()
    attempts = 1
    for i, mass in enumerate(first):
        visit = rule[int(i > 0)]
        attempts += mass * visit
        # None is a skipped second attempt. Zero is an attempted miss.
        history[i, None] += mass * (1 - visit)
        for j, chance in enumerate(second):
            history[i, j] += mass * visit * chance
    for (i, j), mass in history.items():
        tagged[i, j or 0] += mass
        last[j or i] += mass  # a later miss does not erase a previous hit
    return (history, tagged, last), attempts


def divergence(truth, rival):
    """KL of two discrete laws in nats, including empty records."""
    if any(p and not rival.get(key) for key, p in truth.items()):
        return inf
    return fsum(p * log(p / rival[key]) for key, p in truth.items() if p)


def score(roster, rule):
    """Sum across independent pairs, keeping the same rule under both fields."""
    costs = [0, 0]
    scores = [0.0, 0.0, 0.0]
    for truth, rival in roster:
        t, nt = archives(truth, rule)
        u, nu = archives(rival, rule)
        costs[0] += nt
        costs[1] += nu
        for i, (p, q) in enumerate(zip(t, u, strict=True)):
            scores[i] += divergence(p, q)
    return tuple(costs), tuple(scores)


def examples():
    """Same reference survey, two rivals chosen to match one final archive each."""
    truth = (depths(HALF, Q(1, 4)), depths(HALF, Q(3, 4)))
    for name, second_hits, thick in (
        ("A", (Q(7, 12), Q(3, 8)), Q(5, 12)),
        ("B", (Q(3, 4), Q(1, 8)), Q(9, 20)),
    ):
        yield name, [
            (truth, (depths(p, thick), depths(q, thick)))
            for p, q in zip((Q(2, 5), Q(3, 5)), second_hits, strict=True)
        ]


if __name__ == "__main__":
    print("Rival  Rule      Attempts T,U    Full (nat)    Tagged (nat)    Last (nat)")
    for name, roster in examples():
        for label, rule in (("retry", RETRY), ("planned", PLANNED)):
            (t, u), (full, tagged, last) = score(roster, rule)
            print(f"{name:<7}{label:<10}{t},{u}        {full:12.9f}   {tagged:12.9f}  {last:12.9f}")
