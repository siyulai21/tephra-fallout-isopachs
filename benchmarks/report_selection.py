"""Exact synthetic calculations for a named pattern and a survey-wide count.

Use Python 3.11+ with only its standard library. No field or model inputs.
"""

from fractions import Fraction as F
from math import comb, prod
from typing import NamedTuple


class Law(NamedTuple):
    weight: F
    probabilities: tuple[F, ...]


class Events(NamedTuple):
    conditional: F
    pattern: F
    tail: F


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate(components, k):
    check(components and sum(x.weight for x in components) == 1, "Expected a mixture of unit mass")
    n = len(components[0].probabilities)
    check(type(k) is int and 1 <= k <= n, "Expected 1 through n discrepancies")
    for w, ps in components:
        check(len(ps) == n and w > 0, "Invalid mixture row")
        check(all(type(q) in (int, F) and 0 <= q <= 1 for q in (*ps, w)), "Use exact probabilities")
    return n


def events(components, k):
    """First k disagree given the rest agree, that exact vector, and count at least k."""
    validate(components, k)
    pattern = kept = tail = F(0)
    for w, ps in components:
        other = prod(1 - p for p in ps[k:])
        kept += w * other
        pattern += w * other * prod(ps[:k])
        counts = [w]
        for p in ps:
            counts = [x * (1 - p) + y * p for x, y in zip([*counts, 0], [0, *counts], strict=True)]
        tail += sum(counts[k:])
    check(kept > 0, "Zero probability of agreement in remaining sites")
    return Events(pattern / kept, pattern, tail)


def eight(a=F(1, 25), b=F(4, 25)):
    """One shared shift. The independent control is equivalent for flags to a=b=0."""
    p = F(1, 5)
    return tuple(Law(F(1, 2), (p + a * z,) * 7 + (p - b * z,)) for z in (-1, 1))


def selected_tail(components, k, positive, negatives):
    """Tail given an exact number of negative reports, using fixed reference signs."""
    n = validate(components, k)
    check(len(positive) == n and all(type(z) is bool for z in positive), "Expected reference signs")
    check(type(negatives) is int and 0 <= negatives <= n, "Invalid stratum")
    # Dynamic recursion indexed by discrepancy and negative-report counts.
    numerator = denominator = F(0)
    for w, ps in components:
        masses = {(0, 0): w}
        for sign, p in zip(positive, ps, strict=True):
            updated = {}
            for (d, m), v in masses.items():
                for flip, prob in [(0, 1 - p), (1, p)]:
                    key = (d + flip, m + (sign == bool(flip)))
                    updated[key] = updated.get(key, 0) + v * prob
            masses = updated
        for (d, m), v in masses.items():
            if m == negatives:
                denominator += v
                if d >= k:
                    numerator += v
    check(denominator > 0, "Conditioning stratum has zero probability")
    return numerator / denominator


def grid_law(n, a, h):
    return tuple(Law(F(comb(n, i), 2**n), (a + i * h,) * n) for i in range(n + 1))


def matched(n, k, *, a=F(1, 25), h=None, proper=False):
    """Two exchangeable, positively associated laws agreeing through n-2 (or n-1) sites."""
    check(type(n) is int and type(k) is int and 1 <= k < n, "Use 1 <= k < n")
    if h is None:
        h = F(8, 25 * n)
    check(
        type(a) is F and type(h) is F and 0 < a < a + n * h < F(1, 2),
        "Need distinct rational rates in (0, 1/2)",
    )
    d = n - k
    target = F((2 * n - 1) * d, 2 * (n - 1))
    c = F(n * (n + 1), 2) + (n * a - target) / h
    eps = 1 / (2 * (1 + n + abs(c)))
    base = grid_law(n, a, h)
    changed = []
    for i, (w, ps) in enumerate(base):
        t = 1 if proper else i - c
        u = 1 + (-1) ** (d + n - i) * eps * t
        changed.append(Law(w * u, ps))
    validate(changed, k)
    return base, tuple(changed)


def moment(components, j):
    """Probability that j specified sites disagree with the others unrestricted."""
    return sum(w * prod(ps[:j]) for w, ps in components)


def differences(base, changed, k):
    return Events(*(y - x for x, y in zip(events(base, k), events(changed, k), strict=True)))


def main():
    unit = 10**6
    sign = (True,) * 4 + (False,) * 3 + (True,)
    control = eight(0, 0)
    common = eight()

    def rows():
        yield "independent", control
        yield "first seven share", eight(b=0)
        yield "eighth responds in reverse", common

    print("per million    conditional   exact pattern   tail   tail given four negative")
    for label, law in rows():
        values = (*events(law, 7), selected_tail(law, 7, sign, 4))
        print(label, *(f"{float(x * unit):.6f}" for x in values))
    n, k = 8, 7
    for proper in (False, True):
        base, changed = matched(n, k, proper=proper)
        order = n - 1 if proper else n - 2
        check(all(moment(base, i) == moment(changed, i) for i in range(order + 1)), "Marginal disagreement")
        delta = differences(base, changed, k)
        print(f"match through {order} sites", "conditional, exact pattern and tail changes", *delta)
        check(delta.conditional > 0 and delta.pattern > 0, "Named reversal missing")
        check(delta.tail > 0 if proper else delta.tail < 0, "Count direction")
    print("All comparisons use exact fractions.")


if __name__ == "__main__":
    main()
