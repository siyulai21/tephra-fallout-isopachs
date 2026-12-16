"""A sharp comparison for two Gaussian readings with hidden visits.

Classify two schedules at one visit probability per site, with exact rational
numbers. A positive result requires unequal station-wise matching shifts.
Use --examples to enclose four finite checks of the criterion.
"""

import argparse
from fractions import Fraction as Q


def valid_visit(v, t):
    if not isinstance(v, (int, Q)) or not isinstance(t, (int, Q)):
        raise TypeError("Use exact rational probabilities")
    if not 0 < v < 1 or not max(0, 2 * v - 1) <= t <= v:
        raise ValueError("Check joint and marginal visit probabilities")


def threshold(v, first):
    """Smallest boundary at or above which every strictly later t wins."""
    valid_visit(v, first)
    if first >= v * v:
        return first
    odds = v / (1 - v)
    a = 1 - first / (v * v)
    b = a / (1 - max(0, odds * (odds - 1)) * a)
    return v * v * (1 + b)


def universal(v, first, later):
    """Does a larger joint probability always increase profiled KL?"""
    valid_visit(v, first)
    valid_visit(v, later)
    if later <= first:
        raise ValueError("Supply two increasing joint visit probabilities")
    return later >= threshold(v, first)


def curvature(v, t, x, y):
    """Expected binary curvature in x when the second site matches at y."""
    valid_visit(v, t)
    if not isinstance(x, (int, Q)) or not isinstance(y, (int, Q)):
        raise TypeError("Use exact rational detection probabilities")
    if not 0 < x < 1 or not 0 < y < 1:
        raise ValueError("Use interior detection probabilities")
    u = v * y
    given_report = t / v
    given_blank = (v - t * y) / (1 - u)
    return sum(weight * c / (x * (1 - c * x)) for weight, c in ((u, given_report), (1 - u, given_blank)))


def rational(text):
    try:
        return Q(text)
    except (ZeroDivisionError, ValueError) as error:
        raise argparse.ArgumentTypeError("Expected a fraction or decimal probability") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "probabilities",
        nargs="*",
        type=rational,
        metavar="P",
        help="Marginal v and the two increasing joint chances. Fractions or decimals.",
    )
    parser.add_argument("--examples", action="store_true", help="Check the worked numerical examples")
    args = parser.parse_args()
    if args.examples:
        if args.probabilities:
            parser.error("Choose examples or three probabilities")
        examples()
        return
    if len(args.probabilities) != 3:
        parser.error("Expected v, t1 and t2, for instance 2/3 7/18 1/2")
    v, first, second = args.probabilities
    try:
        better = universal(v, first, second)
    except ValueError as error:
        parser.error(str(error))
    print(f"Visit chance {v} per site. Joint chances {first} and {second}.")
    print("Boundary for higher schedules", threshold(v, first))
    if better:
        print("Greater separation at the higher joint chance for all unequal matching shifts.")
    else:
        print("Either order or an exact tie is possible even with unequal matching shifts.")
    print("This compares search schedules within a fixed two-site design.")


# Exact schedule, truth and rival. The second and third joint
# probabilities straddle or meet the sharp boundary from the left.
CONTROLS = (
    (("2/3", "7/18", "1/2", "14/27"), ("0", "5"), ("1", "5"), False),
    (("2/3", "7/18", "1/2", "14/27"), ("0", "0"), ("-.5", ".5"), True),
    ((".75", ".50625", ".675", ".703125"), ("1.8", "8"), ("2.4", "8"), False),
    ((".25", ".03125", ".093125", ".09375"), ("-1.5", "8"), ("-.9", "8"), False),
)


def enclose(v, t, truth, rival):
    """Upper and lower bounds on the forward KL minimum for one control."""
    from decimal import localcontext, Decimal as D
    from heapq import heappop, heappush
    from functools import lru_cache

    if __package__:
        from . import paired_certificate as proof
    else:
        from pathlib import Path
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import paired_certificate as proof

    valid_visit(v, t)
    check = proof.check
    box = proof.box
    with localcontext(proof.settings(172)):
        v = box(v.numerator) / v.denominator
        t = box(t.numerator) / t.denominator
        normal = proof.gaussian()
        m = tuple(box(x) for x in truth)
        n = tuple(box(x) for x in rival)
        check(len(m) == len(n) == 2, "Two sites required")
        p, s, f = zip(*(normal(x) for x in m), strict=True)

        def blanks(tails):
            a, b = tails
            # Blank on both sites, blank following the first report,
            # blank accompanying the second. The double-report factor cancels.
            return 1 - 2 * v + t + (v - t) * (a + b) + t * a * b, v - t + t * b, v - t + t * a

        a = blanks(s)

        @lru_cache(maxsize=None)
        def evaluate(h):
            y = tuple(u + h for u in n)
            r, u, _ = zip(*(normal(x) for x in y), strict=True)
            b = blanks(u)
            d = tuple(x - w for x, w in zip(m, y, strict=True))
            raw = v * sum(f[i] * g + p[i] * g * g / 2 for i, g in enumerate(d))
            marks = raw + v * sum(x * (z / x).log() for x, z in zip(p, r, strict=True))
            atoms = sum(
                mass * (c / e).log()
                for mass, c, e in zip((a[0], p[0] * a[1], p[1] * a[2]), a, b, strict=True)
            )
            return raw + atoms, marks

        # The conditional loss is monotone outside the separate matching
        # shifts. Check it explicitly at both extremes of the bracket.
        left, right = D(-6), D(6)
        check(all((x - y).largest() < 6 for x, y in zip(m, n, strict=True)), "Check exterior")
        upper = evaluate(D(0))[0].high
        check(min(evaluate(h)[1].low for h in (left, right)) > upper, "Check exterior scores")
        pending = []

        def consider(l, r):
            endpoint = min(evaluate(h)[0].low for h in (l, r))
            width = box(r) - l
            heappush(pending, ((box(endpoint) - width * width / 4).low, l, r))

        consider(left, right)
        while (box(upper) - pending[0][0]).high > D("1e-10"):
            _, l, r = heappop(pending)
            mid = (l + r) / 2
            check(l < mid < r and len(pending) < 10000, "Unresolved comparison")
            upper = min(upper, evaluate(mid)[0].high)
            consider(l, mid)
            consider(mid, r)
        low = pending[0][0]
        check(0 < low <= upper, "Inconsistent enclosure")
        return proof.Box(low, upper)


def display(result):
    from decimal import Decimal as D, ROUND_CEILING, ROUND_FLOOR, localcontext

    with localcontext() as ctx:
        ctx.prec = 40
        unit = D("1e-10")
        return result.low.quantize(unit, ROUND_FLOOR), result.high.quantize(unit, ROUND_CEILING)


def examples():
    from decimal import Decimal as D

    for schedule, m, n, improves in CONTROLS:
        v, t, u, w = map(Q, schedule)
        if threshold(v, t) != w or universal(v, t, u) or not universal(v, t, w):
            raise ArithmeticError("Boundary disagreement")
        a, b, c = (enclose(v, k, m, n) for k in (t, u, w))
        x, y = (a, b) if improves else (b, a)
        if (y - x).low <= D("1e-7") or (c - a).low <= D("1e-7"):
            raise ArithmeticError("Check the actual order")
        print(f"v={v} truth {m} rival {n}")
        for k, result in zip((t, u, w), (a, b, c), strict=True):
            low, high = display(result)
            print(f"   t={k}   [{low:.10f}, {high:.10f}]")
    print("Four comparisons verified. Displayed bounds rounded outwards.")


if __name__ == "__main__":
    main()
