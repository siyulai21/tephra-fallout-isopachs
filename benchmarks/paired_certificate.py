"""Check a covering argument for the two synthetic visit layouts with Decimal.

The faster calculation proposes shifts and subdivisions. This check ignores
its scores, slope bounds and claimed errors. It uses unnormalized densities,
a separate Gaussian integral and intervals enlarged at each operation.
"""

from decimal import (
    Context,
    Decimal as D,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    ROUND_HALF_EVEN,
    Underflow,
    localcontext,
)
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import sys
from typing import NamedTuple

if __package__:
    from . import paired_visits as search
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import paired_visits as search


def check(ok, reason):
    if not ok:
        raise ArithmeticError(reason)


def down(x):
    # At zero widen by a small *normal* quantity. The immediate
    # neighbors of zero would themselves be subnormal.
    return x.next_minus() if x else D("-1e-250")


def up(x):
    return x.next_plus() if x else D("1e-250")


class Box(NamedTuple):
    low: D
    high: D

    def __add__(self, b):
        b = box(b)
        return Box(down(self.low + b.low), up(self.high + b.high))

    __radd__ = __add__

    def __neg__(self):
        return Box(self.high.copy_negate(), self.low.copy_negate())

    def __sub__(self, b):
        return self + (-box(b))

    def __rsub__(self, b):
        return (-self) + b

    def __mul__(self, b):
        b = box(b)
        values = (self.low * b.low, self.low * b.high, self.high * b.low, self.high * b.high)
        return Box(down(min(values)), up(max(values)))

    __rmul__ = __mul__

    def __truediv__(self, b):
        b = box(b)
        check(b.low > 0, "Positive divisor required")
        return self * Box((D(1) / b.high).next_minus(), (D(1) / b.low).next_plus())

    def log(self):
        check(self.low > 0, "Positive argument required")
        return Box(down(self.low.ln()), up(self.high.ln()))

    def root(self):
        check(self.low > 0, "Positive radicand required")
        return Box(self.low.sqrt().next_minus(), self.high.sqrt().next_plus())

    def exp(self):
        return Box(self.low.exp().next_minus(), self.high.exp().next_plus())

    def largest(self):
        return max(self.low.copy_abs(), self.high.copy_abs())


def box(z):
    if isinstance(z, Box):
        return z
    # Proposed floats name exact decimal cuts via their shortest text.
    d = D(str(z)) if type(z) is float else D(z)
    check(d.is_finite(), "Finite subdivision required")
    return Box(d, d)


def atan_unit(q):
    # Alternating arctangent with exact partial sums.
    def term(j):
        return Fraction((-1) ** j, (2 * j + 1) * q ** (2 * j + 1))

    n = 120
    low = sum(term(j) for j in range(n))
    high = low + term(n)
    return Box((box(low.numerator) / low.denominator).low, (box(high.numerator) / high.denominator).high)


def gaussian():
    # Machin identity. Keep the cache local to this precision.
    unit = box(1) / (32 * atan_unit(5) - 8 * atan_unit(239)).root()

    @lru_cache(maxsize=None)
    def point(z):
        # Alternating integrated exponential series. The largest
        # intermediate terms can greatly exceed the final integral.
        check(z.copy_abs() <= 16, "Gaussian evaluation out of range")
        if not z:
            return box(".5"), box(".5"), unit
        u = box(z.copy_abs())
        square = u * u
        add = u
        acc = add
        for k in range(1, 1400):
            add = -add * square * (2 * k - 1) / (2 * k * (2 * k + 1))
            if square.high < 2 * k and add.largest() < D("1e-115"):
                # All later ratios are less than one. Enclose the
                # full remainder using the first omitted magnitude.
                error = add.largest()
                half = box(".5")
                integral = unit * (acc + Box(error.copy_negate(), error))
                large, small = half + integral, half - integral
                check(small.low > 0 and large.high < 1, "Insufficient normal precision")
                density = unit * (-square / 2).exp()
                return (large, small, density) if z > 0 else (small, large, density)
            acc = acc + add
        raise ArithmeticError("Normal integral failed")

    def normal(z):
        if z.low == z.high:
            return point(z.low)
        a, b = point(z.low), point(z.high)
        return Box(a[0].low, b[0].high), Box(b[1].low, a[1].high), unit * (-z * z / 2).exp()

    return normal


def cut(value):
    """Only scalar coordinates name exact decimal ends of the proposed intervals."""
    check(type(value) in (int, float, D), "Expected a scalar cut")
    x = box(value)
    check(x.low.copy_abs() <= 25 and x.low.as_tuple().exponent >= -80, "Outside the range of the design")
    return x


def check_cases(*, extreme=False):
    normal = gaussian()
    half = box(".5")
    truth = (box(-9), box(9)) if extreme else (half, -half)
    above, below, f = zip(*(normal(x) for x in truth), strict=True)
    rivals = {"A": (box("2.5"), box("-2.5")), "B": (box("-1.5"), box("1.5"))}

    if extreme:
        rivals = {"X": (box(0), box(0))}

    def channel(under, t):
        a, b = under
        single = half - t
        return (t + single * (a + b) + t * a * b, single + t * b, single + t * a)

    @lru_cache(maxsize=None)
    def evaluate(label, h, t):
        # For a nonempty report S the density is a product of ordinary
        # Gaussian densities multiplied by the visit and blank factor.
        # The double-report factor t is identical under the two models.
        y = tuple(q + h for q in rivals[label])
        delta = tuple(x - j for x, j in zip(truth, y, strict=True))
        r, q, _ = zip(*(normal(x) for x in y), strict=True)
        readings = sum((f[i] * d + above[i] * d * d / 2) * half for i, d in enumerate(delta))
        conditional = readings + sum(half * s * (p / s).log() for s, p in zip(above, r, strict=True))
        a = channel(below, t)
        b = channel(q, t)
        logs = tuple((p / z).log() for p, z in zip(a, b, strict=True))
        zero = a[0]
        first = a[1] * above[0]
        second = a[2] * above[1]
        product = above[0] * above[1]
        value = readings + zero * logs[0] + first * logs[1] + second * logs[2]
        slope = (
            product * (logs[0] - logs[1] - logs[2] - 1)
            - zero * r[0] * r[1] / b[0]
            + first * r[1] / b[1]
            + second * r[0] / b[2]
        )
        return value, slope, conditional

    return evaluate


def settings(precision):
    check(type(precision) is int and 150 <= precision <= 300, "Use 150 to 300 decimal digits")
    ctx = Context(
        prec=precision,
        rounding=ROUND_HALF_EVEN,
        Emin=-999999,
        Emax=999999,
        clamp=0,
        traps=[DivisionByZero, InvalidOperation, Overflow, Underflow],
    )
    return ctx


def verify_rectangles(rectangles, precision=172):
    """Verify full coverage and opposite signs, then strict decrease locally."""
    with localcontext(settings(precision)):
        solve = check_cases()
        intervals = {
            "A>B": (D(0), D(".46")),
            "B>A": (D(".461"), D(".5")),
            "A": (D(".46"), D(".461")),
            "B": (D(".46"), D(".461")),
            "left": (D(".460068"), D(".460068")),
            "right": (D(".460069"), D(".460069")),
        }
        counts = {v: 0 for v in intervals}
        coverage = {k: a for k, (a, _) in intervals.items()}
        margin = D("1e-7")
        cuts = 0
        for name, t0, t1, witness, _, leaves in rectangles:
            l, r = map(cut, (t0, t1))
            check(type(name) is str and name in intervals, "Unrecognized piece")
            check(coverage[name] == l.low <= r.high <= intervals[name][1], "Check schedule coverage")
            if name in ("A", "B", "left", "right"):
                check(
                    not counts[name] and r.high == intervals[name][1], "Compare the full specified interval"
                )
            else:
                check(l.low < r.high, "Nonempty interval required")
            counts[name] += 1
            coverage[name] = r.high
            middle = (l + r) / 2
            radius = ((r - l) / 2).high
            # For A>B exclude A below a feasible value for B, and vice versa.
            if name in ("left", "A>B"):
                target, reference = "A", "B"
            elif name in ("right", "B>A"):
                target, reference = "B", "A"
            else:
                target = reference = name
            witness = cut(witness)
            high = max(solve(reference, witness, t)[0].high for t in (l, r))
            # No numerical thresholds supplied by the proposer are trusted.
            high = (box(high) + margin).high
            for h in (-13, 13):
                check(solve(target, box(h), middle)[2].low > high, "Unresolved exterior")
            boundary = D(-13)
            for a, b, why, _ in leaves:
                check(type(why) is str, "Unrecognized bound")
                a, b = cut(a), cut(b)
                check(boundary == a.low < b.low <= 13, "Check shift coverage")
                boundary = b.low
                cuts += 1
                if why == "value":
                    lows = []
                    for h in (a, b):
                        y, z, _ = solve(target, h, middle)
                        # A tangent in t at each fixed h.
                        lows.append((y - box(z.largest()) * radius).low)
                    width = b - a
                    bound = box(min(lows)) - width * width / 4
                    check(bound.low > high, "Check chord inequality")
                elif name == "A" and why == "upper":
                    z = solve("A", Box(a.low, b.high), r)[1]
                    check(z.high < 2, "Upper slope inequality")
                elif name == "B" and why == "lower":
                    z = solve("B", Box(a.low, b.high), l)[1]
                    check(z.low > 3, "Lower slope inequality")
                else:
                    raise ArithmeticError("Unrecognized bound")
            check(boundary == 13, "Missing shift interval")
        for k, (_, b) in intervals.items():
            check(counts[k] and coverage[k] == b, "Incomplete schedule comparison")
        return sum(counts.values()), cuts


def verify_split(precision=172):
    """A separate example admits two distant optima for a common t.

    Enclose values directly on fixed ranges of h and t. A chord in h
    and a tangent in t cover each whole cell, including its boundary.
    No station-by-station matching bracket or numerical root is needed.
    """
    with localcontext(settings(precision)):
        solve = check_cases(extreme=True)
        early, late = box("1.34e-10"), box("1.40e-10")
        span = D("15.75")
        tiny = box(0)
        last = box("4e-10")

        def score(h, t):
            return solve("X", box(h), t)

        def upper(h, l, r):
            return max(score(h, t)[0].high for t in (l, r))

        # F(h,t) cannot be this small beyond the two outer endpoints.
        for h in (-span, span):
            check(score(h, early)[2].low > D("11.01"), "Check extreme tails")

        def exclude(l, r, start, end, level):
            middle = (l + r) / 2
            radius = ((r - l) / 2).high

            @lru_cache(None)
            def lower(h):
                value, slope, _ = score(h, middle)
                return (value - box(slope.largest()) * radius).low

            stack = [(D(start), D(end))]
            leaves = 0
            while stack:
                a, b = stack.pop()
                length = box(b) - a
                if (box(min(lower(a), lower(b))) - length * length / 4).low > level:
                    leaves += 1
                    continue
                mid = (a + b) / 2
                check(
                    a < mid < b and b - a > D("1e-10") and leaves < 10000, "Unresolved minimum in split test"
                )
                stack.extend(((a, mid), (mid, b)))
            return leaves

        low = "4.39584"
        check(upper(low, tiny, last) < D("11.01"), "Check low region")
        barrier = exclude(tiny, last, "5.5", "7", D("11.01"))
        # At the earlier t no high optimum. At the later t no low optimum.
        a = exclude(early, early, "7", span, upper(low, early, early))
        b = exclude(late, late, -span, "5.5", upper("9", late, late))
        # Independent check that profiling can destroy convexity in t.
        check(upper("9", last, last) < D("10.48"), "Check high region")
        mid = box("1e-10")
        c = exclude(mid, mid, -span, span, D("10.90"))
        return barrier, a, b, c


def proposed():
    yield from search.cover()
    a, b = (search.Trial(*means) for means in search.LAYOUTS.values())
    for tag, t, larger, smaller in (("left", 0.460068, a, b), ("right", 0.460069, b, a)):
        fit = search.profile(smaller, t)
        level = fit.score.total + 1.0e-7
        leaves = search.shift_intervals(larger, t, t, level)
        yield tag, t, t, fit.h, level, leaves


def main():
    n, k = verify_rectangles(proposed())
    print(f"Verified {n} schedule comparisons and {k} intervals of rival shifts.")
    print("One crossing, with 0.460068 < Pr(both visits) < 0.460069.")
    k = sum(verify_split())
    print(f"Separate two-minimum example verified across {k} intervals of shifts.")


if __name__ == "__main__":
    main()
