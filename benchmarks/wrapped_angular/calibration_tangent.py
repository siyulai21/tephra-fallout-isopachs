"""Exact-integer and rational audit of exponential-mixture certificates.

Independent of the search grid, numerical optimizer and Decimal interval code.
The endpoints and intermediate slopes are exact fractions bounding real values.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
import re


UNIT = 1 << 320
DISK = Q("12742.014361836948")
ZERO = Q(0)
ONE = Q(1)
SYNTAX = re.compile(r"[+-]?(?:\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\d+/[1-9]\d*)")


def check(ok, detail):
    if not ok:
        raise ArithmeticError(detail)


def read_number(text):
    """Reject numbers that may have already lost precision in deserialization."""
    check(type(text) is str and SYNTAX.fullmatch(text), "Expected exact decimal or ratio string")
    return Q(text)


def floor(n):
    return n.numerator // n.denominator


def arctangent(q, even):
    """Enclose arctan(1/q) by adjacent alternating sums, starting at order zero."""
    check(q > 1 and not even % 2, "Invalid arctangent argument or parity")
    high = sum(Q((-1)**i, (2*i+1)*q**(2*i+1)) for i in range(even+1))
    return high-Q(1, (2*even+3)*q**(2*even+3)), high


def machin():
    a, b = arctangent(5, 74)
    c, d = arctangent(239, 22)
    low = floor((16*a-4*d)*UNIT)
    high = -floor(-(16*b-4*c)*UNIT)
    check(3*UNIT < low < high < 4*UNIT, "Bad Machin enclosure")
    return Q(low, UNIT), Q(high, UNIT)


PI = machin()
C = tuple(v/50000 for v in PI)


@lru_cache(maxsize=32768)
def damp(x):
    """Bound exp(-x) with integer recurrences and directed squaring."""
    check(isinstance(x, Q) and x >= 0, "Expected nonnegative rational exponent")
    if not x:
        return ONE, ONE
    a, b = x.numerator, x.denominator
    k = ((a << 1)//b).bit_length()
    b <<= k
    check(2*a <= b, "Insufficient range reduction")
    small = large = low = high = UNIT
    for i in range(1, 68):
        divisor = i*b
        small, large = small*a//divisor, (large*a+divisor-1)//divisor
        if i % 2:
            low -= large
            if i < 67:
                high -= small
        else:
            low += small
            high += large
    low, high = max(0, low), min(UNIT, high)
    check(low <= high, "Reversed Taylor enclosure")
    for _ in range(k):
        low, high = (low*low)//UNIT, (high*high+UNIT-1)//UNIT
    return Q(low, UNIT), Q(high, UNIT)


@lru_cache(maxsize=8192)
def volume(rate):
    """Return enclosures for F and -F' in the stated units."""
    check(isinstance(rate, Q) and rate >= 0, "Invalid kernel rate")
    if rate == 0:
        return tuple(c*DISK**2/2 for c in C), tuple(c*DISK**3/3 for c in C)
    z = rate*DISK
    low, high = damp(z)

    def positive(constant, weight, power):
        first = max(ZERO, constant-weight*high)
        second = constant-weight*low
        check(first <= second, "Reversed radial integral")
        return C[0]*first/rate**power, C[1]*second/rate**power

    return positive(ONE, 1+z, 2), positive(2, 2+2*z+z*z, 3)


@dataclass(frozen=True)
class Problem:
    radii: tuple
    intervals: tuple
    start: Q
    end: Q

    def __post_init__(self):
        check(ZERO <= self.start < self.end and self.radii and self.radii[0] > 0
              and len(self.radii) == len(self.intervals)
              and self.radii == tuple(sorted(set(self.radii)))
              and all(0 < a <= b for a, b in self.intervals), "Invalid rate support or rings")


def feasible(data, atoms):
    """Check each complete ring, without rounding the input intervals."""
    check(atoms, "No mixture atoms")
    values = [(read_number(b), read_number(m)) for b, m in atoms]
    check(all(data.start <= b <= data.end and m >= 0 for b, m in values),
          "Out of support rate or negative atom")
    for r, (l, u) in zip(data.radii, data.intervals, strict=True):
        evaluations = [(damp(b*r), mass) for b, mass in values]
        check(l <= sum(t[0]*mass for t, mass in evaluations)
              and sum(t[1]*mass for t, mass in evaluations) <= u, "Unconfirmed primal interval")
    return tuple(sum(volume(b)[0][j]*m for b, m in values) for j in (0, 1))


@dataclass(frozen=True)
class Slack:
    bulk: int
    terms: tuple

    def lower_chord(self, a, b):
        """Endpoint lower values of one affine minorant on the whole segment."""
        m = (a+b)/2
        width = m-a
        left, right = ZERO, ZERO
        if self.bulk > 0:
            f, g = volume(m)
            left, right = f[0]+width*g[0], f[0]-width*g[1]
        elif self.bulk < 0:
            left, right = -volume(a)[0][1], -volume(b)[0][1]
        for r, c in self.terms:
            if c < 0:
                left += c*damp(r*a)[1]
                right += c*damp(r*b)[1]
            else:
                low, high = damp(r*m)
                step = width*r
                left += c*(1+step)*low
                right += c*(1-step)*(low if step <= 1 else high)
        return left, right

    def upper_at(self, x):
        """A strictly negative result proves that the witness fails at x."""
        upper = ZERO
        if self.bulk:
            upper = self.bulk*volume(x)[0][int(self.bulk > 0)]
        for r, c in self.terms:
            upper += c*damp(r*x)[int(c > 0)]
        return upper


def certificate(data, direction, strings):
    """Return the exact endpoint objective and the required nonnegative function."""
    check(direction in ("minimum", "maximum", "exclude"), "Wrong dual type")
    coefficients = tuple(map(read_number, strings))
    check(len(coefficients) == len(data.radii), "Wrong coefficient count")
    high = direction == "maximum"
    objective = sum(c*ends[int((c >= 0) == high)] for c, ends in
                    zip(coefficients, data.intervals, strict=True))
    start = data.radii[0] if direction == "exclude" else ZERO
    bulk = {"minimum": 1, "maximum": -1, "exclude": 0}[direction]
    terms = tuple((r-start, c if high else -c)
                  for r, c in zip(data.radii, coefficients, strict=True) if c)
    return objective, Slack(bulk, terms)


class Cover:
    """Require exact adjacency, without relying on a total-length check."""

    def __init__(self, start):
        self.cursor = start
        self.receipt = sha256()
        self.leaves = 0
        self.minimum = None

    def add(self, a, b, low):
        check(self.cursor == a < b and low >= 0, "Gap, overlap or negative slack")
        self.minimum = low if not self.leaves else min(self.minimum, low)
        self.receipt.update(f"{a},{b}\n".encode("ascii"))
        self.leaves += 1
        self.cursor = b

    def result(self):
        minimum = None if self.minimum is None else floor(self.minimum*UNIT)
        return dict(leaves=self.leaves, leaves_sha256=self.receipt.hexdigest(), min_grid_units=minimum)


def prove(data, slack, *, cap=100000, limit=80):
    stack = [(data.start, data.end, 0)]
    visited = depth = 0
    cover = Cover(data.start)

    def end(status, **reason):
        return dict(status=status, segments=visited, depth=depth, **cover.result(), **reason)

    while stack:
        a, b, level = stack.pop()
        if visited >= cap:
            return end("budget", left=str(a), right=str(b))
        depth = max(depth, level)
        visited += 1
        low = min(slack.lower_chord(a, b))
        if low >= 0:
            cover.add(a, b, low)
            continue
        m = (a+b)/2
        for x in (a, b, m):
            if slack.upper_at(x) < 0:
                return end("negative", left=str(a), right=str(b), point=str(x))
        if level >= limit:
            return end("depth", left=str(a), right=str(b))
        stack.extend(((m, b, level+1), (a, m, level+1)))
    check(cover.cursor == data.end, "Uncovered end")
    return end("verified")
