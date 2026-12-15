"""Area of a superlevel set on a periodic, piecewise bilinear polar grid.

Use rational or finite binary heights. Supply the threshold in those same
coordinates. The interpolation is linear in radius and angle, and the
area element is r dr dtheta. No fit, files or dependencies are required.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from math import isfinite


def _value(x):
    if type(x) in (int, Q) or (type(x) is float and isfinite(x)):
        return x
    raise ValueError("Expected a finite float, integer or Fraction")


def _vector(values):
    if not isinstance(values, Sequence) or isinstance(values, (bytes, bytearray, str, memoryview)):
        raise ValueError("Expected a sequence of numbers")
    return tuple(_value(x) for x in values)


def _precision(bits):
    if type(bits) is not int or bits < 1:
        raise ValueError("Specify a positive integer precision in bits")


def _dyadic(exponent):
    return Q(1 << exponent) if exponent >= 0 else Q(1, 1 << -exponent)


def _order(x):
    """floor(log2(x)) for positive rationals, without converting to float."""
    p = x.numerator.bit_length() - x.denominator.bit_length()
    return p - (x < _dyadic(p))


def _twice_atanh(z, bits):
    """Enclose 2 atanh(z) in integer multiples of 2**(-bits) for 0 <= z <= 1/3."""
    if z == 0:
        return 0, 0
    if not 0 < z <= Q(1, 3):
        raise ValueError("Logarithm reduction failed")
    unit = 1 << bits
    a = z.numerator * unit
    b = z.denominator
    f = a // b
    g = (a + b - 1) // b
    f2 = f * f >> bits
    g2 = (g * g + unit - 1) >> bits
    low = high = 0
    for j in range((bits + 2) // 3):
        d = 2 * j + 1
        low += f // d
        high += (g + d - 1) // d
        f = f * f2 >> bits
        g = (g * g2 + unit - 1) >> bits
    # One unit covers the remaining positive terms (z <= 1/3).
    return 2 * low, 2 * high + 1


@lru_cache(maxsize=64)
def _ln2(bits):
    return _twice_atanh(Q(1, 3), bits)


def _log(x, tolerance):
    """Enclose log(x) with outward rounding, including the scale reduction."""
    if x <= 0 or tolerance <= 0:
        raise ValueError("Need a positive argument and tolerance")
    if x < 1:
        a, b = _log(1 / x, tolerance)
        return -b, -a
    k = _order(x)
    power = _dyadic(k)
    z = (x - power) / (x + power)
    # The initial working precision is a guess only. Check the interval.
    need = max(1, k.bit_length() - _order(tolerance))
    bits = need + need.bit_length() + 5
    while True:
        a, b = _twice_atanh(z, bits)
        c, d = _ln2(bits)
        lo, hi = Q(a + k * c, 1 << bits), Q(b + k * d, 1 << bits)
        if hi - lo <= tolerance:
            return lo, hi
        bits += max(8, bits // 4)


def _mixed(r, s, f, g, bits):
    """Integral of 2 radius * f/(f+g) across a mixed strip.

    f,g are nonnegative endpoint pairs on (r,s). Each is positive
    somewhere, and neither changes sign in the strip.
    """
    p, q = f
    a, b = p + g[0], q + g[1]
    whole = s * s - r * r
    if a == 0 or b == 0:
        # Both edges hit zero together. Cancel the common linear factor.
        value = whole * (q / b if a == 0 else p / a)
        return value, value
    dr = s - r
    # Polynomial coefficients in normalized radial distance, before 2 dr.
    A, B, C = r * p, r * (q - p) + dr * p, dr * (q - p)
    integral = A + B / 2 + C / 3
    delta = b - a
    if delta == 0:
        value = 2 * dr * integral / a
        return value, value
    # Divide A+Bx+Cx^2 by a+delta*x. The integrated remainder is w log(b/a).
    u = C / delta
    v = (B - u * a) / delta
    w = (A - v * a) / delta
    core = 2 * dr * (u / 2 + v)
    if w == 0:
        return core, core
    # The integral of the numerator divided by the largest denominator
    # is a positive lower bound even when cancellation is severe.
    floor = integral / max(a, b)
    goal = floor / (abs(w) * (1 << (bits + 4)))
    l, h = _log(b / a, goal)
    scaled = 2 * dr * w
    x, y = core + scaled * l, core + scaled * h
    return max(2 * dr * floor, min(x, y)), min(whole, max(x, y))


def _pieces(r, s, z, bits):
    """Split a threshold-crossing cell at each radial edge root."""
    a, b, c, d = z
    cuts = {Q(0), Q(1)}
    for i, j in ((a, c), (b, d)):
        if i * j < 0:
            cuts.add(i / (i - j))
    knots = sorted(cuts)
    for p, q in zip(knots, knots[1:]):
        x, y = r + (s - r) * p, r + (s - r) * q
        f = (a + (c - a) * p, a + (c - a) * q)
        g = (b + (d - b) * p, b + (d - b) * q)
        if min(*f, *g) >= 0:
            yield y * y - x * x, y * y - x * x
        elif max(*f, *g) > 0:
            if min(f) < 0:
                f, g = g, f
            yield _mixed(x, y, f, (-g[0], -g[1]), bits)


def _sum_piece(lo, hi, u, v, bits):
    if not 0 < u <= v:
        raise ArithmeticError("Positive strip expected")
    # Prevent a long sum of unrelated large denominators. Small rational
    # cases can still return exact answers, including threshold ties.
    if u != v or max(lo.denominator.bit_length(), hi.denominator.bit_length()) > 4096:
        step = _dyadic(_order(u) - bits - 5)
        u, v = (u // step) * step, -((-v) // step) * step
    return lo + u, hi + v


@dataclass(frozen=True)
class Area:
    """Bounds on area divided by pi, with the exact contribution from ties."""

    lower: Q
    upper: Q
    plateau: Q

    def __post_init__(self):
        if any(type(x) not in (int, Q) for x in (self.lower, self.upper, self.plateau)):
            raise ValueError("Area endpoints must be rational")
        if not 0 <= self.plateau <= self.lower <= self.upper or (self.lower == 0 and self.upper):
            raise ValueError("Invalid area bounds")

    @property
    def positive(self):
        return self.lower > 0


def area_over_pi(radii, rows, level, *, bits=60):
    """Area for height >= level. Return width <= 2**(-bits) times lower.

    Row i is at radius i's knot. Each row lists one value per equally
    spaced angle, omitting the repeated endpoint. Radius zero is a point.
    Scalars can be integers, Fractions, or exact values of finite floats.
    """
    _precision(bits)
    _value(level)
    r, z = _grid(radii, rows)
    return _area(r, z, level, bits)


def _grid(radii, rows):
    radii = _vector(radii)
    if len(radii) < 2 or radii[0] != 0 or any(a >= b for a, b in zip(radii, radii[1:])):
        raise ValueError("Need strictly increasing radii from zero")
    if not isinstance(rows, Sequence) or len(rows) != len(radii):
        raise ValueError("Need one row at every radius")
    grid = tuple(_vector(row) for row in rows)
    n = len(grid[0])
    if not n or any(len(row) != n for row in grid) or len(set(grid[0])) != 1:
        raise ValueError("Require a nonempty rectangle and constant central row")

    return radii, grid


def _area(radii, grid, level, bits):
    n = len(grid[0])
    lo = hi = tied = Q(0)
    cut = Q(level)
    for i in range(1, len(grid)):
        left, right = grid[i - 1], grid[i]
        r, s = Q(radii[i - 1]), Q(radii[i])
        full = equal = 0
        for j in range(n):
            # Pair j-1 with j, including the last-to-first seam at j=0.
            cells = left[j - 1], left[j], right[j - 1], right[j]
            low = min(cells)
            if low >= level:
                full += 1
                if low == level and max(cells) == level:
                    equal += 1
            elif max(cells) > level:
                z = tuple(Q(x) - cut for x in cells)
                for u, v in _pieces(r, s, z, bits):
                    lo, hi = _sum_piece(lo, hi, u, v, bits)
        band = s * s - r * r
        both = full * band
        lo += both
        hi += both
        tied += equal * band
    hi = min(hi, n * Q(radii[-1]) ** 2)
    if not 0 <= hi - lo <= lo / (1 << bits):
        raise ArithmeticError("Area enclosure failed its precision target")
    return Area(lo / n, hi / n, tied / n)


def _atan_unit(divisor, goal):
    """Enclose atan(1/divisor) by bracketing partial sums."""
    power = total = Q(1, divisor)
    degree = 1
    while True:
        power /= -divisor * divisor
        degree += 2
        change = power / degree
        if abs(change) <= goal:
            return min(total, total + change), max(total, total + change)
        total += change


@lru_cache(maxsize=16)
def _pi(bits):
    goal = Q(1, 1 << (bits + 5))
    a, b = _atan_unit(5, goal)
    c, d = _atan_unit(239, goal)
    return 16 * a - 4 * d, 16 * b - 4 * c


def area_bounds(result, *, pi_bits=80):
    """Return outward area endpoints in squared radius units.

    The input area is in multiples of pi, as returned by area_over_pi.
    pi_bits controls the absolute width of the enclosure for pi alone.
    """
    _precision(pi_bits)
    if not isinstance(result, Area):
        raise ValueError("Expected an area enclosure")
    lo, hi = _pi(pi_bits)
    return lo * result.lower, hi * result.upper


def log10_bounds(value, *, bits=80):
    """Absolute width at most 2**(-bits). Exact on powers of ten."""
    _precision(bits)
    x = Q(_value(value))
    if x <= 0:
        raise ValueError("Log threshold must be positive")
    if x < 1:
        a, b = log10_bounds(1 / x, bits=bits)
        return -b, -a
    if x.denominator == 1:
        n = x.numerator
        k = 0
        while n % 10 == 0:
            n //= 10
            k += 1
        if n == 1:
            return Q(k), Q(k)
    # For x>=1, both logarithms are nonnegative.
    scale = 1 << (bits + _order(x).bit_length() + 4)
    tol = Q(1, scale)
    a, b = _log(x, tol)
    c, d = _log(Q(10), tol)
    if c <= 0:
        raise ArithmeticError("Cannot bound the base logarithm away from zero")
    lo, hi = a / d, b / c
    if hi - lo > Q(1, 1 << bits):
        raise ArithmeticError("Logarithm precision target missed")
    return lo, hi


def area_at_thickness(radii, rows, thickness, *, bits=60, refinements=6):
    """Area divided by pi on log10 knots at a positive unlogged thickness.

    A non-power of ten has irrational log10 for rational thickness.
    It cannot coincide with a flat cell of the supplied rational grid.
    Use two monotone evaluations. Raise on exhausting the precision budget.
    """
    _precision(bits)
    if type(refinements) is not int or refinements < 0:
        raise ValueError("Specify a nonnegative number of refinements")
    r, z = _grid(radii, rows)
    precision = bits + 16
    for _ in range(refinements + 1):
        a, b = log10_bounds(thickness, bits=precision)
        if a == b:
            return _area(r, z, a, bits)
        lo = _area(r, z, b, bits + 3).lower
        hi = _area(r, z, a, bits + 3).upper
        if hi - lo <= lo / (1 << bits):
            return Area(lo, hi, Q(0))
        precision *= 2
    raise ArithmeticError("Cannot separate the threshold at the requested precision")


def relative_gap(fine, coarse, limit=Q(1, 20)):
    """Compare |fine - coarse| / fine <= limit on the enclosed values.

    A float limit uses its exact binary value. Use Fraction(1, 20) for 5%.
    Intervals alone may never resolve equality. Zero fine area is undefined.
    """
    if not isinstance(fine, Area) or not isinstance(coarse, Area):
        raise ValueError("Expected area enclosures")
    limit = Q(_value(limit))
    if limit < 0:
        raise ValueError("Negative tolerance")
    if not fine.positive:
        return "undefined"
    below, above = 1 - limit, 1 + limit
    if coarse.upper < below * fine.lower or coarse.lower > above * fine.upper:
        return "exceeds"
    if coarse.lower >= below * fine.upper and coarse.upper <= above * fine.lower:
        return "within"
    return "unresolved"


def absolute_gap(fine, coarse, limit=1, *, pi_bits=80):
    """Compare |fine - coarse| <= limit in squared radius units, including pi."""
    _precision(pi_bits)
    if not isinstance(fine, Area) or not isinstance(coarse, Area):
        raise ValueError("Expected area enclosures")
    limit = Q(_value(limit))
    if limit < 0:
        raise ValueError("Negative tolerance")
    low, high = _pi(pi_bits)
    smallest = max(0, fine.lower - coarse.upper, coarse.lower - fine.upper)
    largest = max(fine.upper - coarse.lower, coarse.upper - fine.lower)
    if low * smallest > limit:
        return "exceeds"
    if high * largest <= limit:
        return "within"
    return "unresolved"


def _tent_series(e, terms):
    """Independent control for e + (1-e) log(1-e), with 0 < e < 1."""
    if not 0 < e < 1 or terms < 2:
        raise ValueError("Need 0 < e < 1 and at least the quadratic term")
    small = sum(e**j / (j * (j - 1)) for j in range(2, terms + 1))
    tail = e ** (terms + 1) / (terms * (terms + 1) * (1 - e))
    return small, small + tail


def demonstration():
    """An artificial peak over the angular seam and a flat level."""
    radii = (0, 1, 2, 3, 4)
    z = [(k,) + (0,) * 7 for k in (0, Q(1, 2), 1, Q(1, 2), 0)]
    e = Q(1, 32)
    a, b = _tent_series(e, 30)
    # All four Gauss-Legendre nodes on [0,1] lie strictly between e and 1-e.
    # (3 + 2 sqrt(6/5)) / 7 < (1-2e)^2 by squaring positive quantities.
    y = 7 * (1 - 2 * e) ** 2 - 3
    if y <= 0 or y**2 <= Q(24, 5):
        raise ArithmeticError("Node check failed")
    for scale, expected in ((1, "within"), (20, "exceeds")):
        result = []
        for stride in (1, 2):
            r = [scale * x for x in radii[::stride]]
            rows = [row[::stride] for row in z[::stride]]
            area = area_over_pi(r, rows, 1 - e)
            factor = 4 * scale**2 * stride
            if not (0 < area.lower <= factor * a <= factor * b <= area.upper):
                raise ArithmeticError("Disagreement with the independent series")
            result.append(area)
        fine, coarse = result
        absolute, relative = absolute_gap(*result), relative_gap(*result)
        if (absolute, relative) != (expected, "exceeds"):
            raise ArithmeticError("Gap decision failed")
        print(
            f"Scale {scale}. Four angular nodes miss both patches. "
            f"Areas {float(area_bounds(fine)[0]):.9g} and {float(area_bounds(coarse)[0]):.9g}."
        )
        print(f"Absolute {absolute} 1 square unit. Relative {relative} 5%.")
    # An exact grid height, just above the mathematical log10(2).
    h = float.fromhex("0x1.34413509f79ffp-2")
    flat = [[h], [h]]
    tie = area_over_pi((0, 1), flat, h)
    true = area_at_thickness((0, 1), flat, 2)
    if (tie, true) != (Area(1, 1, 1), Area(1, 1, 0)):
        raise ArithmeticError("Threshold distinction failed")
    print("Flat grid. Tied area divided by pi changes from 1 to 0. Total remains 1.")


if __name__ == "__main__":
    demonstration()
