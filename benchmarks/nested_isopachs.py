"""How much map agreement does an entire thickness–area curve guarantee?

Independent synthetic polar checks. Use exact rational arithmetic on
piecewise-linear angular profiles and their midpoint refinements.
Run with python -IS benchmarks/nested_isopachs.py, without any input files.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q


def _number(value):
    if type(value) not in (int, Q):
        raise ValueError("Use an integer or a Fraction")
    return Q(value)


@dataclass(frozen=True)
class Pair:
    """Area fractions in a common mask, before normalization by the union."""

    first: Q
    second: Q
    both: Q

    def __post_init__(self):
        a, b, c = map(_number, (self.first, self.second, self.both))
        if not max(0, a + b - 1) <= c <= min(a, b) or max(a, b) > 1:
            raise ValueError("Incompatible area fractions")

    @property
    def overlap(self):
        union = self.first + self.second - self.both
        if not union:
            raise ValueError("Empty union")
        return Q(self.both, union)

    def complements(self):
        return Pair(1 - self.first, 1 - self.second, 1 - self.first - self.second + self.both)


def edges(knots, midpoints):
    """One (start, inserted, end, weight) per coarse edge. Include the seam."""
    a = tuple(map(_number, knots))
    m = tuple(map(_number, midpoints))
    if not a or len(a) != len(m):
        raise ValueError("Supply one midpoint per edge of a nonempty cycle")
    return tuple((u, v, w, Q(1)) for u, v, w in zip(a, m, a[1:] + a[:1], strict=True))


def _weights(parts):
    segments = tuple(tuple(map(_number, part)) for part in parts)
    if not segments or any(len(row) != 4 or row[3] <= 0 for row in segments):
        raise ValueError("Need start, midpoint, end and positive edge multiplicity")
    return segments, sum(row[3] for row in segments)


def same_distribution(parts):
    """Compare the entire angular laws, including atoms at flat heights.

    Each nonconstant ramp contributes uniform density, recorded by its
    jumps at the two endpoints. For atoms use a separate mass ledger.
    """
    jumps = defaultdict(Q)
    atoms = defaultdict(Q)

    def add(a, b, weight):
        if a == b:
            atoms[a] += weight
        else:
            u, v = sorted((a, b))
            jumps[u] += weight / (v - u)
            jumps[v] -= weight / (v - u)

    for a, m, b, w in _weights(parts)[0]:
        add(a, b, w)
        add(a, m, -w / 2)
        add(m, b, -w / 2)
    return not any(jumps.values()) and not any(atoms.values())


def _above(left, right, cut, inclusive):
    if left == right:
        hit = left > cut or (inclusive and left == cut)
        return Q(0), Q(int(hit))
    cross = max(Q(0), min(Q(1), (cut - left) / (right - left)))
    return (cross, Q(1)) if left < right else (Q(0), cross)


def angular(parts, cut=0, *, inclusive=True):
    """Exact angular fractions by clipping both ramps on each half-edge."""
    cut = _number(cut)
    if type(inclusive) is not bool:
        raise ValueError("Specify a boolean equality convention")
    pieces, total = _weights(parts)
    first = second = both = Q(0)
    for a, m, b, w in pieces:
        c = (a + b) / 2
        for x in (a, b):
            l, r = _above(x, c, cut, inclusive)
            u, v = _above(x, m, cut, inclusive)
            first += w * (r - l)
            second += w * (v - u)
            both += w * max(Q(0), min(r, v) - max(l, u))
    return Pair(first / (2 * total), second / (2 * total), both / (2 * total))


def three_bearings():
    return edges([0, 0, -1], [-1, 0, 0])


def disk(parts, d, c):
    """Clip the pair H = 4 + d*c + r*(g-d) at 4 on the unit disk.

    For each half-edge integrate the squared crossing radius. The
    pointwise minimum is affine there, since one endpoint is shared.
    """
    d, c = _number(d), _number(c)
    if d <= 0 or not 0 < c <= 1:
        raise ValueError("Need d > 0 and 0 < c <= 1")
    pieces, total = _weights(parts)
    first = second = both = Q(0)
    for a, m, b, w in pieces:
        if max(a, m, b) > 0:
            raise ValueError("Require nonpositive angular heights")
        mid = (a + b) / 2
        for x in (a, b):
            k = w * (d * c) ** 2 / (d - x)
            first += k / (d - mid)
            second += k / (d - m)
            both += k / (d - min(mid, m))
    return Pair(first / (2 * total), second / (2 * total), both / (2 * total))


def fixed_quarter(c):
    """Choose rational parameters keeping each footprint at exactly one quarter."""
    c = _number(c)
    if c <= Q(1, 2) or 4 * c * c >= 3:
        raise ValueError("Need 1/2 < c < sqrt(3)/2")
    return (3 - 4 * c * c) / (12 * c * c - 3)


def overlap_floor(p, mean_gap, radius_change):
    """For a common occupied fraction and single crossings on a unit disk.

    mean_gap bounds the mean absolute radius discrepancy at retained bearings.
    radius_change bounds the sum of radius Lipschitz constants in angular
    units of one coarse bearing interval. Neither assumption is inferred here.
    """
    p, mean_gap, radius_change = map(_number, (p, mean_gap, radius_change))
    if not 0 < p <= 1 or not 0 <= mean_gap <= 1 or radius_change < 0:
        raise ValueError("Check fraction, radial gap and change bound")
    e = min(Q(1), mean_gap + radius_change / 4)
    difference = e * (2 - e)
    return max(Q(0), 2 * p - 1, (2 * p - difference) / (2 * p + difference))


def cycle(n, q):
    """An even cycle of alternating amplitudes, compressed by edge multiplicity.

    The return edge of each excursion is its reflection and hence has
    the same joint law. Include both orientations in the count.
    """
    if type(n) is not int or type(q) is not int or n < 2 or n % 2 or q < 2:
        raise ValueError("Need even n >= 2 and integer q >= 2")
    big = q ** (n - 1)
    a = (q + 1) * (big + 2)
    b = (2 * q + 1) * (big + 1)
    amplitudes = [Q((-1) ** j, q ** (n - 1 - j)) for j in range(n)]
    return tuple(
        (Q(0), sign * amplitudes[(j + 1) % n], sign * v, 2 * (a if j < n - 1 else b))
        for j, v in enumerate(amplitudes)
        for sign in (-1, 1)
    )


def extend(pair, p):
    """Embed a balanced angular example into a disk with a common outer annulus."""
    p = _number(p)
    if not 0 < p < 1 or pair.first != Q(1, 2) or pair.second != Q(1, 2):
        raise ValueError("Need balanced angular fractions and 0 < p < 1")
    fraction = 2 * min(p, 1 - p)
    return Pair(p, p, max(0, 2 * p - 1) + fraction * pair.both)


def peak():
    return edges([1, 1, 0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0, 0, 1])


def peak_overlap(t, *, terms=30):
    """Outward bounds on IoU for the radial tent and peak pair."""
    t = _number(t)
    if not 0 < t < 1 or type(terms) is not int or terms < 2:
        raise ValueError("Need 0 < level < 1 and series through degree two or higher")
    h = 1 - t
    # F = h + (1-h) log(1-h). From degree two all terms are positive.
    f = sum(h**i / (i * (i - 1)) for i in range(2, terms + 1))
    tail = h ** (terms + 1) / (terms * (terms + 1) * t)

    def score(x):
        return 3 * x / (2 * h + x)

    return score(f), min(Q(1), score(f + tail))


def strict_minimum(k, a, *, factor=2):
    """Check the matching radial survival coefficients in the floor construction."""
    if type(factor) is not int or factor < 2:
        raise ValueError("Subdivide each direction into at least two equal parts")
    if type(k) is not int or k < 1:
        raise ValueError("Need an integer number of added hats")
    a = _number(a)
    b = Q(1, k + 1)
    if not b < a < 1:
        raise ValueError("Require ordered radii")

    def coefficients(x, left, right):
        return 2 * x * (left + right), right**2 - left**2

    c, h = coefficients(a, a - b, 1 - a)
    u, v = coefficients(b, b, a - b)
    count = factor**2 - 1
    if (count * c + k * u) / factor**2 != c or (count * h + k * v) / factor**3 != h:
        raise ValueError("Radial laws differ")
    width = Q(2, k + factor**2)
    p = width * (c + h)
    return Pair(p, p, width * (c / factor**2 + h / factor**3))


def demonstrate():
    if not __debug__:
        raise RuntimeError("Run without -O to keep all checks")
    base = three_bearings()
    assert same_distribution(base)
    print("Fixed grid. Area fraction of each footprint = 1/4")
    for c in (Q(6, 7), Q(45, 52)):
        d = fixed_quarter(c)
        pair = disk(base, d, c)
        assert pair == Pair(Q(1, 4), Q(1, 4), c * c * d / (1 + d))
        assert pair.overlap == 3 * d / (2 + 3 * d)
        print("c", c, "d", d, "intersection", pair.both, "IoU", pair.overlap)
    steep = disk(base, 4, Q(3, 4))
    lower = overlap_floor(steep.first, 0, Q(3, 4))
    assert lower == Q(271, 561) < steep.overlap == Q(6, 7)
    print("Slope guarantee", lower, "actual IoU", steep.overlap)
    print("Variable grid. Overlaps rounded to six decimals")
    for n in (2, 4, 10, 50):
        parts = cycle(n, n)
        assert same_distribution(parts)
        pair = angular(parts)
        assert pair == angular(parts, inclusive=False)
        print(
            "n = q =",
            n,
            "IoU at 1/2",
            f"{float(pair.overlap):.6f}",
            "IoU at 41/50",
            f"{float(extend(pair, Q(41, 50)).overlap):.6f}",
        )
    assert same_distribution(peak())
    assert angular(peak(), 1) == Pair(Q(1, 8), Q(1, 8), Q(0))
    lo, hi = peak_overlap(Q(31, 32))
    assert hi - lo < Q(1, 10**40)
    print("Radial tent at 31/32. IoU rounded to 10 decimals", f"{float(lo):.10f}")
    print("Radial shelf at the maximum. IoU", angular(peak(), 1).overlap)
    for h in (9, 21, 101):
        k = (h * h - 26) // 5
        pair = strict_minimum(k, Q(h - 4, k + 1))
        assert pair.overlap > Q(1, 15)
        print("One bisection at strict minimum. k", k, "IoU", pair.overlap)
    for s in (2, 3, 4, 8):
        m = s**3 - s**2 + 1
        bound = Q(1, 2 * s**3 - 1)
        previous = Q(1)
        for w in (1, 10, 100, 1000):
            k = m * w * w + 2 * (m - 1) * w - 2
            pair = strict_minimum(k, Q(m * w, k + 1), factor=s)
            assert pair.both / pair.first == (1 + Q(2 * m * (s - 1), m * w + 2 * (m - 1))) / s**3
            assert bound < pair.overlap < previous
            previous = pair.overlap
        print("Strict minimum. Subdivision factor", s, "IoU at w = 1000", previous, "limit", bound)


if __name__ == "__main__":
    demonstrate()
