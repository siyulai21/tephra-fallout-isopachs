"""Independent tests on explicit periodic arrays for the overlap examples."""

from decimal import Decimal, localcontext
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

from benchmarks import draw_nested_isopachs as figure
from benchmarks import nested_isopachs as p
from benchmarks.polar_area import Area, area_over_pi


def arrays(parts):
    assert all(w == 1 and end == parts[(i + 1) % len(parts)][0] for i, (_, _, end, w) in enumerate(parts))
    old = tuple(a for a, _, _, _ in parts)
    new = tuple(t for a, m, _, _ in parts for t in (a, m))
    # Every half-edge has at least one common endpoint. With this separable
    # radial factor, interpolating the minimum there gives the intersection.
    minimum = tuple(t for a, m, b, _ in parts for t in (a, min(m, (a + b) / 2)))
    assert old == new[::2]
    return old, new, minimum


def surface(angles, profile, height):
    return [[height(value, z) for z in angles] for value in profile]


def contains(area, value):
    return area.lower <= value <= area.upper


@pytest.mark.parametrize("c,d,ratio", [(F(6, 7), F(1, 95), F(3, 193)), (F(45, 52), F(1, 1349), F(3, 2701))])
def test_identical_curves_at_fixed_quarter_on_both_meshes(c, d, ratio):
    parts = p.three_bearings()
    assert p.same_distribution(parts)
    assert d == p.fixed_quarter(c)
    pair = p.disk(parts, d, c)
    assert pair.first == pair.second == F(1, 4)
    assert pair.overlap == ratio and pair.complements().both == F(1, 2) + pair.both
    old, new, inter = arrays(parts)

    def height(r, g):
        return 4 + d * c + r * (g - d)

    r = [0, F(1, 2), 1]
    x = surface(old, r[::2], height)
    y = surface(new, r, height)
    z = surface(inter, r, height)
    assert x == [row[::2] for row in y[::2]]
    assert all(a > b > v for a, b, v in zip(*y, strict=True))
    assert all(t != 4 for row in y for t in row)
    for h in [3, 4 - F(1, 3), 4 - d, 4, 4 + d / 2, 4 + d * c]:
        a = area_over_pi(r[::2], x, h)
        b = area_over_pi(r, y, h)
        assert max(a.lower, b.lower) <= min(a.upper, b.upper)
        assert a.plateau == b.plateau == 0
        if h == 4:
            assert contains(a, pair.first) and contains(b, pair.second)
            assert contains(area_over_pi(r, z, h), pair.both)


def test_rendered_curves_at_all_bearings_and_disk_average():
    deg = np.arange(0.0, 361.0, 60.0)
    old, new = figure.profiles(deg)
    d, c = 1 / 95, 6 / 7
    assert old == pytest.approx(d * c / (d + np.array([0, 0, 0, 0.5, 1, 0.5, 0])))
    assert new == pytest.approx(d * c / (d + np.array([0, 1, 0, 0, 1, 0, 0])))
    n = 360000
    a, b = figure.profiles((np.arange(n) + 0.5) * 360 / n)
    for r, area in zip((a, b, np.minimum(a, b)), (1 / 4, 1 / 4, 3 / 392), strict=True):
        assert np.mean(r**2) == pytest.approx(area, abs=1e-7)


@pytest.mark.parametrize("t", [F(1, 4), F(1, 2), F(15, 16), F(31, 32), F(9999, 10000)])
def test_moving_inside_a_fixed_tent(t):
    parts = p.peak()
    assert p.same_distribution(parts)
    cut = p.angular(parts, t)
    assert cut.first == cut.second == (1 + 2 * (1 - t)) / 8
    assert cut.both == 3 * (1 - t) / 8
    with localcontext() as ctx:
        ctx.prec = 90
        q = Decimal(t.numerator) / t.denominator
        f = F(1 - q + q * q.ln())
    h = 1 - t
    result = p.Pair((h + 2 * f) / 8, (h + 2 * f) / 8, 3 * f / 8)
    lo, hi = p.peak_overlap(t, terms=15)
    assert lo <= result.overlap <= hi
    r = [0, 1, 2, 3, 4]
    y = [0, F(1, 2), 1, F(1, 2), 0]
    for i, (g, a) in enumerate(zip(arrays(parts), (result.first, result.second, result.both), strict=True)):
        step = 2 if i == 0 else 1
        grid = surface(g, y[::step], lambda u, v: u * v)
        check = area_over_pi(r[::step], grid, t)
        assert contains(check, a * 16) and check.plateau == 0


def test_zero_intersection_at_the_maximum_with_positive_area():
    r = [F(i, 2) for i in range(7)]
    y = [min(1, a, 3 - a) for a in r]
    for i, g in enumerate(arrays(p.peak())):
        step = 2 if i == 0 else 1
        grid = surface(g, y[::step], lambda u, v: u * v)
        a = F(3, 8) if i < 2 else 0
        assert area_over_pi(r[::step], grid, 1) == Area(a, a, a)
    assert p.angular(p.peak(), 1).overlap == 0
    with pytest.raises(ValueError, match="Empty"):
        _ = p.angular(p.peak(), 1, inclusive=False).overlap


@pytest.mark.parametrize("n,q", [(2, 2), (4, 4), (6, 3), (8, 8), (12, 100), (50, 50)])
def test_telescoping_cycle(n, q):
    parts = p.cycle(n, q)
    assert p.same_distribution(parts)
    measures = p.angular(parts, 0)
    assert measures == p.angular(parts, 0, inclusive=False)
    for height in [F(-1, 2), -1, F(2, 3), 1, F(1, q**3), F(-1, 5 * q)]:
        c = p.angular(parts, height)
        assert c.first == c.second
    assert measures.first == measures.second == F(1, 2)
    # Normalized fraction with matching signs, including the closing edge.
    assert 2 * measures.both < F(1, 2 * (1 + q)) + F(1, n - 1)
    for area in (F(1, 9), F(1, 3), F(1, 2), F(41, 50)):
        r = p.extend(measures, area)
        assert r.both > max(0, 2 * area - 1)
        assert 0 < r.complements().both
        assert r.complements() == p.extend(measures, 1 - area)
    if n == q == 4:
        assert measures.overlap == F(43, 307)
        assert p.extend(measures, F(41, 50)).overlap == F(5987, 8363)


def test_midpoint_breaks_the_identity_and_both_plateau_directions():
    test = p.edges([0, 0, 1, 0, -1], [1, 0, 0, F(-1, 2), F(-1, 2)])
    for sign, exclusive, inclusive in [(1, F(1, 3), 1), (-1, 1, F(1, 2))]:
        parts = [(a * sign, m * sign, b * sign, w) for a, m, b, w in test]
        assert p.same_distribution(parts)
        strict = p.angular(parts, 0, inclusive=False)
        closed = p.angular(parts, 0)
        assert strict.overlap == exclusive and closed.overlap == inclusive
        assert closed.first - strict.first == F(1, 5) == closed.second - strict.second
    mod = p.edges([0, 0, 1, 0, -1], [0, 0, 0, F(-1, 2), F(-1, 2)])
    assert not p.same_distribution(mod)
    hit = p.angular(mod, F(1, 2))
    assert hit.first != hit.second
    assert not p.same_distribution(p.edges([0, 0], [1, 1]))


@pytest.mark.parametrize("k,a,expected", [(11, F(5, 12), F(23, 185)), (83, F(17, 84), F(7, 73))])
def test_strict_minimum_by_individual_polar_cells(k, a, expected):
    b = F(1, k + 1)
    r = [0, b / 2, b, (a + b) / 2, a, (a + 1) / 2, 1]
    size = 2 * (k + 4)
    fine = [[0] * size for _ in r]
    fine[4][0] = fine[4][3] = fine[4][5] = 1
    for j in range(3, k + 3):
        fine[2][2 * j + 1] = 1
    coarse = [row[::2] for row in fine[::2]]

    # A cell's open interior is positive iff it has any nonzero corner.
    def active(grid, i, j):
        return any(grid[i + di][(j + dj) % len(grid[0])] for di, dj in product((0, 1), repeat=2))

    hits = [F(0), F(0), F(0)]
    for i, j in product(range(6), range(size)):
        x, y = active(coarse, i // 2, j // 2), active(fine, i, j)
        w = (r[i + 1] ** 2 - r[i] ** 2) / size
        hits[0] += x * w
        hits[1] += y * w
        hits[2] += (x and y) * w
    result = p.strict_minimum(k, a)
    assert p.Pair(*hits) == result
    assert result.overlap == expected > F(1, 15)
    assert result.first == result.second
    for t in [0, F(1, 8), F(1, 2), F(7, 8)]:
        left = area_over_pi(r[::2], coarse, t)
        right = area_over_pi(r, fine, t)
        assert max(left.lower, right.lower) <= min(left.upper, right.upper)
        assert left.plateau == right.plateau == (1 - result.first if t == 0 else 0)


@pytest.mark.parametrize(
    "bad",
    [
        lambda: p.Pair(1, 1, 0),
        lambda: p.edges([], []),
        lambda: p.edges([0], [0, 1]),
        lambda: p.edges([True], [0]),
        lambda: p.angular([]),
        lambda: p.angular([(1, 2, 3, 0)]),
        lambda: p.angular([(1, 2, 3, 1)], inclusive=1),
        lambda: p.disk(p.three_bearings(), 0, 1),
        lambda: p.disk(p.peak(), 1, 1),
        lambda: p.fixed_quarter(F(1, 2)),
        lambda: p.fixed_quarter(1),
        lambda: p.peak_overlap(1),
        lambda: p.peak_overlap(F(1, 2), terms=1),
        lambda: p.cycle(3, 2),
        lambda: p.cycle(2, 1),
        lambda: p.extend(p.Pair(1, 1, 1), F(1, 2)),
        lambda: p.strict_minimum(0, 1),
        lambda: p.strict_minimum(2, F(1, 3)),
        lambda: p.strict_minimum(11, F(4, 12)),
    ],
)
def test_invalid_examples_fail(bad):
    with pytest.raises(ValueError):
        bad()


@pytest.mark.parametrize("s,w,expected", [(2, 2, F(7, 65)), (3, 1, F(131, 2839)), (4, 1, F(439, 18121))])
def test_strict_minimum_more_than_one_subdivision(s, w, expected):
    m = s**3 - s**2 + 1
    k = m * w * w + 2 * (m - 1) * w - 2
    b = F(1, k + 1)
    a = m * w * b
    rim = [0, b, a, 1]
    radii = [lo + (hi - lo) * j / s for lo, hi in zip(rim, rim[1:]) for j in range(s)] + [F(1)]
    n = k + s * s
    fine = [[0] * (s * n) for _ in radii]
    fine[2 * s][0] = 1
    for edge in range(1, n - 1):
        row = 2 * s if edge < s * s - 1 else s
        fine[row][edge * s + 1] = 1
    coarse = [row[::s] for row in fine[::s]]
    assert sum(map(sum, coarse)) == 1 and coarse[2][0] == 1

    def support(grid):
        rows = len(grid) - 1
        width = len(grid[0])
        return {
            (i, j)
            for i, j in product(range(rows), range(width))
            if any(grid[i + di][(j + dj) % width] for di, dj in product(range(2), repeat=2))
        }

    first = support(coarse)
    first = {(i, j) for i, j in product(range(len(radii) - 1), range(n * s)) if (i // s, j // s) in first}
    second = support(fine)

    def weight(cells):
        return sum((radii[i + 1] ** 2 - radii[i] ** 2) / (n * s) for i, _ in cells)

    ratio = p.Pair(weight(first), weight(second), weight(first & second))
    assert ratio == p.strict_minimum(k, a, factor=s)
    assert ratio.overlap == expected > F(1, 2 * s**3 - 1)
    for level in [F(1, 7), F(3, 4)]:
        u = area_over_pi(rim, coarse, level)
        v = area_over_pi(radii, fine, level)
        assert max(u.lower, v.lower) <= min(u.upper, v.upper)


def test_the_two_endpoint_grids_can_break_the_one_step_bound():
    systems = []
    for s, ones in [(1, [0]), (2, [0, 3, 5, 7]), (4, [0, 6, 10, 14, *range(17, 40, 2)])]:
        rows = [[0] * (12 * s) for _ in range(2 * s + 1)]
        for index in ones:
            rows[s][index] = 1
        r = [F(i, 2 * s) for i in range(len(rows))]
        if systems:
            assert [row[::2] for row in rows[::2]] == systems[-1][1]
        systems.append((r, rows))
    for t in [0, F(1, 10), F(1, 3), F(1, 2), F(9, 10), 1]:
        intervals = [area_over_pi(r, g, t) for r, g in systems]
        assert max(i.lower for i in intervals) <= min(i.upper for i in intervals)
        assert all(i.plateau == (F(5, 6) if t == 0 else 0) for i in intervals)
    # Subdivide each active cell into the finest grid. Integrate by actual radial weight.
    sets = []
    for s, (_, grid) in zip((4, 2, 1), systems, strict=True):
        sets.append(
            {
                (i, j)
                for i, j in product(range(8), range(48))
                if any(grid[i // s + u][(j // s + v) % len(grid[0])] for u, v in product(range(2), repeat=2))
            }
        )

    def weight(cells):
        return F(sum(2 * i + 1 for i, _ in cells), 8**2 * 48)

    assert all(weight(g) == F(1, 6) for g in sets)
    a, b, c = sets
    assert weight(a & b) == weight(b & c) == F(1, 24)
    assert weight(a & c) / weight(a | c) == F(1, 31) < F(1, 15)


def test_finite_values_need_not_be_near_the_limit():
    s, w = 8, 1000
    m = s**3 - s**2 + 1
    k = m * w * w + 2 * (m - 1) * w - 2
    finite = p.strict_minimum(k, F(m * w, k + 1), factor=s)
    assert finite.overlap == F(228091, 230118661)
    assert 101 < 100 * finite.overlap * (2 * s**3 - 1) < 102
    with pytest.raises(ValueError, match="Subdivide"):
        p.strict_minimum(11, F(5, 12), factor=1)


def test_radius_slope_guarantee_with_equal_bearing_values():
    for d, c in product((F(1, 95), F(1, 3), F(1), F(2), F(3), F(4), F(5)), (F(1, 2), F(3, 4), F(7, 8), F(1))):
        pair = p.disk(p.three_bearings(), d, c)
        floor = p.overlap_floor(pair.first, 0, 3 / d)
        assert pair.overlap >= floor >= max(0, 2 * pair.first - 1)
    assert p.overlap_floor(F(1, 4), 0, 3 * 95) == 0
    assert p.overlap_floor(F(39, 80), 0, F(3, 4)) == F(271, 561)
    assert p.overlap_floor(F(1, 7), 0, 0) == 1
    assert p.overlap_floor(F(2, 3), 1, 1) == F(1, 3)
    for args in [(0, 0, 1), (2, 0, 1), (F(1, 3), -1, 0), (F(1, 3), 0, -1)]:
        with pytest.raises(ValueError):
            p.overlap_floor(*args)


def test_upper_and_lower_radial_limits_with_a_shifted_crossing():
    # Use both fast-then-slow and slow-then-fast rays.
    # Independently check the crossing bound for each ray. A radial gap alone
    # gives no guarantee between angular samples without a Lipschitz assumption.
    for s in (2, 3, 4, 8):
        for v in (F(0), F(1, 100), F(1, 2), F(99, 100), F(1)):
            for q in (1, 3, 20):
                for reverse in (True, False):
                    y = [F(i, s) ** q for i in range(s + 1)]
                    if reverse:
                        y = [1 - a for a in y[::-1]]
                    j = next(i for i, r in enumerate(y[1:]) if r >= v)
                    u = (j + (v - y[j]) / (y[j + 1] - y[j])) / s
                    assert v / s <= u <= 1 - (1 - v) / s
