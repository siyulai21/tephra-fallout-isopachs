"""Adversarial geometry for the stand-alone polar integration check."""

from decimal import Decimal, localcontext
from fractions import Fraction as Q
from itertools import product
import math

import pytest

from benchmarks import polar_area as p


def exact(v, tie=0):
    return p.Area(v, v, tie)


def overlaps(a, b):
    return a.lower <= b.upper and b.lower <= a.upper and a.plateau == b.plateau


def test_disc_annulus_hole_touch_and_radial_shelf():
    r = [0, 1, 2, 3, 4]
    z = [[0], [1], [1], [0], [1]]
    assert p.area_over_pi(r, z, 1) == exact(3, 3)
    assert p.area_over_pi(r, z, 0.5) == exact(Q(5, 2) ** 2 - Q(1, 2) ** 2 + 16 - Q(7, 2) ** 2)
    assert p.area_over_pi(r, z, 0) == exact(16)
    assert p.area_over_pi(r, z, 1.01) == exact(0)
    assert p.area_over_pi([0, 2], [[0, 0], [0, -1]], 0) == exact(0)
    assert p.area_over_pi([0, 2], [[0, 0, 0], [0, 0, -1]], 0) == exact(Q(4, 3), Q(4, 3))


def test_seam_two_edges_hit_zero_and_angular_plateau():
    r = [0, 1, 2]
    z = [[0, 0], [2, -1], [-2, 1]]
    # At r=3/2 both edges change sign together. The angular shares are
    # 2/3, then 1/3. Each of the two wedges spans half the full circle.
    assert p.area_over_pi(r, z, 0) == exact(Q(9, 4) * Q(2, 3) + Q(7, 4) * Q(1, 3))
    assert p.area_over_pi(r[:2], [[0] * 4, [1, -1, 0, 0]], 0) == exact(Q(5, 8), Q(1, 4))
    # Constant denominator, with f rising and -g falling. The outer band
    # has angular fraction r-1, hence integrates to 5/3.
    assert p.area_over_pi(r, [[0, 0], [0, -1], [1, 0]], 0) == exact(Q(5, 3))


def test_closed_form_over_a_nonuniform_ring():
    # The angular fraction at radius r in [1,4] is 1/(1+r). The unit
    # disc has fraction 1/2. The full normalized area is 13/2 - 2 ln(5/2).
    r = [0, 1, 4]
    z = [[0, 0], [1, -1], [1, -4]]
    with localcontext() as ctx:
        ctx.prec = 150
        ref = Q(Decimal("6.5") - 2 * Decimal("2.5").ln())
    for bits in [1, 12, 60, 300]:
        result = p.area_over_pi(r, z, 0, bits=bits)
        assert result.lower < ref < result.upper
        assert result.upper - result.lower <= result.lower / 2**bits


def test_all_three_signs_seam_and_centre():
    for a, b, c, d in product([-1, 0, 1], repeat=4):
        z = [[0, 0], [a, b], [c, d]]
        negative = [[-v for v in row] for row in z]
        f = p.area_over_pi([0, 1, 3], z, 0)
        g = p.area_over_pi([0, 1, 3], negative, 0)
        tie = (a == b == 0) + 8 * (a == b == c == d == 0)
        assert f.plateau == g.plateau == tie
        assert f.lower + g.lower <= 9 + tie <= f.upper + g.upper
        assert f.positive == (max(a, b, c, d) > 0 or tie > 0)
        assert f.upper - f.lower <= f.lower / 2**60


def test_orientation_crossings_and_inserted_knots():
    radii = (0, Q(1, 8), Q(7, 5), 10)
    z = ([5] * 5, [-4, 3, 0, 2, -1], [9, 5, -2, 4, 0], [-7, 1, 2, -8, 1])

    def refine(row):
        return [v for a, b in zip(row, row[1:] + row[:1]) for v in (a, Q(a + b, 2))]

    rr, zz = [], []
    for i, (s, row) in enumerate(zip(radii, z)):
        if i:
            rr.append((radii[i - 1] + s) / 2)
            zz.append([Q(a + b, 2) for a, b in zip(z[i - 1], row)])
        rr.append(s)
        zz.append(row)
    for t in (-7, 0, Q(4, 3), 5):
        expected = p.area_over_pi(radii, z, t)
        for permutation in ([v[::-1] for v in z], [v[-1:] + v[:-1] for v in z]):
            assert overlaps(p.area_over_pi(radii, permutation, t), expected)
        for r, grid in ((radii, z), (rr, zz)):
            assert overlaps(p.area_over_pi(r, grid, t), expected)
            assert overlaps(p.area_over_pi(r, [refine(row) for row in grid], t), expected)


def tent(e, bits):
    t = 1 - e
    z = [[0] * 4, [1, 0, 0, 0], [0] * 4]
    return p.area_over_pi([0, 1, 2], z, t, bits=bits)


@pytest.mark.parametrize("k,bits", [(2, 30), (52, 180), (500, 12), (2150, 60)])
def test_thin_tip_with_severe_cancellation(k, bits):
    e = Q(1, 2**k)
    result = tent(e, bits)
    # Area/pi = 2 (e + (1-e) log(1-e)), from a separate expansion.
    n = 20 + bits // k
    l, h = p._tent_series(e, n)
    assert 0 < result.lower <= 2 * l <= 2 * h <= result.upper
    assert result.upper - result.lower <= result.lower / 2**bits


def test_subnormal_height_and_radial_scale():
    tiny = math.ulp(0.0)
    big = math.nextafter(math.inf, 0)
    z = [[-big] * 3, [tiny, -big, -big]]
    result = p.area_over_pi([0, tiny], z, 0)
    assert result.positive and result.upper < Q(tiny) ** 2
    assert result.upper - result.lower <= result.lower / 2**60
    assert float(result.lower) == 0


@pytest.mark.parametrize("n", [3, 53, 1000])
def test_almost_constant_denominator(n):
    # On [1,2] the fraction is 1/(2 + d(r-1)). Compare independent
    # upper and lower partial sums of the geometric expansion.
    d = Q(1, 2**n)
    z = [[0, 0], [1, -1], [1, -1 - d]]
    f = p.area_over_pi([0, 1, 2], z, 0, bits=80)
    length = 3 + 96 // (n + 1)

    def approx(m):
        return Q(1, 2) + sum((-d / 2) ** k * (Q(1, k + 1) + Q(1, k + 2)) for k in range(m))

    assert all(f.lower <= approx(m) <= f.upper for m in [length, length + 1])


def test_a_guard_for_exact_selection_under_normalization():
    for t in [1, 10, 1000, Q(1, 1000), Q(10) ** 117]:
        a, b = p.log10_bounds(t)
        assert a == b and a.denominator == 1 and Q(10) ** a.numerator == t
        z = [[a] * 3] * 2
        assert p.area_at_thickness([0, 2], z, t) == exact(4, 4)
    for raw in [2, Q(1, 2), Q(88888, 777), math.nextafter(10.0, 0), 2.0**-1000, 2**4000]:
        v = Q(raw)
        l, h = p.log10_bounds(raw, bits=120)
        with localcontext() as ctx:
            ctx.prec = 100
            truth = Q((Decimal(v.numerator) / Decimal(v.denominator)).log10())
        assert l < truth < h and h - l <= Q(1, 2**120)


def test_crossing_at_a_physical_threshold():
    # log10 thickness equal to radius, so this set is the outer annulus.
    v = p.area_at_thickness([0, 1], [[0], [1]], 3, bits=100)
    with localcontext() as ctx:
        ctx.prec = 75
        truth = Q(1 - Decimal(3).log10() ** 2)
    assert 0 < v.lower < truth < v.upper < 1
    assert v.upper - v.lower <= v.lower / 2**100
    assert v.plateau == 0
    above = float.fromhex("0x1.34413509f79ffp-2")
    below = math.nextafter(above, 0)
    for h, value in ((above, 1), (below, 0), (-above, 0), (-below, 1)):
        z = [[h], [h]]
        assert p.area_over_pi([0, 1], z, h) == exact(1, 1)
        assert p.area_at_thickness([0, 1], z, 2 if h > 0 else 0.5) == exact(value)


def test_no_decision_when_threshold_precision_is_insufficient():
    t = 1 + Q(1, 2**120)
    with pytest.raises(ArithmeticError, match="threshold"):
        p.area_at_thickness([0, 1], [[0], [0]], t, refinements=0)
    assert p.area_at_thickness([0, 1], [[0], [0]], t, refinements=1) == exact(0)


def test_absolute_area_and_decisions_including_zero_and_ties():
    with localcontext() as c:
        c.prec = 95
        # Gauss–Legendre AGM, separate from the rational atan enclosures.
        a, b, t, k = Decimal(1), Decimal("0.5").sqrt(), Decimal("0.25"), 1
        for _ in range(8):
            u = (a + b) / 2
            t -= k * (a - u) ** 2
            a, b = u, (a * b).sqrt()
            k *= 2
        pi = Q((a + b) ** 2 / (4 * t))
    for bits in (1, 40, 120, 220):
        l, h = p.area_bounds(exact(9), pi_bits=bits)
        assert l < 9 * pi < h and h - l <= Q(9, 2**bits)
    assert p.area_bounds(exact(0)) == (0, 0)
    assert p.relative_gap(exact(0), exact(0)) == "undefined"
    assert p.relative_gap(exact(0), exact(1)) == "undefined"
    assert p.relative_gap(exact(1), exact(0)) == "exceeds"
    assert p.relative_gap(exact(1), exact(0), 1) == "within"
    assert p.absolute_gap(exact(0), exact(0), 0) == "within"
    assert p.absolute_gap(exact(1), exact(0)) == "exceeds"
    assert p.absolute_gap(exact(1), exact(0), Q("3.142")) == "within"
    assert p.absolute_gap(exact(0), exact(1), Q("3.1415")) == "exceeds"
    assert p.absolute_gap(exact(1), exact(0), Q("3.1415"), pi_bits=1) == "unresolved"
    assert p.relative_gap(exact(20), exact(19)) == "within"
    assert p.relative_gap(exact(20), exact(21)) == "within"
    assert p.relative_gap(exact(19), exact(20)) == "exceeds"
    assert p.relative_gap(p.Area(19, 21, 0), exact(19)) == "unresolved"
    assert p.absolute_gap(p.Area(1, 3, 0), exact(3)) == "unresolved"


def test_five_percent_as_a_rational_and_as_a_float():
    # A numerical tolerance is also data. The exact default rejects this gap.
    q = (Q(1, 20) + Q(0.05)) / 2
    assert Q(1, 20) < q < Q(0.05)
    assert p.relative_gap(exact(1), exact(1 + q)) == "exceeds"
    assert p.relative_gap(exact(1), exact(1 + q), 0.05) == "within"


def test_an_exact_but_not_separable_five_percent_cross_grid_gap():
    # Nineteen equal, disjoint angular triangles. Supply their exact linear
    # midpoints on the fine grid, then add two half-width peaks in the gap.
    # Every nonzero peak has the same radial profile.
    coarse = [1, 0] * 19 + [0, 0]
    waves = [v for j, x in enumerate(coarse) for v in (x, Q(x + coarse[(j + 1) % 40], 2) or 1)]
    assert waves[::2] == coarse
    rows = [[Q(k, 2) * v for v in waves] for k in [0, 1, 2, 1, 0]]
    sub = [row[::2] for row in rows[::2]]
    with localcontext() as ctx:
        ctx.prec = 95
        ref = Q(32 * (1 - Decimal(2).ln()))
    for bits in [30, 100]:
        f = p.area_over_pi([0, 2, 4, 6, 8], rows, Q(1, 2), bits=bits)
        c = p.area_over_pi([0, 4, 8], sub, Q(1, 2), bits=bits)
        assert f.lower < ref < f.upper
        assert c.lower < Q(19, 20) * ref < c.upper
        assert f.lower * 19 < c.upper * 20 and c.lower * 20 < f.upper * 19
        assert p.relative_gap(f, c) == "unresolved"
        if bits == 100:
            assert p.relative_gap(f, c, 0.05) == "within"
        assert p.relative_gap(f, c, Q(49, 1000)) == "exceeds"
        assert p.relative_gap(f, c, Q(51, 1000)) == "within"


@pytest.mark.parametrize(
    "r, rows, t",
    [
        ([1, 2], [[0], [1]], 0),
        ([0], [[1]], 0),
        ([0, 0], [[1], [1]], 0),
        ([0, -2], [[1], [1]], 0),
        ([0, 1], [[], []], 0),
        ([0, 1], [[0, 1], [0, 1]], 0),
        ([0, 1], [[0, 0], [1]], 0),
        ([0, 1], [[0]], 0),
        ([0, 1], "01", 0),
        ([0, 1], [b"x", b"y"], 0),
        ([0, 1], [[0], [math.nan]], 0),
        ([0, math.inf], [[0], [1]], 0),
        ([0, 1], [[0], [1]], True),
        ([0, 1], [[0], [1]], math.inf),
        ([0, 1], [[0], [1]], "1"),
    ],
)
def test_invalid_grid(r, rows, t):
    with pytest.raises(ValueError):
        p.area_over_pi(r, rows, t)


def test_bad_inputs():
    for bad in [0, -1, None, 2.5, False]:
        with pytest.raises(ValueError):
            p.area_over_pi([0, 1], [[0], [0]], 0, bits=bad)
        with pytest.raises(ValueError):
            p.area_bounds(exact(0), pi_bits=bad)
    for bad in (-1, 0, math.inf, math.nan, True, "1"):
        with pytest.raises(ValueError):
            p.area_at_thickness([0, 1], [[0], [0]], bad)
    with pytest.raises(ValueError):
        p.area_at_thickness([0, 1], [[0], [0]], 2, refinements=-1)
    for args in [(0, 1, 0), (-1, 1, 0), (2, 1, 0), (1, 1, 2), (1, 1, -1), (1.0, 1, 0)]:
        with pytest.raises(ValueError):
            p.Area(*args)
    for method in [p.absolute_gap, p.relative_gap]:
        with pytest.raises(ValueError):
            method(exact(1), exact(2), -1)
        with pytest.raises(ValueError):
            method(exact(1), 1)
    with pytest.raises(ValueError):
        p.area_bounds([1, 1])


def test_run_the_two_grids(capsys):
    p.demonstration()
    output = capsys.readouterr().out
    assert output.count("Relative exceeds 5%") == 2
    assert "Absolute within 1 square unit" in output and "Absolute exceeds" in output
    assert "Total remains 1" in output
