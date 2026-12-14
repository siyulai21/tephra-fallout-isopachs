"""Stress a fully synthetic comparison of map overlap and integrated error."""

from fractions import Fraction as Q
import math
from itertools import product

import pytest
from benchmarks import contour_error as study
from benchmarks import contour_check as check


def intersects(a, b):
    assert a[0] <= a[1] and b[0] <= b[1]
    return a[1] >= b[0] and b[1] >= a[0]


def test_independent_rational_enclosures():
    f, a, b, g, m = study.fields()
    assert (f, a, b, g, m) == check.fields()
    assert study.K == check.K and study.W == check.VOLUME
    da, db = study.comparisons(f, a, b, m)
    assert intersects(da, check.discrepancy(study.subtract(f, a), m, check.POINTS))
    assert intersects(db, check.discrepancy(study.subtract(f, b), m))
    assert da[0] / db[1] > Q("6.8213")
    for (level, p, q, j), (ref, other, ji) in zip(study.boundaries(b), check.contour(b), strict=True):
        assert intersects(p, ref) and intersects(q, other) and intersects(j, ji)
        assert Q(".89") < j[0] <= j[1] < Q(".93")
    # The two algorithms cover the whole radial domain including the tail.
    for w in (f, a, b, g):
        assert study.slope_certificate(w) > 0
        assert check.slope_test(w) > 0


def test_bands_and_supplementary_levels():
    f, a, b, _, m = study.fields()
    budget = list(study.signed_bands(f, a, m))
    for (lo, hi), value in zip(budget, (-200161269, 5111717, -11877572, 206927125), strict=True):
        assert lo <= hi and abs(Q(value, 10**9) - lo) < Q(1, 10**9)
        assert 0 < hi - lo < Q(1, 10**16)
    assert sum(lo for lo, hi in budget) <= 0 <= sum(hi for lo, hi in budget)
    positive = tuple(sum(max(q, 0) for q in endpoints) for endpoints in zip(*budget))
    assert intersects(positive, study.comparisons(f, a, b, m)[0])
    extras = list(study.extra_levels(f, a, b))
    assert [r[0] for r in extras] == [Q(1, 2), 8, 16, 32]
    assert all(j[1] < Q("0.78") and k[0] > Q(".95") for t, j, k in extras)


def test_the_reversal_does_not_require_a_large_gap():
    f, a, b, g, m = study.fields()
    original = study.comparisons(f, a, b, m)[1]
    for t in (Q(1, 100), Q(1, 500)):
        w = study.mixture(f, g, t)
        assert study.dot(w, study.W) == m and sum(w) == 1 and min(w) >= 0
        assert all(j[1] < 1 for level, p, q, j in study.boundaries(w))
        second = study.comparisons(f, a, w, m)[1]
        assert intersects(second, tuple(y * t / study.EPS for y in original))


def test_bad_root_certificates_do_not_silently_integrate():
    f, a, b, g, m = study.fields()
    true = [(z, z) for z in study.U]
    for bad in (true[::-1], true[:-1], [(Q(1, 2), Q(1, 2)), *true[1:]], true + [true[-1]]):
        with pytest.raises(AssertionError):
            study.error(study.subtract(f, a), m, bad)


def test_sign_series_and_square_root_round_outward():
    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = 88

        def dec(r):
            return Decimal(r.numerator) / Decimal(r.denominator)

        for t in (Q(1), Q(999, 1000), Q(1, 2), Q(3, 8), Q(1, 4096)):
            x = -dec(t).ln()
            lo, hi = study.neglog(t)
            assert dec(lo) <= x <= dec(hi)
            low, high = study.rad((t, t))
            assert dec(low) <= 100 * (x + x * x / 40).sqrt() <= dec(high)


def test_display_curves_and_integrals():
    import numpy as np
    from benchmarks.contour_plot import profiles

    f, a, b, _, m = study.fields()
    radii = [0] + [float(p[0]) for level, p, q, j in reversed(list(study.boundaries(b)))] + [2000]
    t, vols = profiles(np.array(radii), np.array([f, a, b], float), m)
    np.testing.assert_allclose(t[:, 0], 50)
    np.testing.assert_allclose(t[:2, 1:4], [[4, 2, 1]] * 2, atol=1e-11)
    np.testing.assert_allclose(vols[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(vols[:, -1], 100, atol=1e-10)
    assert (vols[1, 1] - vols[0, 1]) == pytest.approx(20.6927125, abs=1e-6)


def test_direct_radial_midpoints():
    # A direct physical-radius check with annuli and the printed weights
    # only. It does not use the inverse roots or signed primitives.
    f = [0.0266873821, 0.0, 0.0285832069, 0.0653636750, 0.0, 0.8793657360]
    a = [0.0, 0.0455219394, 0.0214755708, 0.0186831661, 0.9106692278, 0.0036500960]
    b = [0.0213499057, 0.0156877070, 0.0228665655, 0.0522909400, 0.0, 0.8878048818]
    # Midpoint quadrature in distance, using the equivalent rationalized x.
    n = 60000
    dr = 1000 / n
    sums = [0.0] * 5
    for j in range(n):
        r = (j + 0.5) * dr
        y = (r / 100) ** 2
        x = 2 * y / (1 + math.sqrt(1 + 0.1 * y))
        basis = [math.exp(-k * x) for k in (1, 2, 5, 10, 64, 256)]
        vf, va, vb = [math.fsum(t * u for t, u in zip(model, basis)) for model in [f, a, b]]
        for h, w in enumerate((vf, va, vb, abs(vf - va), abs(vf - vb))):
            sums[h] += 2 * math.pi * r * dr * w * 50e-5
    mf, ma, mb, da, db = sums
    assert max(abs(v - 0.68801353) for v in (mf, ma, mb)) < 2e-6
    assert abs(da / (2 * mf) - 0.21203884) < 2e-6 and abs(db / (2 * mf) - 0.03108465) < 2e-6


def test_slice_identity_bound_and_unstructured_equality():
    # Four regions, areas j/2 and (1−j)/2 on each side of a swap.
    for q, j, e, k in product((Q(3, 2), Q(2), Q(4)), (Q(1, 5), Q(3, 5), Q(1)), (Q(0), Q(3, 2)), (1, 2, 5)):
        t = q ** (k - 1)
        h = t * (q + e * j / 2) / (1 - e / 2)
        cells = [(w, *vs) for w, y in [(j / 2, t), ((1 - j) / 2, 0)] for vs in ((h, y), (y, h))]
        m = sum(w * f for w, f, g in cells)
        assert m == sum(w * g for w, f, g in cells)
        thresholds = [q**i for i in range(k)]
        for level in thresholds:
            common = sum(w for w, f, g in cells if min(f, g) >= level)
            union = sum(w for w, f, g in cells if max(f, g) >= level)
            assert common == j * union
        extra = sum(w * max(max(f, g) - q * t, 0) for w, f, g in cells)
        assert extra == m * e
        d = sum(w * abs(f - g) for w, f, g in cells) / (2 * m)
        assert d == (q - j + j * e) / (q + j)
        assert sum(w * min(f, g) for w, f, g in cells) == m * (1 - d)
        assert sum(w * max(f, g) for w, f, g in cells) == m * (1 + d)


def test_concentric_limits_for_one_and_two_levels():
    for root in (Q(3, 2), Q(2), Q(5, 4)):
        q = root**2
        p = 1 / (root + 1)
        m = 1 + (q - 1) * p
        assert q * p + (1 - p) == m
        assert p * (q - m) / m == (root - 1) / (root + 1)
        for delta in (Q(1, 100), Q(1, 10**7)):
            f = q + q * delta, q - delta
            g = q**2 - q * delta, 1 + delta
            total = f[0] + q * f[1]
            assert g[0] + q * g[1] == total
            assert all(q**2 > v[0] >= q > v[1] >= 1 for v in (f, g))
            assert (g[0] - f[0]) / total == (q - 1 - 2 * delta) / (q + 1)
