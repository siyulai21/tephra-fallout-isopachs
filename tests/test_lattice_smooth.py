"""Stress-test the spatial transport certificates against direct price decisions."""

from fractions import Fraction as Q
from itertools import product

import numpy as np
import pytest
from scipy.optimize import linprog

from benchmarks.wrapped_angular import lattice_smooth as s


def test_reversal_disappears_where_greedy_still_permits_it():
    # Two gains and three losses. Greedy takes 3 -> 2 then 0 -> 5.
    # Matching 0 -> 2 and 3 -> 5 is cheaper.
    scale = s.UNITS
    p = [(x, 0) for x in (0, 3)]
    n = [(x, 0) for x in (2, 5, 20)]
    d = s.costs(p, n, 1)
    net = s.Network([1, 1], [1, 1, 1], d)
    boundary, scores = net.optimize([5 * scale])
    assert scores[5 * scale].lower == Q(-1, 5) and scores[5 * scale].upper < 0
    assert boundary.lower == 4 * scale
    assert list(net.flows) == [{0: 1}, {1: 1}, {}]
    coords = {0: (3, 0), 1: (0, 0), 2: (2, 0), 3: (5, 0), 4: (20, 0)}
    change = {0: 1, 1: 1, 2: -1, 3: -1, 4: -1}
    assert s.feasible_upper(change, coords, 1, [5 * scale])[5 * scale] >= Q(1, 5)
    with pytest.raises(ValueError, match="capacity|demand|supply"):
        net.flows[0][0] = 2
        net.verify(5 * scale, [None] * 5)


def test_discrete_dual_matches_all_bounded_prices():
    # Search over all assignments. For integer thresholds and distances
    # vertices have integer heights (difference constraints).
    for k in (1, 2, 3):
        for weights in product([1, 2], repeat=3):
            if sum(weights[:2]) <= weights[2]:
                continue
            pts = (0, k, 4)
            d = [[k, 4 - k]]
            x = s.Network([weights[-1]], list(weights[:2]), d)
            _, scores = x.optimize([1, 2, 3, 4, 5])
            for r, interval in scores.items():

                def allowed(v):
                    return all(abs(a - b) <= abs(i - j) for i, a in zip(pts, v) for j, b in zip(pts, v))

                signed = (-weights[0], weights[2], -weights[1])
                assert interval.lower == max(
                    Q(sum(w * (r + a) for w, a in zip(signed, v)), r)
                    for v in product(range(r + 1), repeat=3)
                    if allowed(v)
                )


def test_distances_and_scaling():
    points = np.array([[0.0, 0.0], [1.0, -2.0], [15.0, 0.3], [1.0, -2.000000001], [0.03, 1.0e-18]])
    den, encode = s.study.distance_scale(points)
    scaled = [encode(p) for p in points]
    actual = s.costs(scaled, scaled, den)
    a = Q(s.study.AXIS)
    for i, (x, y) in enumerate(points):
        for j, (u, v) in enumerate(points):
            z = s.UNITS**2 * (((Q(x) - Q(u)) / a) ** 2 + ((Q(y) - Q(v)) * a) ** 2)
            assert actual[i][j] ** 2 <= z < (actual[i][j] + 1) ** 2
    assert s.interval(s.Bound(Q(-1, 3), Q(1, 3)), 3) == "[-0.334, 0.334]"
    assert s.interval(s.Bound(Q(-1, 1000), Q(1, 1000)), 2) == "[-0.01, 0.01]"


def test_compare_to_a_direct_price_lp():
    # All pairs of positions, no matching reduction, both orders of
    # each distance constraint and box limits on every price.
    rng = np.random.default_rng(1781)
    for _ in range(30):
        k = int(rng.integers(1, 6))
        m = k + 3
        points = rng.integers(-7, 8, (m + k, 2))
        plus = rng.integers(1, 8, k).tolist()
        minus = rng.integers(1, 8, m).tolist()
        minus[-1] += max(0, sum(plus) - sum(minus) + 1)
        pts = [tuple(map(int, row)) for row in points]
        heights = [3, 9, 13]
        net = s.Network(plus, minus, s.costs(pts[:k], pts[k:], 1))
        limit, proof = net.optimize([t * s.UNITS for t in heights])
        d = []
        A = []
        for i, j in product(range(k + m), repeat=2):
            if i == j:
                continue
            row = np.zeros(k + m)
            row[i] = 1
            row[j] = -1
            A.append(row)
            d.append(np.linalg.norm(points[i] - points[j]))
        delta = np.array(plus + [-v for v in minus])
        for t in heights:
            out = linprog(-delta, A_ub=A, b_ub=np.array(d) / t, bounds=(1, 2), method="highs")
            assert out.success
            b = proof[t * s.UNITS]
            assert float(b.lower) - 1.0e-8 <= -out.fun <= float(b.upper) + 1.0e-8
        # Maximize h directly. Use heights in [0,h] on both signs.
        if sum(plus) + net.base >= 0:
            rows = [[*a, 0] for a in A]
            rows.extend([*z, -1] for z in np.eye(k + m))
            rows.append([*(-delta), -net.base])
            fit = linprog([0] * (k + m) + [-1], A_ub=rows, b_ub=[*d, *([0] * (k + m + 1))], method="highs")
            assert fit.success
            assert float(limit.lower / s.UNITS) - 1.0e-7 <= -fit.fun <= float(limit.upper / s.UNITS) + 1.0e-7
        else:
            assert limit is None


def test_shared_map_and_independent_maps_change_the_sign():
    groups, rows, coords, den = s.setup()
    singles = [t for t in rows if t.label.isdigit()]
    pairs = [t for t in rows if "_" in t.label]
    assert sum(t.cap >= 0 for t in singles) == 7
    assert sum(t.cap >= 0 for t in pairs) == 1
    assert max(t.cap for t in rows if t.table == s.study.UNIFORM) < 0
    h = 10 * s.UNITS
    for tasks, centre in [(pairs, 9.68248939), (singles, 24.49507266)]:
        ties, low, high, count = s.family(groups, tasks, coords, den, [h, 100 * s.UNITS])
        assert abs(float(max(t.upper for t in ties.values()) / s.UNITS) - centre) < 1.0e-7
        assert abs(float(max(t.lower for t in ties.values()) / s.UNITS) - centre) < 1.0e-7
        assert high[100 * s.UNITS][0] < 0
    assert low[100 * s.UNITS][1].label == "389017997"
    (same, a, b), _ = s.split_curve(groups, rows, coords, den, [h])
    assert -2.541 < same[h].lower <= same[h].upper < -2.540
    assert 18.17 < s.separate(a[h], b[h]).lower < 18.18
