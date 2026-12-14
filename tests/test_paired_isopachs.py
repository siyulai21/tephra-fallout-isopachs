"""The geometry of synthetic bands and the endpoint convention are both binding."""

from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product

import pytest
from benchmarks.paired_isopachs import Interval, bounds, overlay


def test_two_totals_and_the_last_inclusive_height():
    # F must be 3,3. G is (x,7−x), so the objective is (7−2x)/13.
    cells = [(2, 0, 1), (2, 2, 1)]
    want = Interval(Q(5, 13), Q(7, 13), False, True)
    for mode in ("area", "pixels"):
        assert bounds((0, 1, 3, 8), cells, 6, 7, mode=mode) == want
        # With H=6 the required x>=1 contradicts the first G label.
        with pytest.raises(ValueError, match="incompatible"):
            bounds((0, 1, 3, 6), cells, 6, 7, mode=mode)
        with pytest.raises(ValueError, match="incompatible"):
            bounds((0, 1, 3, 8), cells, 6, 7, mode=mode, rule=">")
        assert str(bounds((0, 1, 3, 3), [(2, 2, 5)], 15, mode=mode)) == "[0, 0]"
        with pytest.raises(ValueError, match="strictly above"):
            bounds((0, 1, 3, 3), [(2, 2, 5)], 15, mode=mode, rule=">")
        assert str(bounds((0, 1, 3, 3), [(1, 1, 5)], 15, mode=mode, rule=">")) == "[0, 0]"


def test_moving_the_open_edge_can_reverse_attainment():
    # One map is above 1 everywhere, the other is below. At total 1,
    # an entire unit cell would have to be exactly on the boundary.
    for rule in (">", ">="):
        cells = [(0, 1, 1)]
        if rule == ">":
            valid, invalid = (1, 2), (0, 1)
        else:
            valid, invalid = (0, 1), (1, 2)
        d = bounds([0, 1, 2], cells, *valid, rule=rule)
        assert d == Interval(
            Q(valid[1] - valid[0], sum(valid)), Q(valid[1] - valid[0], sum(valid)), True, True
        )
        with pytest.raises(ValueError):
            bounds((0, 1, 2), cells, *invalid, rule=rule)
    cells = [(1, 1, 1), (2, 2, 1)]
    assert str(bounds((0, 1, 2, 3), cells, 4)) == "[0, 1/4)"
    assert str(bounds((0, 1, 2, 3), cells, 4, rule=">")) == "[0, 1/4)"


def test_keep_equal_subset_sizes_with_different_right_derivatives():
    cells = [(0, 0, 1), (1, 1, 1)]
    # The terminal width stays 1, the lower one tends to 1 from below.
    # Only one of the two ostensibly equal subset sizes attains the upper bound.
    for order in (cells, cells[::-1]):
        iv = bounds((0, 1, 2), order, "2.1", "8/5", mode="pixels")
        assert iv == Interval(Q(5, 37), Q(15, 37), True, True)
        assert iv == bounds((0, 1, 2), ((j, i, a) for i, j, a in order), "1.6", Q(21, 10), mode="pixels")


def test_smaller_cells_change_the_upper_bound():
    for n in range(1, 16):
        cells = [(1, 1, Q(1, n))] * n
        assert bounds((0, 1, 3), cells, 2) == Interval(0, Q(1, 2), True, True)
        assert bounds((0, 1, 3), cells, 2, mode="pixels") == Interval(0, Q(n // 2, n), True, True)
    with pytest.raises(ValueError, match="Too many"):
        bounds((0, 1, 3), [(1, 1, 1)] * 2, 4, mode="pixels", max_states=2)


def counts(cells, k):
    return tuple(
        sum(a for i, j, a in cells if condition(i, j))
        for condition in (lambda i, j: i >= k, lambda i, j: j >= k, lambda i, j: min(i, j) >= k)
    )


def test_same_summaries_and_gaps_can_still_differ_on_pixels():
    a = [(2, 0), (1, 1)] * 2 + [(3, 2), (2, 1)]
    b = [(2, 1), (1, 0)] * 2 + [(3, 1), (2, 2)]
    last = [(0, 3), (1, 3), (0, 1)]
    for data, ceil in [(a, 36), (b, 34)]:
        regions = [(i, j, 1) for i, j in data + last]
        assert [counts(regions, k) for k in (1, 2, 3)] == [(7, 7, 5), (4, 3, 1), (1, 2, 0)]
        assert bounds((0, 1, 2, 4, 8), regions, 24) == Interval(Q(16, 48), Q(36, 48), False, False)
        assert bounds((0, 1, 2, 4, 8), regions, 24, mode="pixels") == Interval(
            Q(16, 48), Q(ceil, 48), False, False
        )


def rectangles(cells, edges, f, g):
    """Independent four inequalities for each extremum in absolute volume."""
    B = L = W = V = p = n = P = N = 0
    for i, j, w in cells:
        a, b = edges[i : i + 2]
        x, y = edges[j : j + 2]
        B += w * min(a, x)
        L += w * max(a, x)
        W += w * min(b, y)
        V += w * max(b, y)
        p += w * max(0, a - y)
        n += w * max(0, x - b)
        P += w * max(0, b - x)
        N += w * max(0, y - a)
    s, d = f + g, f - g
    return (
        Q(max(2 * L - s, s - 2 * W, 2 * p - d, 2 * n + d), s),
        Q(min(s - 2 * B, 2 * V - s, 2 * P - d, 2 * N + d), s),
    )


@lru_cache(maxsize=400)
def two_values(labels, edges, areas, rule):
    # Work in volumes per pixel, so unequal areas introduce no grid aliasing.
    # Closed endpoints are integral. Allow half-units in the strict model.
    scale = 1 if rule == "closed" else 2
    options = []
    for w, k in zip(areas, labels, strict=True):
        lo = w * edges[k] * scale + int(rule == ">" and k > 0)
        hi = w * edges[k + 1] * scale - int(rule == ">=" and k + 2 < len(edges))
        options.append(range(lo, hi + 1))
    by_total = defaultdict(list)
    for u, v in product(*options):
        if (u + v) % scale == 0:
            by_total[(u + v) // scale].append(u)
    return by_total


def deviations(xs, ys, delta):
    # Absolute errors are piecewise linear in the first pixel difference.
    # The two breakpoints 0 and delta are integers on the closed grid.
    ds = [abs(x - y) + abs(delta - x + y) for x, y in product(xs, ys)]
    return min(ds), max(ds)


@pytest.mark.parametrize("edges,areas", [((0, 1, 3, 4), (1, 2)), ((0, 2, 3, 3), (2, 1))])
@pytest.mark.parametrize("rule", [">=", ">"])
def test_all_two_pixel_assignments_and_integer_totals(edges, areas, rule):
    # Enumerate all paired band labels and all integral
    # feasible volumes independently, both conventions and a zero-width cap.
    counts = [0, 0, 0, 0, 0]
    pairs = list(product(range(len(edges) - 1), repeat=2))
    for first, second in product(pairs, repeat=2):
        cells = list(zip(first, second, areas))
        a, b = [two_values(labels, edges, areas, "closed") for labels in (first, second)]
        c, d = [two_values(labels, edges, areas, rule) for labels in (first, second)]
        for f, g in product(a, b):
            s = f + g
            if not s:
                continue
            if f not in c or g not in d:
                with pytest.raises(ValueError):
                    bounds(edges, cells, f, g, mode="pixels", rule=rule)
                counts[0] += 1
                continue
            x, y = deviations(a[f], b[g], f - g)
            # On two cells a true first-volume interval has integer endpoint
            # locations with possible exclusions. A half-unit represents its
            # interior at an excluded integer breakpoint whenever that helps.
            u, v = deviations(c[f], d[g], 2 * (f - g))
            actual = bounds(edges, cells, f, g, mode="pixels", rule=rule)
            assert actual == Interval(Q(x, s), Q(y, s), 2 * x == u, 2 * y == v)
            area = bounds(edges, cells, f, g, rule=rule)
            assert (area.lower, area.upper) == rectangles(cells, edges, f, g)
            assert area.lower == actual.lower and area.lower_attained == actual.lower_attained
            assert area.upper >= actual.upper
            largest = max((w * (edges[i + 1] - edges[i]) for i, j, w in cells if i == j), default=0)
            assert area.upper - actual.upper <= Q(largest, s)
            counts[1] += 1
            counts[2] += area.upper > actual.upper
            counts[3] += not actual.lower_attained
            counts[4] += not actual.upper_attained
    expected = {
        ((0, 1, 3, 4), ">="): [656, 1368, 87, 340, 362],
        ((0, 1, 3, 4), ">"): [656, 1368, 87, 340, 362],
        ((0, 2, 3, 3), ">="): [512, 783, 86, 166, 304],
        ((0, 2, 3, 3), ">"): [935, 360, 31, 70, 52],
    }
    assert counts == expected[(edges, rule)]


def test_permutations_scaling_and_strict_duality():
    edges = (0, 1, 3, 6)
    cells = [(0, 1, 2), (1, 2, 3), (2, 2, 1), (0, 0, 4)]
    for mode in ("area", "pixels"):
        for rule in (">=", ">"):
            base = bounds(edges, cells, 13, 24, mode=mode, rule=rule)
            rev = bounds(edges, [(j, i, 2 * w) for i, j, w in reversed(cells)], 48, 26, mode=mode, rule=rule)
            assert base == rev
            # Complementing both fields in the ceiling switches ≥ to >.
            comp = bounds(
                (0, 3, 5, 6),
                [(2 - i, 2 - j, w) for i, j, w in cells],
                60 - 13,
                60 - 24,
                mode=mode,
                rule=">" if rule == ">=" else ">=",
            )
            assert 37 * base.lower == 83 * comp.lower and 37 * base.upper == 83 * comp.upper
            assert (base.lower_attained, base.upper_attained) == (comp.lower_attained, comp.upper_attained)


@pytest.mark.parametrize(
    "edges,cells,vol",
    [
        ((1, 2, 3), [(1, 1, 1)], 2),
        ((0, 1, 1, 2), [(1, 1, 1)], 1),
        ((0, 2, 1), [(0, 0, 1)], 1),
        ((0, 1, 2), [(0, 2, 1)], 1),
        ((0, 1, 2), [(False, 0, 1)], 1),
        ((0, 1, 2), [(0, 0, 0)], 1),
        ((0, 1, 2), [], 1),
        ((0, 1, 2), [(0, 0, 1)], 0),
        ((0, 1, 2), [(0, 0, 1)], "1/0"),
    ],
)
def test_inconsistent_inputs(edges, cells, vol):
    with pytest.raises(ValueError):
        bounds(edges, cells, vol)


def test_deliberate_number_and_rule_choices():
    args = ((0, 1, 2), [(1, 1, 1)])
    for val in (1.1, False):
        with pytest.raises(TypeError):
            bounds(*args, val)
    for kwargs in [dict(rule="="), dict(mode="automatic"), dict(max_states=0)]:
        with pytest.raises(ValueError):
            bounds(*args, 1, **kwargs)


def test_masks_require_consistent_nesting_and_complete_areas():
    edges = (0, 2, 4, 8)
    a = ["011", "001"]
    b = [(True, 1, 1), (False, 1, 1)]
    weights = (1, "2", Q(1, 3))
    assert overlay(edges, iter(a), b, weights) == ((0, 1, 1), (1, 2, 2), (2, 2, Q(1, 3)))
    assert overlay([0, 4], [], [], [".3"]) == ((0, 0, Q(3, 10)),)
    for stack, msg in [
        (a[::-1], "nesting"),
        (["0?1", "001"], "binary"),
        ([["0", 1, 1.0], "001"], "binary"),
        (["011", [0, None, 1]], "binary"),
        (["11", "001"], "number"),
        (["001"], "per measured"),
        (a + ["000"], "per measured"),
    ]:
        for u, v in [(stack, b), (b, stack)]:
            with pytest.raises(ValueError, match=msg):
                overlay(edges, u, v, weights)
    for bad in [[], (1, 0, 2)]:
        with pytest.raises(ValueError, match="positive area"):
            overlay(edges, a, b, bad)


def test_pixel_discrepancy_can_be_only_an_endpoint():
    edge = (0, 1, 2)
    # The second map needs both whole pixels because it is strictly
    # below 1 everywhere. On divisible area it can avoid the first map.
    for rule, label, f, g, lo, hi in [
        (">=", 0, ".1", 1, Q(9, 11), Q(1)),
        (">", 1, "3.9", 3, Q(3, 23), Q(11, 69)),
    ]:
        cells = [(label, label, 1)] * 2
        assert bounds(edge, cells, f, g, rule=rule) == Interval(lo, hi, True, True)
        assert bounds(edge, cells, f, g, rule=rule, mode="pixels") == Interval(lo, hi, True, False)


def test_many_repeated_pixel_capacities_preserve_every_subset_size():
    n = 257
    big = [(0, 0, 1)] * n
    # Two independent maps in [0,1], no observed thresholds. Every pair of
    # integral totals summing to n can have disjoint positive pixels.
    for left in (0, 1, 2, 3, 65, 71, 112, 207, 255, 257):
        assert bounds((0, 1), big, left, n - left, mode="pixels", max_states=n + 1).upper == 1
    with pytest.raises(ValueError, match="subset"):
        bounds((0, 1), big, 1, n - 1, mode="pixels", max_states=n)
