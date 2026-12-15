"""Independent point sums, stress tests and released saturation examples."""

from fractions import Fraction as Q
from itertools import product
from math import sqrt

import numpy as np
import pytest

from benchmarks.wrapped_angular import lattice_distance as d


def test_exact_distance_scale_and_ties():
    points = np.array([[1.0, 3.0], [1.0000000000000002, 3.0], [0.0, -0.5], [2.75, -7.9]])
    den, encode = d.distance_scale(points)
    for a, b in product(points, repeat=2):
        exact = Q(sum((i - j) ** 2 for i, j in zip(encode(a), encode(b), strict=True)), den)
        want = ((Q(a[0]) - Q(b[0])) / Q(d.AXIS)) ** 2 + ((Q(a[1]) - Q(b[1])) * Q(d.AXIS)) ** 2
        assert exact == want

    # The conflicting shape at one location, then the conflicting layout,
    # then the tied distances each restrict a different family of prices.
    nodes = [
        d.Node(0, 0, 7, 10, (1, 1, -1, 0)),
        d.Node(0, 1, 1, 10, (0, -1, 0, 0)),
        d.Node(1, 1, 7, 20, (0, 0, 0, -1)),
    ]
    cost = d.sweep(nodes, [d.UNIFORM])[d.UNIFORM]
    assert cost == d.Cost(-20, 20, 10, 0, None, None)
    assert d.position_cost(nodes, [d.UNIFORM])[d.UNIFORM] == 0
    assert cost.limit("free") == 2 and cost.limit("shared") == 3 and cost.limit() is None
    nodes[0] = nodes[0]._replace(squared=8)
    cost = d.sweep(nodes, [d.UNIFORM])[d.UNIFORM]
    assert cost.tail == 10 and (cost.below, cost.above) == (7, 8)


def test_single_common_cut_and_cost_map_match_enumeration():
    rng = np.random.default_rng(123)
    small = [
        d.Node(i, j, int(rng.integers(5)), 1 + i, tuple(map(int, rng.integers(-1, 2, 4))))
        for i in range(4)
        for j in range(3)
    ]
    tables = d.loss.designs()[::21]
    costs = d.sweep(small, tables)
    loc = d.position_cost(small, tables)
    for table in tables:

        def score(test):
            return sum(
                n.mass * sum(s * table[n.layout + 3 * i] for i, s in enumerate(n.signs))
                for n in small
                if test(n)
            )

        assert costs[table].tail == max(score(lambda n: n.squared >= cut) for cut in range(6))
        assert loc[table] == max(score(lambda n: mask[n.index]) for mask in product([0, 1], repeat=4))
        assert costs[table].change == score(lambda _: True)


@pytest.fixture(scope="module")
def grids():
    scores, sites, xy, delta, distal, scale, weights, groups = d.load(d.audit.ROOT)
    den, chosen = d.nearest(sites, xy, delta, weights, groups)
    nodes = [n for part in chosen.values() for n in part]
    assert len(nodes) == 9372 and np.abs(delta).sum() == 10404
    assert len({(n.index, n.layout) for n in nodes}) == len(nodes)
    assert max(n.squared for n in nodes) < den * 58**2
    r = d.rotate_distances(nodes, sites, xy, den)
    return chosen, den, scale, r, distal


def test_doubling_needs_a_location_rule(grids):
    chosen, den, scale, _, _ = grids
    tables = d.loss.designs()
    fixed = []
    for seeds in d.loss.fresh_pairs():
        group = [n for k in seeds for n in chosen[k]]
        costs = d.sweep(group, tables)
        selected = d.worst(costs, tables)
        fixed.append(selected)
        assert costs[d.UNIFORM].tail == 0
        assert max(x.change + x.tail for x in costs.values()) / (24 * scale) < -519.68
        if seeds[0] == 389017991:
            positions = d.position_cost(group, tables)
            v, w = max((positions[t] + costs[t].change, t) for t in tables)
            assert round(v / (24 * scale), 6) == 32.996560 and d.key(w) == "300,021,003,120"
        if seeds[0] == 389017997:
            _, w = selected
            x = costs[w]
            assert d.key(w) == "102,012,030,300"
            assert 33.07 < sqrt(x.below / den) < 33.08 and 33.45 < sqrt(x.above / den) < 33.46
            # R multiplies costs already charged once in the baseline.
            assert x.change + (59 - 1) * x.tail < 0 < x.change + (60 - 1) * x.tail
    assert [None if v is None else round(float(v), 5) for v, _ in fixed] == [
        859.15557,
        1234.94687,
        None,
        59.39428,
        None,
        None,
        None,
        None,
    ]


def test_rotated_partitions(grids):
    chosen, den, scale, rotate, distal = grids
    fine = d.audit.SEEDS["lattice8192"]
    group = [n for k in fine for n in chosen[k]]
    pieces = d.partitions(group, rotate, distal, 30)
    weight = 12 * scale * len(fine)
    total, far, *rest = pieces["all"]
    assert round(far / weight, 5) == -223.49982
    assert round((far + sum(rest)) / (24 * weight), 5) == -317.23967
    assert all(x < 0 for x in rest)
    assert pieces["central"][1] > 0 > pieces["distal"][1]
    assert total == sum(n.mass * sum(n.signs) for n in group)
    assert far == sum(n.mass * sum(n.signs) for n in group if n.squared >= 900 * den)
    assert not any(d.partitions(group, rotate, distal, 100)["all"][1:])
    with pytest.raises(ValueError, match="Area at a shared"):
        d.position_cost([group[0], group[0]._replace(mass=0)], [d.UNIFORM])
