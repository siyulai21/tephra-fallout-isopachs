"""Synthetic vent ranges, with an exhaustive oracle on the WGS84 equator."""

from dataclasses import replace
from itertools import combinations
from math import radians
from random import Random

import pytest

from benchmarks.vent_ranges import Station, audit


def test_closed_ranges_radii_ties_and_separate_sum_test():
    a = Station("a", 0, 179.99, 12, 14)
    b = Station("b", 0, -179.99, 8, 9)
    result = audit([a, b])
    (edge,) = result.differences
    assert (edge.first, edge.second) == ("a", "b")
    assert edge.separation_km == pytest.approx(radians(0.02) * 6378.137)
    assert edge.excess_km == pytest.approx(3 - edge.separation_km)
    assert result.difference_lower_bound == 1 and not result.separations
    assert not audit([replace(a, radius_km=0.8), b]).differences
    c = Station("c", 0, a.lon, 7, 11, 0.5)
    assert not audit([replace(a, radius_km=0.5), c], margin_km=0).differences
    assert not audit([a, c], margin_km=0.5).differences
    assert audit([a, c], margin_km=0.49).differences
    d = Station("d", 0, 179, 0, 3)
    rejected = audit([b, d])
    assert not rejected.differences and rejected.difference_lower_bound == 0
    (edge,) = rejected.separations
    assert edge.excess_km == pytest.approx(edge.separation_km - 12)


def test_ambiguous_subsets_and_pole():
    rows = [Station(str(j), 90, lon, j, j) for j, lon in enumerate([0, -180, 12, 174])]
    r = audit(rows)
    assert r.chains == (("3", "2", "1", "0"),)
    assert len(r.differences) == 6 and r.difference_lower_bound == 3
    assert not r.separations and len(r.compatible_differences) == 1
    assert audit(rows[:1]).compatible_differences == ("0",)


def test_brute_force_equatorial_tables():
    rng = Random(42673)
    for trial in range(200):
        rows = []
        for j in range(1 + trial % 9):
            start = rng.randint(0, 50)
            rows.append(
                Station(
                    str(j), 0, rng.randint(-10, 10) / 100, start, start + rng.randint(0, 6), rng.randint(0, 3)
                )
            )
        result = audit(rows)
        assert result == audit(reversed(rows))
        ids = [s.key for s in rows]
        edges = set()
        separated = set()
        for u, v in combinations(rows, 2):
            km = 6378.137 * radians(abs(u.lon - v.lon))
            allowed = u.radius_km + v.radius_km + 1e-6
            if km > u.high_km + v.high_km + allowed:
                separated.add((u.key, v.key))
            for a, b in [(u, v), (v, u)]:
                if a.low_km - b.high_km > km + allowed:
                    edges.add((a.key, b.key))
        assert edges == {(z.first, z.second) for z in result.differences}
        assert separated == {(z.first, z.second) for z in result.separations}

        def free(group):
            return all(a not in group or b not in group for a, b in edges)

        optimum = max(k for k in range(len(ids) + 1) if any(free(g) for g in combinations(ids, k)))
        assert result.difference_lower_bound == len(ids) - optimum
        assert len(result.compatible_differences) == optimum and free(result.compatible_differences)
        assert sorted(j for seq in result.chains for j in seq) == ids
        assert all(pair in edges for seq in result.chains for pair in combinations(seq, 2))


def test_bad_inputs():
    a = Station("field", 30, 65, 20, 23)
    for bad in [[], [None], [a, a]]:
        with pytest.raises(ValueError):
            audit(bad)
    for name, value in (
        ("key", " "),
        ("lat", -91),
        ("lon", 181),
        ("lon", True),
        ("low_km", -1),
        ("low_km", 24),
        ("high_km", float("inf")),
        ("radius_km", float("nan")),
        ("radius_km", -0.1),
    ):
        with pytest.raises(ValueError):
            audit([replace(a, **{name: value})])
    for m in [-1, float("nan")]:
        with pytest.raises(ValueError):
            audit([a], margin_km=m)
