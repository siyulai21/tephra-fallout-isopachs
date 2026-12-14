"""Analytic counterexamples for the Pelée range-feasibility survey."""
from dataclasses import astuple

import numpy as np
import pytest

from benchmarks.pelee_range_geometry import Ranges


def check(problem, width, expected):
    assert (problem.witness(width) is not None) == bool(expected)
    for epsilon in (1e-8, 1e-7):
        for transpose in (False, True):
            got = problem.regions(width, transpose=transpose, epsilon=epsilon)
            assert len(got) == len(expected)
            for r, box in zip(got, expected, strict=True):
                assert astuple(r) == pytest.approx(box, abs=1e-6)


def test_single_ring_hole_and_point_limits():
    ring = Ranges([(1, 2)], [5])
    check(ring, 0, [(-4, -3, 6, 7)])
    check(ring, 2, [(-6, -5, 8, 9)])
    check(ring, 5, [(-9, -8, 11, 12)])
    point = Ranges([(1, 2)], [0])
    check(point, 0, [(1, 2, 1, 2)])
    assert point.minimum().witness == (1, 2)


def test_disjoint_and_external_tangency():
    r = Ranges([(0, 0), (10, 0)], [2, 4])
    check(r, 1.999, [])
    check(r, 2, [(4, 0, 4, 0)])
    result = r.minimum()
    assert result.upper == 2
    assert 0 < 2-result.lower < .01
    assert result.witness == (4, 0)


def test_nested_internal_tangency_and_coincident_centres():
    p = Ranges([(0, 0), (3, 0)], [10, 3])
    check(p, 1.99, [])
    check(p, 2, [(8, 0, 8, 0)])
    p = Ranges([(1, 2), (1, 2)], [10, 4])
    check(p, 2, [])
    check(p, 3, [(-6, -5, 8, 9)])
    assert p.minimum().upper == 3


def test_mirror_branches_and_topological_contact():
    annuli = Ranges([(-3, 0), (3, 0)], [5, 5])
    check(annuli, 0, [(0, -4, 0, -4), (0, 4, 0, 4)])
    # Equal ring widths. At x=0 each y extremum is a boundary crossing.
    # The left/right points pair an inner and an outer boundary.
    half = 5/3
    low = np.sqrt(4**2-3**2)
    high = np.sqrt(6**2-3**2)
    check(annuli, 1, [(-half, -high, half, -low), (-half, low, half, high)])
    check(annuli, 2, [(-10/3, -np.sqrt(40), 10/3, np.sqrt(40))])


def test_vertical_thickness_and_translation_of_a_true_pair():
    p = Ranges([(699000, 1637000), (699006, 1637000)], [13, 13], [12, -12])
    check(p, 0, [(699003, 1636996, 699003, 1636996), (699003, 1637004, 699003, 1637004)])
    assert abs(p.residuals((699003, 1636996))).max() < 1e-8
    q = Ranges([(0, 0)], [10], [12])
    check(q, 0, [])
    check(q, 2, [(0, 0, 0, 0)])
    assert q.minimum().upper == 2


def test_invalid_data():
    with pytest.raises(ValueError):
        Ranges([], [])
    with pytest.raises(ValueError):
        Ranges([(0, 0)], [np.inf])
    with pytest.raises(ValueError):
        Ranges([(0, 0)], [1], [0, 1])
    p = Ranges([(0, 0)], [1])
    with pytest.raises(ValueError):
        p.minimum(0)
    with pytest.raises(ValueError):
        p.regions(-1)


def test_random_rotated_sets_agree_on_topology_and_existence():
    rng = np.random.default_rng(1902)
    for n in [2, 3, 8]:
        for _ in range(20):
            xy = rng.normal(size=(n, 2))*6000
            truth = np.linalg.norm(xy, axis=1)
            p = Ranges(xy+[700000, 1630000], np.maximum(1., truth+rng.uniform(-150., 150., n)))
            bound = p.minimum()
            assert bound.upper-bound.lower <= .004
            assert abs(p.residuals(bound.witness)).max() <= bound.upper+1e-6
            for width in [50., bound.upper+1, 150.]:
                a = p.regions(width)
                b = p.regions(width, transpose=True)
                assert len(a) == len(b)
                assert bool(a) == (p.witness(width) is not None)
                for p1, p2 in zip(a, b, strict=True):
                    assert astuple(p1) == pytest.approx(astuple(p2), abs=1e-5)


def test_closed_box_certificate_for_touching_and_excluded_ranges():
    from benchmarks.pelee_p5_box_check import check_upper, prove_empty, UNIT

    points = np.array([[0, 0], [10, 0]], np.int64)*UNIT
    rs = np.array([2, 4], np.int64)*UNIT
    dz = np.zeros(2, np.int64)
    assert prove_empty(points, rs, dz, 2*UNIT-1)[1] == 0
    assert prove_empty(points, rs, dz, 2*UNIT)[1] > 0
    assert check_upper(points, rs, dz, 2*UNIT, np.array([4*UNIT, 0]))
    assert not check_upper(points, rs, dz, 2*UNIT-1, np.array([4*UNIT, 0]))
    with pytest.raises(ValueError, match="integer certificate domain"):
        prove_empty(points+400_000_000, rs, dz, 2*UNIT-1)


def test_integer_boxes_handle_a_genuinely_two_dimensional_conflict():
    from benchmarks.pelee_p5_box_check import prove_empty, UNIT

    points = np.array([[0, 0], [6, 0], [3, 4]], np.int64)*UNIT
    # Acute triangle, circumcentre (3, 7/8), radius 25/8. Every pair
    # intersects at radius 3 but all three need at least 1/8 extra.
    r = np.full(3, 3*UNIT, np.int64)
    dz = np.zeros(3, np.int64)
    assert prove_empty(points, r, dz, UNIT//8-1)[1] == 0
    assert prove_empty(points, r, dz, UNIT//8)[1] > 0
