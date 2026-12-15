"""Manufactured controls for two absolute log-error rankings on shared stations."""

from fractions import Fraction as F
from itertools import product
from math import isqrt, prod
from random import Random

import pytest

from benchmarks.target_robustness import Pair, shared_change
from benchmarks.target_tradeoffs import (
    _Option,
    _interior_square,
    _prune,
    check,
    minimum_edits,
    products,
)


def rational_root(x):
    p, q = isqrt(x.numerator), isqrt(x.denominator)
    return F(p, q) if p**2 == x.numerator and q**2 == x.denominator else None


def test_only_an_irrational_depth_ties_both():
    left, right = {"a": Pair(1, 2, 1)}, {"a": Pair(2, 1, 1)}
    assert products(left, right, {}) == (2, F(1, 2))
    assert products(left, right, {"a": 4}) == (F(1, 2), 2)
    witness = minimum_edits(left, right)
    assert witness == {"a": 2}
    assert products(left, right, witness) == (1, 1)
    assert minimum_edits(left, right, strict=True) is None
    assert minimum_edits(left, right, rational_only=True) is None
    assert minimum_edits(left, right, factor=F(1414213, 10**6)) is None
    assert minimum_edits(left, right, factor=F(1414214, 10**6)) == witness
    # Per-station units cancel without comparing square roots numerically.
    for u in (F(1, 1000), F(254, 100), 10**40):
        assert minimum_edits({"a": Pair(u, 2 * u, u)}, {"a": Pair(2 * u, u, u)}) == witness


def test_strict_trade_and_arbitrarily_narrow_rational_opening():
    for gap in (F(1, 2), F(1, 10**75)):
        x = _interior_square(F(2), F(2) + gap)
        assert F(2) < x < F(2) + gap and rational_root(x) is not None
        left = {"a": Pair(1, 2, 1)}
        right = {"a": Pair(2 + gap, 1, 1)}
        for l, r in ((left, right), (right, left)):
            found = minimum_edits(l, r, rational_only=True, strict=True)
            assert 2 < found["a"] < 2 + gap and rational_root(found["a"]) is not None
            assert max(products(l, r, found)) < 1


def test_disjoint_active_intervals_need_both_sides_of_the_gap():
    left = {"a": Pair(1, 2, 1)}
    other = {"a": Pair(1, F(1, 2), 1)}
    # At one station each can win separately. The midpoint of the
    # two preferred log gains is not feasible.
    assert minimum_edits(left, other) is None
    assert minimum_edits({"a": Pair(4, 8, 1)}, {"a": Pair(2, 1, 1)}) is None
    with pytest.raises(OverflowError):
        minimum_edits(left, other, limit=1)
    favorable = {"a": Pair(8, 4, 1)}
    assert minimum_edits(left, favorable, strict=True) == {"a": 4}
    for n in range(1, 7):
        l = {str(i): left["a"] for i in range(n)}
        r = {str(i): other["a"] for i in range(n)}
        result = minimum_edits(l, r, factor=2)
        if n % 2:
            assert result is None
        else:
            assert len(result) == n
            assert products(l, r, result) == (1, 1)
        assert minimum_edits(l, r, n - 1) is None
        assert minimum_edits(l, r, factor=F(199, 100)) is None
        assert minimum_edits(l, r, strict=True) is None


def test_aligned_changes_agree_with_special_case():
    rng = Random(8124)
    for _ in range(60):
        a, b = {}, {}
        for i in range(5):
            t = rng.randint(1, 4)
            sign = rng.choice([1, -1])
            for m in (a, b):
                if not i or rng.randrange(3):
                    low = rng.randint(1, 3)
                    first, last = (low, low + rng.randint(0, 3))[::sign]
                    m[str(i)] = Pair(first, last, t)
        for cap in (None, F(5, 3), 1):
            n = len(a.keys() | b.keys())
            count = rng.randrange(n + 1)
            old = shared_change(a, b, count, factor=cap)
            result = minimum_edits(a, b, count, factor=cap)
            assert (None if result is None else len(result)) == (None if old is None else len(old))
            if result is not None:
                assert max(products(a, b, result)) <= 1
                assert all(rational_root(x) is not None for x in result.values())


def test_identity_partial_overlap_and_zero_budget():
    a = {"x": Pair(1, 1, 1), "y": Pair(1, 2, 1)}
    b = {"x": Pair(1, 1, 1), "z": Pair(1, 2, 1)}
    assert minimum_edits(a, b, 0) is None
    assert minimum_edits(a, b, 1) is None
    assert minimum_edits(a, b, 2) == {"y": 4, "z": 4}
    a["y"] = b["z"] = Pair(10, 1, 1)
    assert minimum_edits(a, b, 0, factor=1, strict=True) == {}
    assert minimum_edits({"x": a["x"]}, {"x": a["x"]}, strict=True) is None


def test_quarter_log_exhaustion_and_symmetric_scores():
    assert check() == 948
    a = {"a": Pair(9, 2, 4), "b": Pair(1, 7, 2)}
    b = {"b": Pair(13, 3, 2), "c": Pair(2, 1, 2)}
    for x, y, z in product((F(1, 3), 1, F(4, 3)), repeat=3):
        scales = dict(a=x, b=y, c=z)
        assert products(a, b, {k: v**2 for k, v in scales.items()}) == tuple(
            prod(row.ratio(scales[k]) for k, row in mask.items()) for mask in (a, b)
        )


def test_pruning_equals_pairwise_three_coordinate_comparison():
    rng = Random(914)
    for size in (0, 1, 3, 29, 200):
        pool = [tuple(F(rng.randint(1, 17), rng.randint(1, 4)) for _ in range(3)) for _ in range(size)]
        pool += pool[:4]
        found = _prune(_Option(*p, ()) for p in pool)
        expected = {p for p in pool if not any(q != p and all(a >= b for a, b in zip(q, p)) for q in pool)}
        assert len(found) == len(expected)
        assert {(p.u, p.v, p.w) for p in found} == expected


@pytest.mark.parametrize(
    "kw",
    [
        {"factor": False},
        {"factor": F(3, 4)},
        {"factor": 2.0},
        {"budget": 2},
        {"budget": False},
        {"strict": 1},
        {"rational_only": 1},
        {"limit": 0},
        {"limit": True},
    ],
)
def test_checks_even_when_no_changes_needed(kw):
    left = {"x": Pair(1, 1, 1)}
    with pytest.raises(ValueError):
        minimum_edits(left, left, **kw)


def test_invalid_stations_and_witnesses():
    left = {"x": Pair(1, 2, 1)}
    for other in (None, {}, {"x": Pair(1, 2, 3)}, {"y": None}, {2: left["x"]}, {" ": left["x"]}):
        with pytest.raises(ValueError):
            minimum_edits(left, other)
    for squared in (None, [], {"other": 1}, {"x": 0}, {"x": 2.0}):
        with pytest.raises(ValueError):
            products(left, left, squared)


def test_rationality_can_increase_the_edit_count_even_when_both_are_feasible():
    left = {"a": Pair(1, 2, 1), "b": Pair(1, F(25, 16), F(5, 4))}
    right = {"a": Pair(2, 1, 1)}
    assert minimum_edits(left, right, factor=2) == {"a": 2}
    assert minimum_edits(left, right, 1, factor=2, rational_only=True) is None
    for strict in (False, True):
        changes = minimum_edits(left, right, factor=2, strict=strict, rational_only=True)
        assert set(changes) == {"a", "b"}
        assert max(products(left, right, changes)) <= 1
        assert all(rational_root(x) is not None for x in changes.values())
    # One explicit two-site choice is strictly favourable.
    assert products(left, right, {"a": F(36, 25), "b": F(25, 16)}) == (F(8, 9), F(18, 25))


def test_reciprocal_intervals_reach_the_budget_boundary_without_a_large_frontier():
    for n in (51, 52):
        a = {str(i): Pair(1, 2, 1) for i in range(n)}
        b = {str(i): Pair(2, 1, 1) for i in range(n)}
        cost = (n + 1) // 2
        for left, right in ((a, b), (b, a)):
            edits = minimum_edits(left, right, limit=1)
            assert len(edits) == cost
            assert products(left, right, edits) == (1, 1)
            assert minimum_edits(left, right, cost - 1, limit=1) is None
            assert minimum_edits(left, right, strict=True, limit=1) is None
            if n % 2:
                assert minimum_edits(left, right, rational_only=True, limit=1) is None
            else:
                assert minimum_edits(left, right, rational_only=True, limit=1) == edits


def test_prune_ranks_do_not_depend_on_the_hashes_of_fractions():
    import sys

    p = sys.hash_info.modulus
    rows = [_Option(F(1, j*j), F((p*j)**2), F(p**2), ()) for j in range(1, 100)]
    assert len({hash(row.v) for row in rows}) == 1
    assert _prune(reversed(rows)) == rows


@pytest.mark.parametrize("covered", [True, False])
def test_exact_cover_examples_with_one_common_integer_target(covered):
    from math import ceil, factorial

    triples = [(0, 1, 2), (3, 4, 5) if covered else (2, 3, 4), (0, 4, 5)]
    # A cover of six elements requires exactly two disjoint triples.
    assert any(set(a).isdisjoint(b) for a in triples for b in triples) == covered
    cap = F(101, 100)
    length = 3 * len(triples) + 1
    p = factorial(7) * ceil(length * cap / (cap - 1))
    labels = [F(p * i + 1, p * i) for i in range(1, 8)]
    u = [prod(labels[i] for i in group) for group in triples]
    h, v = labels[-1], prod(labels[:-1])
    factors = [*u, h * v, h * prod(u) / v]
    assert all(1 < s <= cap for s in factors)
    m = prod(s.numerator for s in factors)
    r = 1 + F(1, 8 * m)
    for strict in (False, True):
        pairs = [(s, 1 / s) for s in factors]
        if strict:
            pairs += [(r**2, 1 / r), (r, 1 / r**2)]
        common = prod(x.denominator for pair in pairs for x in pair)
        assert all((x * common).denominator == 1 for pair in pairs for x in pair)
        masks = [
            {str(i): Pair(common, int(common * pair[j]), common) for i, pair in enumerate(pairs)}
            for j in (0, 1)
        ]
        for rational in (False, True):
            found = minimum_edits(*masks, factor=cap, strict=strict, rational_only=rational)
            assert (found is not None) == covered
            if covered:
                scores = products(*masks, found)
                assert (max(scores) < 1) if strict else (scores == (1, 1))
