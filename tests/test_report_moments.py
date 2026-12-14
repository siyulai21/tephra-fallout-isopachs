"""Manufactured witnesses for a joint event. No empirical or fit data."""

from fractions import Fraction as Q
from itertools import combinations, permutations, product
from pathlib import Path
import subprocess
import sys

import pytest

from benchmarks.report_moments import bounds, exchangeable_bounds, from_reports


def extreme_values(n, p, pair, q0, q1):
    """Independent enumeration of every feasible three-point basis.

    There are three equations including normalization. For any three distinct
    counts x, y, z recover the probability of x using (K-y)(K-z).
    One- and two-point supports occur as cases with zero mass.
    """
    first = n * p
    second = first + n * (n - 1) * pair
    for abc in combinations(range(n + 1), 3):

        def weight(x, y, z):
            return (second - (y + z) * first + y * z) / ((x - y) * (x - z))

        weights = [weight(x, y, z) for x, y, z in (abc, abc[1:] + abc[:1], abc[2:] + abc[:2])]
        if min(weights) >= 0:
            yield sum(w * q0 ** (n - j) * q1**j for w, j in zip(weights, abc, strict=True))


@pytest.mark.parametrize("n", range(2, 10))
def test_exact_vertex_enumeration(n):
    examples = {(Q(x, 5), Q(x, 5) ** 2) for x in range(6)}
    # Changed constraints, including all mass at a single count.
    for counts in [(0, n), (1, n - 1), (0, 1, n), (n // 2,), (n // 2, n // 2 + 1)]:
        p = Q(sum(counts), n * len(counts))
        b = Q(sum(x * (x - 1) for x in counts), n * (n - 1) * len(counts))
        examples.add((p, b))
    for p, b in examples:
        for a, c in [(Q(0), Q(1)), (Q(1), Q(0)), (Q(1, 4), Q(3, 5)), (Q(3, 4), Q(2, 9)), (Q(1, 2), Q(1, 2))]:
            expected = list(extreme_values(n, p, b, a, c))
            lo, hi = bounds(n, p, b, a, c)
            assert lo.probability == min(expected) <= max(expected) == hi.probability
            for law in (lo, hi):
                assert len(law.masses) <= 3
                assert sum(w for _, w in law.masses) == 1
                assert sum(w * j / n for j, w in law.masses) == p
                assert sum(w * j * (j - 1) / (n * (n - 1)) for j, w in law.masses) == b


def test_same_all_pair_distributions_without_common_triple_law():
    p = Q(1, 2)
    lo, hi = bounds(3, p, p * p, "1/4", "3/4")
    laws = []
    for phase in range(2):
        out = {}
        for x, y in product((0, 1), repeat=2):
            state = (x, y, x ^ y ^ phase)
            for u in product(range(4), repeat=3):
                bits = tuple(int(i < 1 + 2 * t) for t, i in zip(state, u, strict=True))
                out[bits] = out.get(bits, 0) + Q(1, 256)
        assert sum(out.values()) == 1
        for i, j in permutations(range(3), 2):
            for a, b in product((0, 1), repeat=2):
                assert sum(v for key, v in out.items() if (key[i], key[j]) == (a, b)) == Q(1, 4)
        laws.append(out[1, 1, 1])
    assert laws == [lo.probability, hi.probability] == [Q(7, 64), Q(9, 64)]
    assert lo.probability < p**3 < hi.probability


def test_two_sites_and_infeasible_values():
    # Equal latent bits allow only count zero or n.
    lo, hi = bounds(3, ".5", "1/2", "1/4", "3/4")
    assert lo.probability == hi.probability == Q(7, 32)
    # A shared continuous variable violates independence conditional on the bit.
    assert Q(1, 4) > hi.probability
    assert bounds(2, 1, 1, 0, 1)[0].probability == 1
    assert bounds(2, 0, 0, 1, 0)[0].probability == 1
    with pytest.raises(TypeError):
        bounds(3, 0.5, "1/4", 0, 1)
    for n, p, b in [(1, 1, 1), (3, "1/2", 0), (4, "1/4", "1/2"), (7, "-1/8", 0), (3, 1, 2)]:
        with pytest.raises(ValueError):
            bounds(n, p, b, 0, 1)


def test_mixed_orientation_can_move_both_optima():
    lo, hi = exchangeable_bounds("1/2", "1/4", [(0, 1)] * 2 + [(1, 0)] * 2)
    assert lo.probability == 0 and hi.probability == Q(1, 8)
    assert dict(hi.masses)[2] == Q(3, 4)
    assert all(k != 2 for k, w in lo.masses)


def test_reporting_moments_have_a_different_meaning():
    unstructured = from_reports(3, "1/2", "1/4")
    structured = from_reports(3, "1/2", "1/4", "1/4", "3/4")
    assert [x.probability for x in unstructured] == [0, Q(1, 4)]
    assert [x.probability for x in structured] == [Q(7, 64), Q(9, 64)]
    p, t = Q(2, 3), Q(4, 9)
    for u, v in [(Q(1, 5), Q(3, 4)), (Q(4, 5), Q(2, 7))]:
        r = (1 - p) * u + p * v
        b = (1 - 2 * p + t) * u * u + 2 * (p - t) * u * v + t * v * v
        assert from_reports(6, r, b, u, v) == bounds(6, p, t, u, v)
    flat = from_reports(5, "1/2", "1/4", "1/2", "1/2")
    assert [x.probability for x in flat] == [Q(1, 32)] * 2
    with pytest.raises(ValueError, match="uninformative"):
        from_reports(5, "1/2", "1/3", "1/2", "1/2")
    with pytest.raises(ValueError):
        from_reports(5, "1/2", "1/2", "1/4", "3/4")


@pytest.mark.parametrize("n", range(2, 8))
def test_independent_uniform_subset_and_noise_calculation(n):
    """Check varying channels at pairwise independence via direct assignment counts."""
    a, b = Q(1, 2), Q(1, 4)
    same = [(Q(1, 5), Q(3, 7))] * n
    assert exchangeable_bounds(a, b, same) == bounds(n, a, b, *same[0])
    increasing = [(Q(i, 2 * n), Q(n + i, 2 * n)) for i in range(n)]
    for settings in [
        increasing,
        [x[::-1] for x in increasing],
        [x[::-1] if i % 2 else x for i, x in enumerate(increasing)],
    ]:
        lo, hi = exchangeable_bounds(a, b, settings)

        # Independent verification via expectations on all binary patterns.
        def report(bits):
            value = Q(1)
            for site, bit in enumerate(bits):
                value *= settings[site][bit]
            return value

        f = []
        for k in range(n + 1):
            outputs = [report(bits) for bits in product(range(2), repeat=n) if sum(bits) == k]
            f.append(sum(outputs) / len(outputs))
        for law in [lo, hi]:
            assert law.probability == sum(f[k] * weight for k, weight in law.masses)

        # Independent vertex search by fitting a plane through triples of
        # lifted count points and testing every primal and dual inequality.
        def poly(triple, x):
            return sum(
                f[i] * (x - j) * (x - k) / ((i - j) * (i - k))
                for i, j, k in (triple, triple[1:] + triple[:1], triple[2:] + triple[:2])
            )

        from math import comb

        upper, lower = [], []
        for triple in combinations(range(n + 1), 3):
            values = [poly(triple, k) for k in range(n + 1)]
            # The unbiased binomial law has exactly the required moments.
            candidate = sum(v * comb(n, j) for j, v in enumerate(values)) / 2**n
            if all(v >= y for v, y in zip(values, f)):
                upper.append(candidate)
            if all(v <= y for v, y in zip(values, f)):
                lower.append(candidate)
        assert max(lower) == lo.probability and min(upper) == hi.probability


def test_reader_without_site_packages(tmp_path):
    path = Path(__file__).resolve().parents[1] / "benchmarks/report_moments.py"
    cmd = [sys.executable, "-IS", str(path)]
    actual = subprocess.check_output(cmd, cwd=tmp_path, text=True)
    assert "Minimum 7/64" in actual and "Maximum 9/64" in actual
    assert subprocess.run(cmd + ["--p", "1/0"], cwd=tmp_path, capture_output=True).returncode == 2
