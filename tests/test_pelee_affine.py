"""Integer geometry controls for the P5 station discrepancies."""

from fractions import Fraction
from itertools import permutations
from math import isqrt

import pytest

from benchmarks.pelee_affine import certificate, integer, records


def test_saturating_example_and_sign_changes():
    # Common origin 0, distances 4, 8, 12 and signed errors +2, -2, +2.
    # The middle point has coefficient of opposite sign.
    pairs = [((4,), 2), ((8,), 10), ((12,), 10)]
    for order in permutations(pairs):
        positions, r = zip(*order)
        _, width = certificate(positions, r)
        assert width == 2


@pytest.mark.parametrize(
    "sites",
    [
        ((3, 4), (8, 6), (-9, 12), (-5, -12)),
        ((3, 4, 0), (8, 6, 0), (-9, 12, 0), (0, 0, 13), (5, 0, -12)),
    ],
)
def test_exact_sites_and_nonzero_displacement(sites):
    r = [isqrt(sum(x * x for x in p)) for p in sites]
    assert certificate(sites, r)[1] == 0
    perturbed = r.copy()
    perturbed[-1] += 1
    _, w = certificate(sites, perturbed)
    assert 0 < w <= 1
    shifted = [tuple(x + 10**12 for x in p) for p in sites]
    assert certificate(shifted, perturbed)[1] == w


def test_disjoint_groups_with_rounded_storage():
    results = list(records())
    assert len(results) == 16
    wanted = {"horizontal": (207, 55), "space": (167, 53)}
    for model, limits in wanted.items():
        subset = [(p, s, g, w) for p, s, k, g, _, w in results if k == model]
        assert len({(p, s) for p, s, _, _ in subset}) == 4
        for i, (p, s, g, w) in enumerate(subset):
            assert isinstance(w, Fraction)
            assert w - 1 > 1000 * limits[i % 2]
            if i % 2:
                assert (p, s) == subset[i - 1][:2]
                assert set(g).isdisjoint(subset[i - 1][2])


def test_checks_and_nonnegative_endpoint():
    with pytest.raises(ValueError, match="span"):
        certificate([(1, 2)] * 4, [1] * 4)
    with pytest.raises(ValueError, match="positive"):
        certificate([(1,), (2,), (3,)], [1, 2, 0])
    with pytest.raises(ValueError, match="Inexact"):
        integer("1.01", 10)
    assert certificate([(0,), (1,), (10**5,)], [1, 1, 1])[1] == 1
