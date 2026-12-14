"""Tests for a second implementation of the withheld-response diagnostic."""

import pytest

from benchmarks import calbuco_membership as audit


def test_half_split_changes():
    witnesses = audit.verify()
    assert len(witnesses) == 22
    assert len({i for i, _ in witnesses}) == 21
    assert witnesses["V-CAL059", "double"] == ({"V-Cz.7"}, {"R-C30"})
    assert witnesses["R-C30", "double"] == ({"V-Cz.7"}, {"V-CAL059"})


def test_robust_comparisons_do_not_resolve_unknown_ties():
    assert audit.fixed([0.5, 0.6, 0.6, 0.7], 2) == ({0}, {3})
    assert audit.fixed([0.5, 0.6, 0.6 + audit.EPS, 0.7], 2) == ({0}, {3})
    assert audit.fixed([0.5, 0.6, 0.6 + 3 * audit.EPS, 0.7], 2) == ({0, 1}, {2, 3})
    with pytest.raises(ValueError, match="sentinel"):
        audit.fixed([0.5, 0.6, 0.9, 1], 2)
