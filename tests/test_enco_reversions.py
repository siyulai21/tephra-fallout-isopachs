"""Check the worst-block rule independently of numerical volume integration."""

from itertools import combinations
from math import fsum

import pytest

from benchmarks.wrapped_angular import enco_reversions as r


def test_exact_threshold_and_ties():
    gain = {4: 0.00075, 2: 0.00075, 10: 0.0001, 0: 0.00075}
    level = 0.023
    k, last, first, which = r.counts(gain, level)
    assert (k, which) == (2, 0)
    peaks = [max(level + fsum(items) for items in combinations(gain.values(), j)) for j in (k, k + 1)]
    assert peaks == pytest.approx([last, first])
    with pytest.raises(ValueError, match="Ambiguous"):
        r.counts(gain, r.TARGET - 0.0015)
    with pytest.raises(ValueError):
        r.counts({1: -0.4}, 0.02)
    with pytest.raises(ValueError):
        r.counts({1: 0.00001}, 0.01)


def test_block_partition():
    data = {0: 0.01, 1: 0.02, 882: 0.03, 883: 0.04}
    group = r.aggregate(data, {i: i // 882 for i in data})
    shape = r.aggregate(data, {i: i % 882 for i in data})
    assert group == pytest.approx({0: 0.03, 1: 0.07})
    assert shape == pytest.approx({0: 0.04, 1: 0.06})


def test_all_original_weights_and_transition():
    data, rows, order, cases = r.read_case()
    for case in cases:
        prefixes, out = r.evaluate(data, rows, order, case)
        assert prefixes == dict(shift=17, projection=21, combined=17)
        assert {k: v[0] for k, v in out.items()} == dict(label=3, group=1, shape=1)
        assert {k: v[3] for k, v in out.items()} == dict(label=160072, group=165, shape=430)
        assert all(last < r.TARGET < first for _, last, first, _ in out.values())
