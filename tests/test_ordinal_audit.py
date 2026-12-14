"""Independent arithmetic checks of the four-level synthetic footprint archive."""

from fractions import Fraction as Q
from math import log

import pytest

from benchmarks.wrapped_angular import ordinal_audit as a


def test_tied_value_and_zero_at_the_previous_threshold():
    levels = [log(0.5), log(1), log(8), log(32)]
    weights = [0.5, 1, 2, 4]
    result = a.area_table(weights, levels, ([1, 2, 3, 4], [0, 0, 0, 0], [4, 4, 4, 4]))
    for i, level in enumerate(a.LEVELS):
        truth = sum(map(Q, weights[i:]))
        assert result["censored", level].iou == 1
        assert result["inspected", level].iou == truth / sum(map(Q, weights))
        assert result["capped", level] == (0, 0, truth)
        assert result["capped", level].iou == 0
    with pytest.raises(ValueError, match="No union"):
        _ = a.Area(0, 0, 0).iou


def test_dyadic_areas_count_an_overlap_lost_by_float_addition():
    tiny = 2.0 ** (-901)
    huge = 2.0**601
    result = a.area_table([huge, tiny], [5.0, 5.0], ([4, 4], [4, 0], [0, 0]))
    q = result["capped", 32].iou
    assert q == Q(2**1502, 1 + 2**1502)
    assert float(q) == 1 and q < 1
    # Roundoff cannot turn an exact tie into a sign.
    assert a.pairs([Q(7, 10) - Q(8, 10), Q(9, 10) - Q(8, 10)]) == (0,)
    with pytest.raises(ValueError):
        a.verify_value({"change": "1e-30"}, "change", Q(0))


@pytest.mark.parametrize(
    "weight,tier,truth",
    [(0.0, 1, 5.0), (-1.0, 1, 5.0), (1.0, 5, 0.0), (1.0, -1, 0.0), (1.0, 0, float("nan"))],
)
def test_invalid_weight_or_class(weight, tier, truth):
    with pytest.raises(ValueError):
        a.area_table([weight], [truth], ([0], [0], [tier]))


def test_means_cannot_be_replaced_by_pooled_areas():
    # In one trial event is perfect on a small truth and cap misses a singleton.
    # In another event misses some of a large truth, cap is exact.
    def block(n, u, v):
        return {("censored", 1): a.Area(Q(n - u), Q(0), Q(u)), ("capped", 1): a.Area(Q(n - v), Q(0), Q(v))}

    scores = {("a", 0): block(1, 0, 1), ("b", 0): block(100, 2, 0)}
    equal, pool, extra, miss = a.aggregate(scores, "capped", 1, [0], ("a", "b"))
    assert (equal, pool, extra, miss) == (Q(49, 100), Q(-1, 101), 0, Q(1, 2))
    with pytest.raises(ValueError, match="Missing shift"):
        a.pairs([equal])


def test_incomplete_or_changed_archive(tmp_path):
    (tmp_path / "ordinal.zip").write_bytes(b"synthetic placeholder")
    with pytest.raises(ValueError, match="Unexpected edition"):
        a.read_archive(tmp_path)


def test_all_nominal_comparisons():
    result = a.read_archive(a.ROOT)
    assert len(result) == 216
    a.verify(a.ROOT, result)
    one = a.summary(result, "capped", 1)
    assert one["flip_pair"] == one["flip_shift"] == 7
    assert one["flip_resolution"] == 1 and one["new_opposite_old"] == 5
    assert all(x < 0 for x in one["means"] + list(one["pair_range"]))
    high = a.summary(result, "capped", 32)
    assert high["flip_pair"] == high["flip_shift"] == high["flip_resolution"] == 0
    assert Q(84, 1000) < high["means"][-1] < Q(86, 1000)
    assert all(x > 0 for x in high["means"] + list(high["pair_range"]))
    assert a.summary(result, "inspected", 32)["flip_pair"] == 4
