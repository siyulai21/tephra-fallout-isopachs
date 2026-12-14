"""Synthetic fail-closed controls for the one-fold forecast comparison."""

from copy import deepcopy
import pytest

from benchmarks.wrapped_angular import calibration_borshchevo_fold as fold


def test_disjoint_exact_order_and_fit_identity():
    rows = list(range(1, 221))
    test = list(range(100, 155))
    train = rows[:99]+rows[154:185]
    registered = dict(train=train, test=test, fit=dict(training_rows=train))
    assert fold.order(rows, train, test, registered) == list(range(186, 221))
    with pytest.raises(ValueError, match="order"):
        fold.order(rows, train[::-1], test, registered)
    with pytest.raises(ValueError, match="order"):
        fold.order(rows, train, test[::-1], registered)
    with pytest.raises(ValueError, match="Contaminated"):
        fold.order(rows, train[:-1]+[122], test, registered)
    with pytest.raises(ValueError, match="counts"):
        fold.order(rows, train[:-1]+[1], test, registered)
    with pytest.raises(ValueError, match="order"):
        fold.order(rows, train, test, {**registered, "fit": dict(training_rows=train[::-1])})


@pytest.mark.parametrize("key,value", [("seed", 176990), ("seed", 176989.), ("power", 13),
                                       ("error", 1.e-6), ("error", float("nan")), ("flag", 1)])
def test_nested_diagnostics_match_counts_and_flags_exactly(key, value):
    original = {"iterations": [dict(seed=176989, power=12, flag=True, error=1.e-9)]}
    replay = deepcopy(original)
    replay["iterations"][0]["error"] = 2.e-9
    fold.same(replay, original)
    replay["iterations"][0][key] = value
    with pytest.raises(ValueError, match=key):
        fold.same(replay, original)


def test_heldout_order_and_log_median_tolerance():
    table = [dict(row_id=i, kind="point", log_score=-1., primary_median_cm=1.e-7, bed_median_cm=2.e-8,
                  cdf=.625) for i in range(55)]
    alternative = deepcopy(table)
    alternative[5]["cdf"] += 8.e-10
    assert len(fold.compare(alternative, table)) == 55
    with pytest.raises(ValueError, match="order"):
        fold.compare(table[::-1], table)
    for key, value in (("cdf", .625000002), ("bed_median_cm", 2.000001e-8), ("primary_median_cm", 0.),
                       ("log_score", -1.0001), ("kind", "upper")):
        alternative = deepcopy(table)
        alternative[5][key] = value
        with pytest.raises(ValueError):
            fold.compare(alternative, table)
