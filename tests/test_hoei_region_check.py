"""Replicate the two post hoc weighting conventions and check the boundary."""

import pytest

from benchmarks import hoei_region_check as audit


def test_companions_and_exclusion_rules():
    rows = audit.rows("results/predictions.csv")
    folds = audit.rows("folds.csv")
    data = audit.read_design(rows, folds)
    a, b = "core", "release-at-opening"
    out = [audit.summarize(*data, a, b, k) for k in (None, *audit.REGIONS)]
    assert [r[0] for r in out] == [59, 48, 42, 43, 42]
    assert [r[1] for r in out] == [36, 31, 24, 22, 30]
    assert [r[2] for r in out] == pytest.approx(
        [0.010986, -0.002670, 0.017335, 0.036793, -0.005592], abs=5.1e-7
    )
    partial = [audit.summarize(*data, a, b, k, False) for k in audit.REGIONS]
    assert [r[0] for r in partial] == [48, 42, 45, 44]
    assert [r[2] for r in partial] == pytest.approx([-0.002670, 0.017335, 0.038006, -0.008371], abs=5.1e-7)
    assert all(audit.summarize(*data, p, "release", k)[2] < 0 for p in (a, b) for k in audit.REGIONS)


def test_catch_leaked_exposure_in_another_region():
    folds = audit.rows("folds.csv")
    f = next(r for r in folds if r["panel"] == "core" and r["design"] == "geographic-2")
    assert "HO-A-031" in f["excluded"].split()
    assert "HO-A-033" in f["test"].split()
    f["training"] += " HO-A-031"
    f["n_train"] = str(int(f["n_train"]) + 1)
    with pytest.raises(ValueError, match="Connected"):
        audit.read_design(audit.rows("results/predictions.csv"), folds)
