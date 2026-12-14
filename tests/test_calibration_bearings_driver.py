"""Synthetic controls for equal-budget comparisons and a standalone arithmetic replay."""

import json

import pytest

from benchmarks.wrapped_angular import calibration_bearings_driver as driver
from benchmarks.wrapped_angular import calibration_minimax_report as earlier
from benchmarks.wrapped_angular.calibration_bearings import roster


def test_all_required_comparisons_and_unresolved_designs():
    series = {name: dict(target=True, ratio_lower="1.1", ratio_upper="1.10001") for name in roster()}
    nested, paired = driver.contrasts(series)
    assert len(paired) == 48 and len(nested) == 249
    assert all(j["smaller"] == "overlap" for j in paired)
    series[next(iter(series))] = dict(target=False)
    _, paired = driver.contrasts(series)
    assert sum(j["smaller"] == "unresolved" for j in paired) == 2


def test_unchanged_isotropic_designs_and_inconsistent_parent(tmp_path):
    rows = [dict(key=k, target="True", ratio_lower="1.1", ratio_upper="1.10001")
            for k in earlier.roster()]
    path = tmp_path/"conditions.csv"
    path.write_bytes(driver.table(rows))
    receipt = dict(inputs=dict(registered=earlier.REGISTERED), files={path.name: driver.digest(path)})
    (tmp_path/"receipt.json").write_text(json.dumps(receipt))
    series = {name: dict(target=True, ratio_lower="1.1", ratio_upper="1.10001") for name in roster()}
    checks, _ = driver.controls(series, tmp_path)
    assert len(checks) == 4 and all(item["result"] == "overlap" for item in checks)
    series[checks[0]["key"]].update(ratio_lower="1.5", ratio_upper="1.50001")
    with pytest.raises(ArithmeticError, match="Disjoint"):
        driver.controls(series, tmp_path)


def test_interrupted_search_has_no_angular_claim():
    name, design = next(iter(roster().items()))
    item = dict(design=design.definition(), stop="manufactured", history=[], adverse=[],
                cpu_seconds=0., checks=dict(target=False))
    summary, estimates = driver.one(name, design, item)
    assert not estimates and not summary["target"]
    assert driver.signature()["registered"] == driver.REGISTERED
