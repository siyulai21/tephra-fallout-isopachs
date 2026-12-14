"""Synthetic checks of the registered roster, nesting and unresolved arithmetic."""

from io import BytesIO
import json
from zipfile import ZipFile

import pytest

from benchmarks.wrapped_angular import calibration_minimax as bounds
from benchmarks.wrapped_angular import calibration_minimax_report as reporter
from benchmarks.wrapped_angular import calibration_minimax_solver as search


def family():
    return {name: dict(target=True, ratio_lower="1.2", ratio_upper="1.3")
            for name in bounds.roster()}


def test_all_fixed_equal_count_contrasts_and_failed_solver_handling():
    cases = bounds.roster()
    values = family()
    assert len(list(reporter.eight(cases, values))) == 48
    assert all(item["difference"] == "overlap" for item in reporter.nesting(cases, values))
    missing = next(key for key in cases if key.startswith("nearby-"))
    values[missing] = dict(target=False)
    items = list(reporter.eight(cases, values))
    assert sum(item["smaller_worst_ratio"] == "unresolved" for item in items) == 2


def test_unresolved_proposal_preserved_and_offline_source_checked():
    key, survey = next(iter(bounds.roster().items()))
    record = dict(survey=survey.definition(), history=[], search_error="example failure",
                  identity=search.identity(), cpu_seconds=0)
    record["checks"] = bounds.audit(survey, record)
    with ZipFile(BytesIO(), "w") as file:
        file.writestr(key+".json", json.dumps(record))
        _, row, rule = reporter.one_case(file, key, survey)
    assert not rule and not row["target"] and row["logged_solves"] == 0
    assert "example failure" in row["search_error"] and "ratio_upper" not in row
    record["identity"]["protocol"] = "wrong"
    with pytest.raises(ArithmeticError, match="registered"):
        reporter.check_source(record["identity"])


def test_incomplete_archive_requires_all_designs(tmp_path):
    with pytest.raises(ArithmeticError, match="Wrong design"):
        reporter.package(tmp_path, tmp_path/"candidate.zip")
    with ZipFile(tmp_path/"partial.zip", "w") as file:
        file.writestr("foreign.json", "{}")
    with pytest.raises(ArithmeticError, match="roster"):
        reporter.replay(tmp_path/"partial.zip")


def test_factor_table_does_not_assign_zeros_to_missing_designs():
    from benchmarks.wrapped_angular.calibration_minimax_plot import inventory

    rows = [dict(key=name, target="True", factor_lower="1.2", factor_upper="1.20001")
            for name in bounds.roster()]
    rows[0] = dict(key=rows[0]["key"], target="False")
    assert list(inventory(rows).values()).count(None) == 1
    with pytest.raises(ArithmeticError, match="Missing"):
        inventory(rows[1:])
    with pytest.raises(ArithmeticError, match="Duplicate"):
        inventory(rows+[rows[-1]])
