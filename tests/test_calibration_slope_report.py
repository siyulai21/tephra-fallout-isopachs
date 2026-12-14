"""Small offline controls. The 20 fixed designs are only inventoried here."""

from fractions import Fraction as Q

import pytest

from benchmarks.wrapped_angular import calibration_slope_report as driver
from benchmarks.wrapped_angular.calibration_minimax import Survey
from benchmarks.wrapped_angular.calibration_slopes import Problem, verify

SURVEY = Survey("toy", (1, 2), 100, Q(1, 20), Q(0))


def test_design_counts_and_nested_contradiction_without_search():
    cases = driver.designs()
    assert len(cases) == len(driver.prior()) == 20
    assert driver.signature()["settings"]["precision"] >= 48
    low = dict(target=True, ratio_lower="1.2", ratio_upper="1.22",
               factor_lower="1.09", factor_upper="1.11")
    high = dict(target=True, ratio_lower="1.4", ratio_upper="1.43",
                factor_lower="1.18", factor_upper="1.2")
    mock = dict.fromkeys(cases, low)
    assert len(list(driver.primary.nesting(cases, mock))) == 80
    assert len(list(driver.primary.eight(cases, mock))) == 12
    assert driver.compare("test", low, high)["comparison"] == "strict"
    with pytest.raises(ArithmeticError, match="nesting"):
        driver.compare("test", high, low)


def test_incomplete_trace_requires_a_reason_and_supplies_no_result():
    candidate = dict(survey=SURVEY.definition(), history=[])
    with pytest.raises(ArithmeticError, match="Missing"):
        driver.replay(SURVEY, candidate)
    candidate.update(search_error="manufactured interruption")
    assert driver.replay(SURVEY, candidate)["summary"] == {"target": False}


def test_offline_trace_requires_unchanged_witness_and_exact_search_grid():
    trial = dict(trial="1.2", objective="0.04", switches=["1/2"])
    result = verify(Problem.from_survey(SURVEY), trial["switches"])
    record = dict(survey=SURVEY.definition(), history=[trial]*(driver.ROUNDS+2), checks=result)
    assert driver.replay(SURVEY, record) == result
    trial["switches"] = ["1/3"]
    with pytest.raises(ArithmeticError, match="Off-grid"):
        driver.replay(SURVEY, record)
    trial["switches"] = ["1/4"]
    with pytest.raises(ArithmeticError, match="Altered"):
        driver.replay(SURVEY, record)


def test_early_search_error_keeps_completed_trials(monkeypatch):
    from benchmarks.wrapped_angular import calibration_slope_search as solver

    def fail_after_one(problem, trial):
        if trace:
            raise ArithmeticError("manufactured")
        return solver.Decimal("1.2"), ["1/2"]

    trace = []
    monkeypatch.setattr(solver, "maximize", fail_after_one)
    with pytest.raises(ArithmeticError, match="manufactured"):
        solver.search(Problem.from_survey(SURVEY), trace=trace)
    assert len(trace) == 1 and trace[0]["switches"] == ["1/2"]
