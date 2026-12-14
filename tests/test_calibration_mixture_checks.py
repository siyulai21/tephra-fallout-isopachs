"""Manufactured end-to-end proposal, replay and nesting tests."""

from copy import deepcopy
from math import exp

import pytest

from benchmarks.wrapped_angular.calibration_mixture_bounds import Problem
from benchmarks.wrapped_angular.calibration_mixture_checks import classification, nested, trace
from benchmarks.wrapped_angular.calibration_mixture_solver import solve


@pytest.fixture(scope="module")
def study():
    radii = (1, 5, 10, 40)
    targets = [format(12.*exp(-r/40.), ".15g") for r in radii]
    problem = Problem.parse(radii, targets, ".05", 300)
    runs = solve(problem)
    return problem, runs


def test_replay_classification_and_damage(study):
    p, original = study
    result, atoms = trace(p, original)
    assert atoms and result["status"] == "feasible" and result["minimum"] and result["maximum"]
    assert classification(dict(true_km3=0., generating_law=False), result) == "below"
    assert classification(dict(true_km3=50000., generating_law=False), result) == "above"
    assert classification(dict(true_km3=1.2, generating_law=True), result) == "attainable"
    with pytest.raises(ValueError, match="Known volume"):
        classification(dict(true_km3=50000., generating_law=True), result)
    damaged = deepcopy(original)
    damaged[0]["history"][-1]["proposal"]["coefficients"][0] = "1e6"
    with pytest.raises(ValueError, match="Changed continuum"):
        trace(p, damaged)
    damaged = deepcopy(original)
    damaged[0]["history"][-1]["support"]["margin_cm"] = "-100"
    with pytest.raises(ValueError, match="Changed measure"):
        trace(p, damaged)
    damaged = deepcopy(original)
    damaged[1]["status"] = "unresolved"
    with pytest.raises(ValueError, match="classification"):
        trace(p, damaged)
    with pytest.raises(ValueError, match="Missing second"):
        trace(p, original[:1])


def test_nested_opportunities_and_all_examples(study):
    p, original = study
    check, examples = trace(p, original)
    loose = Problem.parse(p.radii[:-1], p.targets[:-1], ".10", 3000)
    second = trace(loose, solve(loose))
    cases = dict(a=(p, check, examples), b=(loose, *second))
    rows = list(nested(cases))
    assert rows == [dict(tight="a", loose="b", examples=len(examples), minimum=True, maximum=True)]
    second[0]["min_dual"] = "50000"
    with pytest.raises(ValueError, match="Minimum"):
        list(nested(cases))


def test_excluded_and_numerically_open_cases():
    p = Problem.parse((3, 5), (1, 2), ".005", 0)
    result = solve(p)
    check, atoms = trace(p, result)
    assert not atoms and check["status"] == "excluded"
    assert classification(dict(true_km3=12., generating_law=False), check) == "unavailable"
    with pytest.raises(ValueError, match="known feasible"):
        classification(dict(true_km3=12., generating_law=True), check)
    assert result[0]["history"][0]["status"] != 0
    first = dict(direction="minimum", status="unresolved", history=result[0]["history"][:1])
    second = deepcopy(first)
    second["direction"] = second["history"][0]["kind"] = "maximum"
    other, empty = trace(p, [first, second])
    assert not empty and other["status"] == "unresolved"
