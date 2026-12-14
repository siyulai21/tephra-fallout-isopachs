"""Strict thresholds, same-law witnesses and failure states, using manufactured probabilities."""

from dataclasses import replace

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_kostenki_unscreened_report as r


def result(low, high):
    a, b = np.asarray(low), np.asarray(high)
    return r.method.Limits((a+b)/2., a, b, np.zeros(4), float(r.method.PAIRS), 1.e-15)


def test_reported_criterion_is_strict_and_rounding_has_a_separate_witness():
    a = np.array([.03, .028, .001, .01])
    b = a+.001
    rounding, primary = r.decisions(a, b)
    assert rounding["all_averages"] == primary["all_averages"] == "depends"
    assert rounding["single_upper"] < .025
    assert rounding["across_rounding"] == "unresolved"
    b[3] = .0249
    rounding, primary = r.decisions(a, b)
    assert rounding["all_averages"] == "unresolved" and primary["all_averages"] == "depends"
    a[1] = .025
    assert r.decisions(a, b)[1]["all_averages"] == "unresolved"
    assert r.classify(0., .025) == r.classify(.975, 1.) == "unresolved"
    assert r.classify(.08, .97) == "covered"
    assert r.classify(.99, 1.) == "low"
    assert r.classify(.001, .024) == "high"


def test_single_comparison_and_aggregate_signs(monkeypatch):
    item = result([.021, .02, .003, .01], [.022, .021, .005, .012])
    baseline = np.array([[.022, .023], [.023, .026], [.0015, .002], [.008, .012]])
    monkeypatch.setattr(r.method, "invert", lambda _: item)
    out, error = r.compare({}, baseline)
    assert error < 1.e-10
    assert [record["sign"] for record in out["comparisons"]] == [
        "unresolved", "negative", "positive", "unresolved"]
    assert out["decisions"][0]["across_rounding"] == "high"
    assert out["decisions"][1]["single_status"] == "high"
    assert len(out["planning"]) == 9


def test_zero_denominator_monotonicity_and_empty_intersection(monkeypatch):
    good = result([.01, .01, 0., .002], [.02, .02, .003, .012])
    for changed, pattern in (
        (replace(good, denominator=0.), "denominator"),
        (replace(good, denominator=.1*r.method.PAIRS), "sensitivity"),
        (replace(good, mean=np.array([.01, .02, .001, .008])), "Nonmonotone"),
        (replace(good, upper=np.array([.02, .01, .003, .001])), "intersection"),
        (replace(good, lower=np.array([.01, .01, 0., .025])), "intersection"),
    ):
        monkeypatch.setattr(r.method, "invert", lambda _: changed)
        with pytest.raises(ValueError, match=pattern):
            r.compare({}, np.zeros((4, 2)))
