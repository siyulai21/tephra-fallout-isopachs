"""Attainability controls for all-label Gaussian residual events."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from benchmarks.wrapped_angular.enco_overlap import TOL, Weights, variation
from benchmarks.wrapped_angular.enco_residual import (
    MARGIN, close_logs, compare, distance, log_difference, witness,
)
from benchmarks.wrapped_angular.enco_residual_checks import controls


def exact(*mass):
    logs = np.log(mass)
    return Weights.from_logs(logs, logs)


def test_conditional_residual_integrals_and_specific_event_counterexample():
    records = controls()
    assert {k: len(v) for k, v in records.items()} == {
        "conditional": 32, "controls": 7, "control_sizes": 29, "control_prices": 15,
    }
    assert max(row["error"] for row in records["conditional"]) < 1.e-11
    results = {row["example"]: row for row in records["controls"]}
    single = results["shift"]
    assert single["source_alone"] == "insufficient"
    assert single["y_event"] == pytest.approx(.01)
    assert .09236 < single["attainable"] <= single["x_event"] < .09237
    assert results["zero"]["source_alone"] == "sufficient"
    assert results["mixed"]["attainable"] > results["mixed"]["label_exact"]+.007
    assert results["ties"]["attainable"] == pytest.approx(.57, abs=1.e-9)
    assert results["tail"]["log_attainable"] == pytest.approx(
        np.log(ndtr(ndtri(1.e-250)+.5)), abs=1.e-8)
    for row in results.values():
        assert row["source"] <= row["limit"]
        assert row["attainable"] <= row["threshold_control"]+1.e-15
        assert row["label_upper"] >= row["label_exact"]-1.e-14
        assert row["attainable"] >= row["state_upper"]-TOL


@pytest.mark.parametrize("budget", [.0001, .04, .39, .99])
def test_positive_shifts_against_exact_likelihood_ratio_root(budget):
    p, q = np.array([.2, .4, .4]), np.array([.33, .55, .12])
    d = np.array([.1, 1.6, .03])
    # Given shift d and realized residual X, log LR = log(q/p)+dX-d²/2.
    def cut(t):
        return (t-np.log(q/p))/d+.5*d

    root = brentq(lambda t: p@ndtr(-cut(t))-budget, -100., 100.)
    exact_target = q@ndtr(d-cut(root))
    result, details = witness(exact(*p), exact(*q), d, budget)
    assert result["bracketed"] and {row["proposal"] for row in details} == {"zero", "one", "left", "right"}
    assert result["source"] == pytest.approx((1.-MARGIN)*budget, abs=1.e-13)
    assert exact_target-1.e-9 < result["attainable"] < exact_target+1.e-14


def test_tail_underflow_changes_proposals_only():
    # A budget below the searched positive-size range uses an explicit
    # mixture with the zero candidate. Its lower bound may be weak.
    p = exact(1.)
    r = np.nextafter(0., 1.)
    event, details = witness(p, p, [4.], r)
    assert not event["bracketed"] and event["feasible"] == "zero"
    assert event["log_source"] < np.log(r) < event["log_attainable"]
    assert event["source"] <= r and np.isfinite(event["log_other_weight"])
    assert details[0]["log_source"] == -np.inf


def test_true_intervals_contain_all_weight_perturbations():
    lo, hi = np.log([.18, .77]), np.log([.23, .82])
    p, q = (Weights.from_logs(a, b) for a, b in ((lo, hi), (lo[::-1], hi[::-1])))
    small, large = np.array([.4, .2]), np.array([.6, .8])
    old = variation(p, q, large, point=False)
    new = distance(p, q, small, old, point=False)
    lower, _ = witness(p, q, small, .025)
    for a in (.18, .21, .23):
        for b in (.77, .80, .82):
            x, y = exact(a, 1.-a), exact(b, 1.-b)
            truth = variation(x, y, small, point=True)
            assert new["state_lower"] <= truth["state_low"]+TOL <= new["state_upper"]+2.*TOL
            actual, _ = witness(x, y, small, .025)
            assert lower["attainable"] <= actual["attainable"]+TOL


def test_decision_band_and_guards():
    p = exact(.25, .75)
    result, _, _ = compare(p, p, np.zeros(2), .025, 0., .025, point=True)
    assert result["source_alone"] == "unresolved" and not result["exceeds_labels"]
    for invalid in ([-.01, .5], [np.nan, .5], [.5], [.5, np.inf]):
        with pytest.raises(ValueError):
            witness(p, p, invalid, .01)
    for wrong in (replace(p, low=p.low+1.), replace(p, high=p.high-1.)):
        with pytest.raises(ValueError):
            witness(p, wrong, [.1, .5], .01)
    for r in (-.1, 1.01, np.nan):
        with pytest.raises(ValueError):
            witness(p, p, [.1, .5], r)
    with pytest.raises(ArithmeticError):
        compare(p, p, [.1, .5], .01, 0., 0., point=True)
    with pytest.raises(ValueError):
        log_difference(-1., -1.)
    for value in (np.nan, np.inf):
        with pytest.raises(ArithmeticError):
            close_logs(value, value)
    close_logs(-np.inf, -np.inf)
