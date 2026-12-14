"""Separate source-row and numerical checks for the Calbuco comparison."""

import numpy as np
import pytest

from benchmarks.wrapped_angular import calbuco_qualifier_audit as audit


def test_public_rosters():
    report = audit.roster()
    assert report["rows"] == 4 * 205 + 2 * 207
    assert len(report["inputs"]) == 6
    assert len(set(report["inputs"].values())) == 6
    assert report["inner_km"] == pytest.approx(6.13284913, abs=1e-6)
    assert report["angular_sup"] == pytest.approx(.00034687641, abs=1e-10)
    assert report["shape_prior_tv"] == pytest.approx(.00002417391, abs=1e-10)


def test_log_tail_and_truncation():
    errors = audit.tails()
    assert len(errors) == 5
    assert max(abs(row["log_mass_error"]) for row in errors) < 1e-8
    assert max(row["probability_error"] for row in errors) < 1e-8


@pytest.mark.parametrize("correlated", [True, False])
def test_direct_integrated_event(correlated):
    report = audit.comparison(correlated)
    assert (report["screen_log_gap"] > .01) == correlated
    assert {d["seed"] for d in report["draws"]} == {176989, 817849}
    for row in report["draws"]:
        for key in ("mean_log_error", "log_evidence_error", "shape_error"):
            assert abs(row[key]) < .01


@pytest.mark.parametrize("column,value", [(0, .3), (1, .11), (2, -.11), (3, -.81), (3, .26)])
def test_completion_falsifiers(column, value):
    samples = np.tile([.35, -.5, .2, .1], (4096, 1))
    audit.check_completed(samples)
    samples[3129, column] = value
    with pytest.raises(ValueError):
        audit.check_completed(samples)

