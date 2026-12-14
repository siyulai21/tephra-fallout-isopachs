"""Replay signed assignments and distinguish archived, numerical and sampled controls."""

from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.calibration_occupancy_match import (
    SHAPE_COUNT, TOTAL, occupancy,
)
from benchmarks.wrapped_angular.calibration_occupancy_report import compare, replay_support


def test_assignment_replay_checks_raw_indices_and_does_not_accept_relabelled_support():
    signed = np.zeros(TOTAL, bool)
    signed[[1, 5, SHAPE_COUNT+1, SHAPE_COUNT+2]] = True
    arrays = dict(design=np.array([0, 0]), packet=np.array([0, 1, 0, 1]), positive=np.ones(4, bool),
                  selected=signed, shape=np.array([1, 2, 5, 1]), distances=np.zeros((2, 16)))
    classes, _, allowed, result = occupancy(arrays, arrays["shape"], arrays["positive"], signed, arrays["distances"])
    arrays.update(category=classes, compatible=allowed)
    expected = np.asarray([[0, 1], [1, 2], [0, 5], [1, 1]], dtype="<i8")
    result.update(assignment_sha256=sha256(expected.tobytes()).hexdigest(), first_count=4,
                  slots=4, positive_each=[4], occupied_each=[4], order_excess=[0.])
    assert result["unique"] and result["full_labels"] == 4
    replay_support(arrays, result, False)
    broken = dict(result, assignment_sha256="relabelled")
    with pytest.raises(ValueError, match="identity"):
        replay_support(arrays, broken, False)
    damaged = dict(arrays, category=arrays["category"].copy())
    damaged["category"][0] = 0
    with pytest.raises(AssertionError):
        replay_support(damaged, result, False)


def test_first_interval_overlap_does_not_replace_independent_control():
    previous = pd.DataFrame([dict(survey="case", input_sha256="a", canonical_sha256="b", selected=47,
                                  effective="model", lower_loss=.005, upper_loss=.015)]).set_index("survey")
    ref = dict(input_sha256="a", canonical_sha256="b", bounds=3, archived_selected=47,
               archived_retained=.99999, archived_effective="model", archived_proposed=TOTAL)
    results = dict(effective="model", first_count=47, product_retained=.99999, retained=36,
                   full_labels=23, covariance_check=1.e-13, order_excess=[], unique=False)
    first = dict(lower=.01, upper=.02)
    controls = {"case": {"control_loss": .015}}
    check = compare(first, {}, "case", results, ref, previous, controls, {}, {})
    assert check["status"] == "complete" and check["order_ok"] is None
    controls["case"]["control_loss"] = .009
    failed = compare(first, {}, "case", results, ref, previous, controls, {}, {})
    assert failed["earlier_overlap"] and not failed["first_reference_in_range"]
    assert failed["status"] == "check-failure"
