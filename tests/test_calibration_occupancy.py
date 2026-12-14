"""Structural ambiguity, support nesting and evidence controls for archived component labels."""

from itertools import combinations

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_occupancy_mass as mass
from benchmarks.wrapped_angular.calibration_occupancy import point_checks
from benchmarks.wrapped_angular.calibration_occupancy_match import (
    MATCH, SHAPE_COUNT, TOTAL, assignments, coarse_labels, occupancy, operators,
)
from benchmarks.wrapped_angular.calibration_tilt import proposal


def test_order_resolves_covariances_or_propagates_all_compatible_assignments():
    shapes = np.array([[True, False, True], [True, True, False]])
    unique = assignments(np.ones((2, 2), dtype=bool), shapes)
    assert unique.number == 1 and unique.first == (0, 1)
    np.testing.assert_array_equal(unique.certain, shapes)
    trial = assignments(np.ones((2, 3), dtype=bool), shapes)
    brute = []
    for selected in combinations(range(3), 2):
        labels = np.zeros((3, 3), dtype=bool)
        labels[list(selected)] = shapes
        brute.append(labels)
    assert trial.number == len(brute)
    np.testing.assert_array_equal(trial.certain, np.all(brute, axis=0))
    np.testing.assert_array_equal(trial.possible, np.any(brute, axis=0))
    with pytest.raises(ValueError, match="compatible"):
        assignments(np.array([[False, True], [True, False]]), shapes)
    none = assignments(np.empty((0, 2), dtype=bool), np.empty((0, 3), dtype=bool))
    assert none.number == 1 and not none.possible.any()


def test_design_ambiguity_is_bounded_without_assigning_a_nearest_noise_level():
    selected = np.zeros(TOTAL, dtype=bool)
    selected[[1, SHAPE_COUNT+1, 2*SHAPE_COUNT+1]] = True
    groups = dict(design=np.array([0]), packet=np.array([0, 0]))
    distances = np.ones((1, 16))
    distances[0, :4] = [.1*MATCH, .9*MATCH, 2.*MATCH, 0.]
    # Candidate 3 agrees even better but was not part of the preliminary selection.
    classes, _, possible, row = occupancy(groups, np.array([1, 1]), np.ones(2, bool), selected, distances)
    assert row["assignment_product"] == "2" and not row["unique"]
    assert row["certain"] == 0 and row["possible"] == 2 and row["full_labels"] == 1
    np.testing.assert_array_equal(np.flatnonzero(possible), [0, 1])
    np.testing.assert_array_equal(classes[[1, SHAPE_COUNT+1, 2*SHAPE_COUNT+1, 3*SHAPE_COUNT+1]], [1, 1, 2, 7])
    assert classes[16*SHAPE_COUNT+1] == 8 and classes[64*SHAPE_COUNT+1] == 9


def test_isotropic_aliases_and_noise_are_removed_only_at_the_required_levels():
    groups = np.array([0, 1, 15, 16, 64])
    regional, transport = coarse_labels(groups, np.array([49, 343, 637, 49, 49]))
    assert len(set(regional)) == 3 and len(set(transport)) == 2
    a, b = coarse_labels(np.zeros(3), np.array([1, 295, 589]))
    assert len(set(a)) == len(set(b)) == 3


def test_posterior_covariance_and_completed_reading_gain_are_distinct_controls():
    b = np.array([[1., 1.], [0., 2.], [1., 0.]])
    k = b @ b.T+np.diag([1., 2., 3.])
    c, h, err = operators(b, k)
    expected = np.linalg.inv(np.eye(2)+b.T @ np.diag([1., .5, 1./3.]) @ b)
    np.testing.assert_allclose(c, expected, atol=1.e-14)
    np.testing.assert_allclose(h, b.T @ np.linalg.inv(k), atol=1.e-14)
    assert err < 1.e-14
    # Representing all readings with the opposite sign gives equal covariance and different H.
    other, gain, _ = operators(-b, k)
    np.testing.assert_allclose(c, other)
    np.testing.assert_allclose(h, -gain)


def test_point_cutoff_and_complete_probability_ledger_use_distinct_targets():
    weights = np.array([.6, .2, .1, .07, .03])
    classes = np.array([0, 0, 2, 3, 9], dtype=np.uint8)
    data = mass.ledger(np.log(weights), classes, (3, 2), None, 0)
    rows, constraints = mass.estimates(data, False)
    expected = {"first": .03, "full": .2, "regional": .1, "transport": .03}
    for name, p in expected.items():
        assert rows[name]["lower"] == rows[name]["upper"] == pytest.approx(p)
    assert constraints["capacity_slots"] == pytest.approx(.1)
    assert constraints["capacity_occupied"] == pytest.approx(.2)
    # The point comparison uses a strict threshold inside the original screen.
    values = np.array([1.-1.e-8, 1.e-8, 0.])
    control = point_checks(values, np.array([True, True, False]), np.array([0, 2, 9]), np.array([1.]))
    assert control["independent_count"] == 1 and not control["sorted_weight_error"]
    assert control["between_assignments"] and control["closest_threshold"] == 0.


def test_two_ambiguous_indices_keep_their_mass_in_an_interval():
    weights = np.array([.6, .25, .1, .05])
    classes = np.array([0, 1, 1, 9], dtype=np.uint8)
    rows, _ = mass.estimates(mass.ledger(np.log(weights), classes, (2, 2), None, 0), False)
    assert rows["full"]["estimate_min"] == pytest.approx(.05)
    assert rows["full"]["estimate_max"] == pytest.approx(.40)


def test_every_bin_and_stratum_is_replayed_with_a_known_constant_likelihood(monkeypatch):
    monkeypatch.setattr(mass, "BINS", 64)
    p = proposal(np.full((3, 1), -np.inf), np.zeros((3, 1)), np.zeros((1, 1)))
    labels = np.array([0, 0, 9], dtype=np.uint8)
    arrays = mass.ledger(np.log([.4, .5, .1]), labels, (2, 2), [p], 1)
    arrays["category"] = labels
    rows, stats = mass.estimates(arrays, True)
    assert stats["draws"] == 128 and stats["positive_strata"] == 2
    assert rows["full"]["lower"] < .1 < rows["full"]["upper"]
    assert rows["full"]["estimate_min"] == pytest.approx(.1)
    arrays["component"][0, -1] = 2
    with pytest.raises(ValueError, match="stratum"):
        mass.estimates(arrays, True)


def test_extreme_ratios_keep_log_estimates_and_allow_vacuous_intervals(monkeypatch):
    monkeypatch.setattr(mass, "BINS", 12)
    labels = np.array([0, 9], dtype=np.uint8)
    arrays = mass.ledger(np.log([.6, .4]), labels, (1, 1), None, 2)
    arrays["category"] = labels
    arrays["component"] = np.repeat(np.arange(2)[:, None], 12, axis=1)
    arrays["log_ratio"] = np.repeat(np.array([-1000., -2000.])[:, None], 12, axis=1)
    rows, counts = mass.estimates(arrays, True)
    assert rows["full"]["lower"] == 0. and rows["full"]["upper"] == 1.
    assert rows["full"]["log_estimate_min"] == pytest.approx(-1000.+np.log(.4/.6))
    assert counts["ratio_underflows"] == 24 and counts["capacity_slots"] == 0.
