"""Exhaustive small-label checks for the field-family TV optimization."""

from itertools import product

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_variation import (
    LEVELS, SIZE, aggregate, compare, labels, optimize, packet_law, subsets, upper_totals,
)


def log(p):
    with np.errstate(divide="ignore"):
        return np.log(p)


def brute(lower, upper, envelope, mass):
    best = 0.
    for mask in product((False, True), repeat=len(lower)):
        keep = np.array(mask)
        low, high = lower[keep].sum(), upper[~keep].sum()
        if low+high == 0.:
            continue
        for event in product((False, True), repeat=len(mass)):
            inside = np.array(event)
            removed = envelope[keep][:, ~inside].sum()
            difference = max(0., low-removed)/(low+high)-mass[inside].sum()
            best = max(best, difference)
    return best


def test_strict_subset_improvement_and_direct_witness():
    envelope = np.array([[1., 0.], [0., .7]])
    true = np.array([.3, .7])
    packet = np.array([1., 0.])
    result = optimize(log(true), log(true), log(envelope), packet)
    assert result["mask"] == 2 and result["all_strata"] < 1.e-14
    assert result["lower"] == pytest.approx(.7)
    assert result["witness_lower"] == pytest.approx(.7) and result["witness_packet"] == 0.
    np.testing.assert_allclose(np.exp(subsets(log(true))), [0., .3, .7, 1.])


def test_every_small_subset_and_label_event_including_zeros_and_mixed_limits():
    rng = np.random.default_rng(453831)
    for i in range(20):
        envelope = rng.random((4, 6))
        envelope[envelope < .36] = 0.
        truth = envelope*rng.random(envelope.shape)
        lower = truth.sum(axis=1)*rng.random(4)
        upper = (envelope+truth).sum(axis=1)/2.
        mass = rng.dirichlet(np.ones(6))
        mass[:i % 6] = 0.
        mass /= mass.sum()
        result = optimize(log(lower), log(upper), log(envelope), mass)
        assert result["lower"] == pytest.approx(brute(lower, upper, envelope, mass), abs=1.e-13)
        actual = .5*np.abs(mass-truth.sum(axis=0)/truth.sum()).sum()
        assert result["lower"] <= actual+1.e-13


def test_direct_point_tv_and_angular_power_missing_under_occupied_transport():
    # Both transport labels are represented, but the second power is absent in both.
    mass = np.array([.3, 0., .7, 0.])
    evidence = np.array([[.1, .2, 0., 0.], [0., 0., .1, .6]])
    exact = log(evidence.sum(axis=1))
    study = compare(exact, exact, log(evidence), mass, 0., False)
    assert study["transport"]["lower"] < 1.e-14
    assert study["transport-power"]["lower"] == pytest.approx(.8)
    assert study["transport-power"]["exact_point_tv"] == pytest.approx(.8)
    assert study["transport"]["vs_tail"] == "at-or-below"
    study = compare(exact, exact, log(evidence), mass, 0., True)
    assert study["transport"]["vs_tail"] == "open"


def test_disjoint_unoccupied_transport_stratum_and_fine_resolution_domination():
    lower, upper = log([.05, .20]), log([.10, .30])
    envelope = log([[0., 0., .2, .8], [.45, .25, 0., 0.]])
    mass = np.array([.9, .1, 0., 0.])
    support = .05/(.05+.30)
    study = compare(lower, upper, envelope, mass, support, True)
    assert study["transport"]["lower"] == pytest.approx(support)
    assert study["transport-power"]["lower"] >= support-1.e-14
    with pytest.raises(ValueError, match="Non-nested"):
        compare(lower, upper, envelope, mass, support+.01, True)


def test_vacuous_masks_and_extreme_log_units_stay_finite():
    result = optimize(log([0., 0.]), log([0., .1]), log([[0., 0.], [.1, 0.]]), np.array([0., 1.]))
    assert result["lower"] == 0. and result["vacuous_masks"] == 2
    bounds = np.array([-12000., -12000., -np.inf])
    envelope = log([[.2, 0.], [0., .8], [0., 0.]])
    result = optimize(bounds, bounds, envelope, np.array([0., 1.]))
    assert result["lower"] == pytest.approx(.5)
    assert result["direct"] == pytest.approx(.5)


def test_packet_weights_use_repeated_labels_aliases_and_power_not_occurrence_frequency():
    records = dict(design=np.array([0, 1, 2, 3, 4]),
                   packet=np.array([0, 0, 2, 1, 3, 4, 4]),
                   shape=np.array([0, 294, 588, 0, 294, 0, 2]),
                   positive=np.array([True, True, True, True, True, True, False]))
    weights = np.array([.1, .01, .01, .04, .04, .8, 0.])
    q = packet_law(records, weights)
    assert len(q) == SIZE and np.count_nonzero(q) == 3
    np.testing.assert_allclose(q[[0, 1, 1764]], [.12, .08, .8])
    _, coarse = aggregate(np.zeros((1, SIZE)), q, LEVELS[0])
    assert np.count_nonzero(coarse) == 2
    np.testing.assert_allclose(coarse[[0, 882]], [.2, .8])
    with pytest.raises(ValueError, match="weights"):
        packet_law(records, weights*2.)


def test_all_mean_templates_collapse_only_the_registered_isotropic_duplicates():
    index = np.arange(225792)
    fine = labels(*divmod(index, 882))
    assert np.unique(fine).size == 6960 and np.unique(fine//2).size == 3480
    strata = (np.arange(225792) // 311) % 10
    logs = upper_totals(np.full(len(index), -15000.), strata, 10)
    sums = np.zeros_like(logs)
    np.add.at(sums, (strata, fine), 1./len(index))
    np.testing.assert_allclose(np.exp(logs), sums, rtol=1.e-11, atol=1.e-17)
