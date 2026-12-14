"""Selection, complete denominators, near-degenerate probabilities and gains."""

import numpy as np
import pytest

from benchmarks.wrapped_angular.enco_sector_samples import select, summarize


def test_three_lists_keep_earliest_ties_without_duplicate_shapes():
    loga = np.zeros(6)
    old = np.log([[.9, .1], [.9, .1], [.5, .1], [.5, .1], [.9, .5], [.9, .5]])
    chosen, tags = select(loga, old, count=2)
    np.testing.assert_array_equal(chosen, np.arange(6))
    np.testing.assert_array_equal(tags.astype(int), np.repeat(np.eye(3), 2, axis=0))
    subset, _ = select(loga, old, count=1)
    np.testing.assert_array_equal(subset, [0, 2, 4])
    chosen, tags = select(loga, old*0., count=2)
    np.testing.assert_array_equal(chosen, [0, 1])
    assert tags.all()


def test_zero_and_one_probabilities_and_subnormal_complements():
    p = np.array([[0.], [-1.e-27], [-100.], [-np.inf]])
    chosen, flags = select(np.zeros(4), p, count=1)
    np.testing.assert_array_equal(chosen, [0, 1])
    np.testing.assert_array_equal(flags.astype(int), np.eye(2))
    old = np.array([[0., -np.inf], [-10., -np.inf]])
    out = summarize(np.array([-np.inf, 0.]), old, np.array([0]), old[:1])
    np.testing.assert_array_equal(out.direct, [-10., -np.inf])
    assert out.selected_mass == 0. and np.isneginf(out.gain).all()


def test_global_sum_keeps_old_probabilities_on_untouched_labels():
    weights = np.array([.15, .6, .25])
    old = np.array([[.4, .2], [.15, .1], [.1, .05]])
    expansion = np.array([[.6, .04], [.1, .1]])
    out = summarize(300.+np.log(weights), np.log(old), np.array([2, 0]), np.log(expansion))
    assert out.selected_mass == pytest.approx(.4)
    np.testing.assert_allclose(np.exp(out.direct), weights @ [[.4, .2], [.15, .1], [.6, .05]])
    np.testing.assert_allclose(np.exp(out.gain), [.125, 0.])
    np.testing.assert_allclose(np.exp(out.selected_new), .15*old[0]+.25*np.array([.6, .05]))
    np.testing.assert_array_equal(out.new[1], np.log(old[1]))
    np.testing.assert_allclose(np.exp(out.weight), weights)
    assert np.max(out.discrepancy) < 1.e-13


def test_invalid_selections_or_monotonicity_are_rejected():
    old = np.zeros((4, 2))
    for ix in ([0, 0], [-1, 3], [1, 4], [0., 1.]):
        with pytest.raises(ValueError):
            summarize(np.zeros(4), old, np.array(ix), old[:2])
    with pytest.raises(ValueError):
        summarize(np.full(4, -np.inf), old, np.array([2, 0]), old[:2])
    for item in (np.array([[-2., -1.]]), np.array([[1.]]), np.array([[np.nan]])):
        with pytest.raises(ValueError):
            select(np.zeros(1), item, count=1)
