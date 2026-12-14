"""Check the supported grouped evaluator independently of the marginal solver."""

import numpy as np
import pytest

from benchmarks.wrapped_angular.enco_ep import plan
from benchmarks.wrapped_angular.enco_ep_benchmark import state_arrays
from benchmarks.wrapped_angular.enco_ep_pairs import compare, summary
from src.empirical_isopach.core.conditioning import condition
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import batched, regional
from src.empirical_isopach.models.wrapped_angular.conditioning import BedConditioner
from src.empirical_isopach.models.wrapped_angular.geometry import LOCAL_DIRECTION


def survey(events):
    mask = np.arange(8) < events
    interval = mask & (np.arange(8) % 3 == 1)
    values = np.array([.05, -.2, 1., .4, 1., 1.2, .7, -.1])
    widths = np.array([.3, 1.e-6, .3, .3, .35, .3, .3, .45])
    return Observations(
        xy=[[3., 1.], [3., 1.], [4., 2.], [3., 1.], [-1., 7.], [8., -2.], [0., 4.], [0., 0.]],
        log_value=values, log_sd=[.1, .05, .2, .15, .05, 0., .1, .1], row_ids=np.arange(len(mask)),
        censored=mask, lower_censored=interval, interval_log_upper=np.where(interval, values+widths, np.nan))


@pytest.fixture
def reduced(monkeypatch):
    monkeypatch.setattr(regional, "SCALES", (12.,))
    monkeypatch.setattr(regional, "GEOMETRIES", ((1., 2.),))
    monkeypatch.setattr(regional, "NOISES", (.55,))
    monkeypatch.setattr(regional, "ARCHIVES", ((0., 1., .5), (.5, 30., .25), (.5, 3., .25)))


@pytest.mark.parametrize("count", (0, 1, 5, 8))
def test_component_order_and_all_correction_values(reduced, count):
    work = plan(survey(count), -29., LOCAL_DIRECTION)
    shape = (len(work.groups), len(work.continuation.log_shape_prior))
    # Interleaved singleton and two larger groups, crossing a block boundary.
    a = np.arange(39)
    order = np.r_[2*shape[1]+7, np.column_stack((a*3, a*4+shape[1])).ravel()]
    reference = BedConditioner(work.data)
    states = []
    for flat in order:
        gid, j = np.unravel_index(flat, shape)
        g = work.groups[gid]
        states.append(reference.evaluate(gid, g.gram, g.mean[j], g.independent))
    expected = state_arrays(states)
    for inputs in (order, order[::-1]):
        parts = batched.evaluate_selected(work.data, work.groups, inputs, shape)
        np.testing.assert_array_equal([g*shape[1]+j for g, j, _ in parts], inputs)
        records = [part[2] for part in parts]
        got = state_arrays(records if inputs is order else records[::-1])
        assert expected.keys() == got.keys()
        for k in expected:
            if count <= 1 or k == "iterations":
                np.testing.assert_array_equal(got[k], expected[k])
            else:
                np.testing.assert_allclose(got[k], expected[k], rtol=1.e-8, atol=1.e-8)
    if count > 1:
        assert len(np.unique(got["iterations"])) > 1


def test_proposal_rank_cutoff_and_zero_rank_fallback():
    events = survey(8)
    offsets = np.random.default_rng(72131).normal(size=(5, 8))
    for factor in (np.ones((8, 2)), np.zeros((8, 2))):
        states = batched._proposals(factor, offsets, events, .55, batched._geometry(factor))
        for offset, st in zip(offsets, states, strict=True):
            scalar = condition(factor, offset, events, .55)
            for key in ("logz", "tau", "eta", "cs", "mean", "cov", "ep_residual"):
                np.testing.assert_allclose(st[key], scalar[key], rtol=1.e-8, atol=1.e-8)
            assert st["iterations"] == scalar["iterations"]


def test_production_corrected_posterior_matches_scalar_and_repeats(reduced, monkeypatch):
    d = survey(5)
    work = plan(d, -29., LOCAL_DIRECTION)
    # Keep the score order but use a smaller prior for a quick regression.
    original = regional.screen

    def reduced_screen(data, mean, gram, noise):
        score = original(data, mean, gram, noise)
        score[np.arange(len(score)) % 12 != 0] = -np.inf
        return score

    monkeypatch.setattr(regional, "screen", reduced_screen)
    results = []
    for mode in ("reference", "batched-conditioning", "batched-conditioning"):
        with using_numerics(mode):
            fit = regional.Posterior.fit(d, -29., power=6, continuation=work.continuation)
            results.append(summary(fit))
    metrics = compare(results[0], results[1])
    assert metrics["changed_assignments"] == 0
    assert metrics["review_ratio"] < 1.
    for key in results[1]:
        np.testing.assert_array_equal(results[1][key], results[2][key])
