"""Compare the simultaneous proposal to the scalar wrapped conditioner."""

import numpy as np
import pytest

from benchmarks.wrapped_angular.enco_ep import (
    geometry, group_states, plan, posterior, propose, regional, scalar_states,
)
from src.empirical_isopach.core.conditioning import condition
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.geometry import (
    CROSSWIND_POLAR, LOCAL_DIRECTION, TAPERED_ADVECTION,
)


def data(mode):
    count = dict(points=0, upper=1, mixed=4, events=7)[mode]
    censored = np.arange(7) < count
    interval = censored & ((np.arange(7) % 3) == 1)
    value = np.array([1.1, .3, .5, .16, 1.2, -.5, .06])
    return Observations(
        xy=[[1., 1.], [1., 1.], [-2., 1.], [6., 5.], [1., 1.], [-1., 2.], [2., 3.]],
        log_value=value, censored=censored, lower_censored=interval,
        interval_log_upper=np.where(interval, value + .4, np.nan),
        log_sd=[.1, .05, 0., .1, .15, .2, .08], row_ids=np.arange(7),
    )


def compare_states(reference, result, *, exact=False):
    assert result.keys() <= reference.keys()
    for k, value in result.items():
        if k == "bound_state":
            compare_states(reference[k], value, exact=exact)
        elif k == "iterations" or isinstance(value, str) or exact:
            np.testing.assert_array_equal(reference[k], value)
        else:
            np.testing.assert_allclose(reference[k], value, rtol=1.e-8, atol=1.e-8)


@pytest.fixture
def smaller_prior(monkeypatch):
    """Retain every original shape and shrink only the number of covariance groups."""
    monkeypatch.setattr(regional, "SCALES", (3.,))
    monkeypatch.setattr(regional, "GEOMETRIES", ((2., 1.),))
    monkeypatch.setattr(regional, "NOISES", (.55,))
    monkeypatch.setattr(regional, "ARCHIVES", ((0., 1., .5), (.5, 30., .5)))


@pytest.mark.parametrize("kind", ["points", "upper", "mixed", "events"])
def test_shapes_stop_separately_and_are_equivariant_to_order_and_block_size(smaller_prior, kind):
    work = plan(data(kind), -39., CROSSWIND_POLAR)
    group = work.groups[1]
    shapes = np.array([80, 191, 33, 307, 604, 567, 734, 36, 654, 288, 774])
    ref = scalar_states(work.data, group, shapes)
    for block in (1, 4, 32):
        values = group_states(work.data, group, shapes[::-1], block)[::-1]
        for expected, got in zip(ref, values, strict=True):
            compare_states(expected, got)
    repeat = group_states(work.data, group, shapes[::-1], 32)[::-1]
    for a, b in zip(values, repeat, strict=True):
        compare_states(a, b, exact=True)
    if kind in ("mixed", "events"):
        assert len({s["bound_state"]["iterations"] for s in ref}) > 1
    with pytest.raises(ValueError, match="positive block"):
        group_states(work.data, group, shapes, block=0)


@pytest.mark.parametrize("tiny", [0., 1.e-9, 1.e-4])
def test_rank_deficient_event_factors_and_narrow_intervals(tiny):
    d = data("events")
    d.interval_log_upper[d.interval] = d.log_value[d.interval] + 1.e-7
    x = np.zeros((len(d.xy), 3))
    x[:, 0] = 1.
    x[:, 1] = np.linspace(-tiny, tiny, len(x))
    offsets = np.random.default_rng(72).normal(size=(5, len(x)))
    for matrix in (x, np.zeros_like(x)):
        states = propose(matrix, offsets, d, .5, geometry(matrix))
        for a, offset in zip(states, offsets, strict=True):
            b = condition(matrix, offset, d, .5)
            compare_states(b, a)
            np.testing.assert_allclose(a["cov"], a["cov"].T, atol=1.e-13)
            assert np.linalg.eigvalsh(a["cov"]).min() > 0.


@pytest.mark.parametrize(("kind", "mode"), [("points", CROSSWIND_POLAR), ("upper", LOCAL_DIRECTION),
                                            ("mixed", TAPERED_ADVECTION)])
def test_posterior_samples_restore_original_seeds_and_probability_order(smaller_prior, kind, mode):
    d = data(kind)
    work = plan(d, -39., mode)
    ref = regional.Posterior.fit(d, -39., power=7, continuation=work.continuation)
    got = posterior(work, block=8, power=7)
    for key in ("refined", "retained"):
        assert got.detail[key] == ref.detail[key]
    assert got.detail["max_ep_residual"] == pytest.approx(ref.detail["max_ep_residual"], abs=1.e-8)
    for a, b in zip(got.detail["corrections"], ref.detail["corrections"], strict=True):
        assert a == pytest.approx(b, rel=1.e-8, abs=1.e-8)
    ids = lambda post: [part[:2] for part in post.parts]
    observations = lambda post: [part[2] for part in post.parts]
    np.testing.assert_array_equal(ids(got), ids(ref))
    np.testing.assert_allclose(observations(got), observations(ref), rtol=1.e-8, atol=1.e-8)
    np.testing.assert_allclose(got.weights, ref.weights, rtol=1.e-8, atol=1.e-8)
    probes = np.array([[0., 0.], [12., -3.], [-9., 8.], [650., -1000.]])
    for bed in (False, True):
        a = got.distribution(probes, noise=bed)
        b = ref.distribution(probes, noise=bed)
        np.testing.assert_allclose(a.means, b.means, rtol=1.e-8, atol=1.e-8)
        np.testing.assert_allclose(a.variances, b.variances, rtol=1.e-8, atol=1.e-8)
        np.testing.assert_allclose(a.cdf(.4), b.cdf(.4), rtol=1.e-8, atol=1.e-8)


def test_timing_records_each_shape_and_all_correction_inputs(smaller_prior):
    from benchmarks.wrapped_angular.enco_ep_benchmark import error, timed_groups
    from benchmarks.wrapped_angular.enco_ep_pairs import compare, summary

    work = plan(data("mixed"), -39., TAPERED_ADVECTION)
    result = list(timed_groups(work, repeats=1))
    assert [r["requested"] for r in result] == [1, 8, 32]
    assert all(r["changed_stops"] == 0 and r["review_ratio"] < 1. for r in result)
    assert all(0 < r["min_iterations"] <= r["max_iterations"] <= 64 for r in result)
    assert set(result[0]) >= {"event_tau_error", "event_eta_error", "event_cs_error", "event_X_error",
                              "conditional_mean_error", "event_mean_error", "event_cov_error",
                              "event_logz_error", "ep_residual_error", "event_target_error"}
    assert error([np.nan, 1.], [np.nan, 1.]) == (0., 0.)
    with pytest.raises(ValueError, match="interval flags"):
        error([np.nan, 1.], [1., 1.])
    a = summary(posterior(work, block=16, power=6))
    b = summary(posterior(work, block=32, power=6))
    assert compare(a, b)["changed_assignments"] == 0
    b["assignments"][3, 1] += 1
    assert compare(a, b)["changed_assignments"] == 1


def test_identical_dilution_laws_require_the_same_zero_eccentricity_shape():
    from benchmarks.wrapped_angular.enco_ep_labels import equivalent
    from src.empirical_isopach.models.wrapped_angular.geometry import SHAPES

    n = len(SHAPES)
    assert equivalent(n, 2*n)
    assert not equivalent(0, n)
    assert not equivalent(n+1, 2*n+1)
    assert not equivalent(n, 2*n+1)
    assert not equivalent(n, n)
