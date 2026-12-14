"""Independent checks on the controlled surveys, scores and numerical diagnostics."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.special import roots_legendre

from benchmarks.wrapped_angular.calibration_design import (
    ARMS, CAP, EARTH, FIELDS, METRIC, MODES, SEEDS, THRESHOLD, layout, probes, surveys, true_km3, true_log_cm,
)
from benchmarks.wrapped_angular.calibration_footprints import disk, summary
from benchmarks.wrapped_angular.calibration_inputs import read
from benchmarks.wrapped_angular.calibration_metrics import COMPARISONS, spatial_scores, volume_scores
from benchmarks.wrapped_angular.calibration_receipts import check_draws
from benchmarks.wrapped_angular.calibration_reference import log_fields
from benchmarks.wrapped_angular.calibration_replay import check_truth, coverage_bounds, inputs
from benchmarks.wrapped_angular.calibration_runs import FROZEN, STUDY, draw_summary
from benchmarks.wrapped_angular.calibration_summary import EXTRA, pair_scores, summaries


@pytest.mark.parametrize("shape", FIELDS)
def test_analytic_volumes_by_independent_positive_quadrature(shape):
    # Different radial transformation and non-scrambled angular nodes.
    nodes, weights = roots_legendre(128)
    upper = np.sqrt(EARTH.rho_max)
    radius = (upper * (nodes + 1) / 2)**2
    w = weights * upper * radius**1.5 * 2 * np.pi
    theta = np.arange(160) * np.pi / 80
    xy = (radius[:, None, None] * np.column_stack((np.sin(theta), np.cos(theta)))).reshape(-1, 2)
    y = np.exp(true_log_cm(shape, xy / METRIC, .33)).reshape(len(nodes), -1)
    total = w @ y.mean(axis=1) * 1e-5
    assert total == pytest.approx(true_km3(shape), rel=1e-9)
    assert true_km3(shape, EARTH.rho_max) == 0.
    assert 0 < true_km3(shape, 128.) < total


def test_matched_observation_and_omission_rules():
    for seed in SEEDS:
        for shape in FIELDS:
            arms = dict(surveys(shape, seed))
            assert tuple(arms) == ARMS
            full = arms["inspected"]
            assert len(full.xy) == 96 and full.censored.any()
            assert np.allclose(np.exp(full.log_value[full.censored]), THRESHOLD)
            assert set(arms["detected"].row_ids) == set(full.row_ids[~full.censored])
            assert len(arms["count-control"].xy) == len(arms["detected"].xy)
            assert arms["count-control"].censored.any()
            capped = arms["capped"]
            np.testing.assert_array_equal(capped.row_ids, full.row_ids)
            np.testing.assert_array_equal(capped.reported_minimum, full.log_value >= np.log(CAP))
            np.testing.assert_allclose(capped.log_value, np.minimum(np.log(CAP), full.log_value))
            for arm in ("random", "sector", "truncated"):
                assert len(arms[arm].row_ids) == 72
            for arm in ("sector", "random"):
                ring = (arms[arm].row_ids - 1) // 12
                np.testing.assert_array_equal(np.bincount(ring), np.full(8, 9))
            direction = np.arctan2(*(arms["sector"].xy * METRIC).T)
            assert (np.cos(direction - layout(seed)[0]) < np.sqrt(.5)).all()
            assert arms["truncated"].row_ids.max() == 72
    _, weight = probes()
    np.testing.assert_allclose(weight.sum(axis=1), np.pi * EARTH.rho_max**2, rtol=2e-5)


def test_portable_trial_inputs_preserve_pinned_digests(tmp_path):
    path = STUDY / "synthetic/inputs.npz"
    trials, points, weights = read(path)
    assert len(trials) == len(FIELDS) * len(SEEDS) * len(ARMS)
    assert points.shape == (4096, 2) and weights.shape == (2, 2048)
    with np.load(path, allow_pickle=False) as f:
        changed = dict(f)
    changed["log_value"][0] += 1e-12
    np.savez_compressed(tmp_path / "changed.npz", **changed)
    with pytest.raises(ValueError, match="Different frozen"):
        read(tmp_path / "changed.npz")


def test_hidden_field_and_volume_identity():
    for seed in (90, 91):
        meta, errors = check_truth(FROZEN / f"invisible_sector-{seed}")
        assert np.diff(meta["truth_volume_km3"]).item() == pytest.approx(np.pi * 12.5)
        assert errors.max() < .007
    base, hidden = np.exp(log_fields("invisible_sector", disk(179623)))
    assert (base > 6.).all() and (hidden >= base).all()
    assert np.pi * 50.**2 * (hidden - base).mean() * 1e-5 == pytest.approx(np.pi * 12.5, rel=1e-6)


def test_frozen_layouts_and_distant_extension():
    networks = dict(inputs())
    assert len(networks) == 12
    for shape, upper in (("diffuse_global_tail", 0), ("matched_two_fans", 24)):
        small = networks[f"{shape}-local"]
        full = networks[f"{shape}-distant"]
        assert len(small.xy) == 72 and len(full.xy) == 104
        assert full.censored.sum() == upper
        old = full.row_ids < 72
        np.testing.assert_array_equal(full.log_value[old], small.log_value)
        np.testing.assert_array_equal(full.xy[old], small.xy)


def test_small_draw_coverage_bounds_by_exhaustion():
    # Eight independent two-element strata. Seven successes can still fail
    # the central interval depending on endpoint interpolation.
    draws = np.tile([1., 3.], 8).reshape(2, -1)
    low, high = coverage_bounds(draws, 1.2, 4)
    realized = []
    for sample in product((1., 3.), repeat=8):
        a, b = np.quantile(sample, [.025, .975])
        realized.append(a <= 1.2 <= b)
    assert (low, high) == pytest.approx((238 / 256, 254 / 256))
    assert low <= np.mean(realized) <= high
    with pytest.raises(ValueError, match="no ties"):
        coverage_bounds(draws, 1., 4)


def test_double_absence_gives_no_evidence_of_overlap():
    reference = np.log([.8, 1., 2.])
    scores = summary(np.tile(reference, (3, 1)), reference, np.ones(3))
    assert scores["coverage95"] == 1. and scores["iou_2"] == 1.
    assert np.isnan(scores["iou_32"])


def test_weighted_area_and_interval_scores():
    target = np.log([.1, .9, 2., 40.])
    forecast = np.log([[.05, 1., 1., 20.], [.1, 2., 3., 38.], [1., 3., 5., 45.]])
    areas = spatial_scores(forecast, target, np.array([7., 5., 3., 2.]))
    assert areas["coverage95"] == pytest.approx(.5)
    assert areas["iou_1"] == pytest.approx(.5)
    assert areas["iou_32"] == 1.
    receipt = dict(volumes_km3=[1., 2., 3.], joint_volume=dict(quantiles_km3=[2., 3., 4.]))
    assert volume_scores(receipt, 2.)["covered"] == 1
    assert volume_scores(receipt, 1.)["interval_score"] == pytest.approx(41 * np.log(2.))
    assert volume_scores(receipt, 8.)["interval_score"] == pytest.approx(41 * np.log(2.))


def test_stopping_rule_and_tail_warnings():
    levels = [.025, .5, .975]
    draws = np.full((2, 1024), 10.)
    draws[0, -1] = 20000.
    history = [dict(
        regional_draws_per_population=n, quantiles_km3=[10.] * 3, population_quantiles_km3=[[10.] * 3] * 2,
        split_relative_difference=[0.] * 3, maximum_field_quadrature_relative_difference=.001,
        sample_refinement=None if n == 256 else [0.] * 3,
    ) for n in (256, 1024)]
    joint = dict(probabilities=levels, quantiles_km3=[10.] * 3, passed=True, refinement=history)
    check_draws(joint, draws)
    assert draw_summary(draws)["above_1000_medians"] == 1
    assert draw_summary(draws)["above_10000_km3"] == 1
    history[-1]["maximum_field_quadrature_relative_difference"] = .011
    with pytest.raises(ValueError, match="draw status"):
        check_draws(joint, draws)


def test_no_dropped_pairs_and_failed_runs_remain_visible():
    rows = []
    for mode in MODES:
        for arm in ARMS:
            scores = {k: 1 for k in COMPARISONS + EXTRA}
            scores["passed"] = int(not (mode == MODES[-1] and arm == "sector"))
            rows.append(dict(mode=mode, shape="fork", arm=arm, seed=1, survey_sha256=arm, **scores))
    paired = pd.DataFrame(pair_scores(pd.DataFrame(rows)))
    assert len(paired) == 6 * 3 + 7 * 2
    assert int((paired.both_pass == 0).sum()) == 2
    table = pd.DataFrame(summaries(paired, paired=True))
    assert len(table.loc[table.blocks == 0]) == 2
    assert table.loc[table.blocks == 0, "delta_covered"].isna().all()
