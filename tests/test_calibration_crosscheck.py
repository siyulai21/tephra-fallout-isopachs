"""All fixtures in this file are manufactured, with no reads of the prospective study."""

from itertools import product
from types import SimpleNamespace
import csv

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular import calibration_crosscheck as independent
from benchmarks.wrapped_angular import calibration_crosscheck_rows as audit
from benchmarks.wrapped_angular import calibration_design as design
from benchmarks.wrapped_angular import calibration_metrics as metrics
from benchmarks.wrapped_angular import calibration_summary as primary
from benchmarks.wrapped_angular.calibration_runs import draw_summary


def same_scores(actual, expected):
    for key, value in expected.items():
        np.testing.assert_allclose(actual[key], value, rtol=1.e-11, atol=1.e-12, err_msg=key)


def test_area_density_and_tail_from_different_formulas():
    np.testing.assert_allclose([audit.RIM, audit.AXIS], [design.EARTH.rho_max, design.EARTH.axis_scale],
                               rtol=2.e-15)
    radii = np.r_[0., np.geomspace(.0002, 12600., 29)]
    xy = design.polar(radii, np.linspace(-4., 4., len(radii)))
    for name in design.FIELDS:
        for radius in (0., 30., 900., audit.RIM):
            assert audit.beyond(name, radius) == pytest.approx(design.true_km3(name, radius), abs=1.e-12)
        for seed in (1701, 18419):
            log_cm = design.true_log_cm(name, xy, design.layout(seed)[0])
            np.testing.assert_allclose(np.log(audit.truth(name, seed, xy)), log_cm, atol=2.e-12, rtol=0.)


def test_thresholds_are_inclusive_and_areas_are_weighted():
    cm = np.array([.3, .5, 1., 8., 32., 71.])
    pred = np.log([[.2, .4, .8, 8., 28., 70.], [.3, 1., .9, 9., 31., 73.], [1., 1., .95, 10., 32., 75.]])
    area = np.array([5., 4., 3., 7., 1., 2.])
    observed = audit.spatial(pred, cm, area)
    same_scores(observed, metrics.spatial_scores(pred, np.log(cm), area))
    same_scores(observed, {"coverage95": 14./17., "iou_0.5": 1., "iou_1": 10./17.,
                           "iou_8": 1., "iou_32": 2./3.})


@pytest.mark.parametrize("cloud", [np.full((2, 64), 24.), np.full((2, 64), 30.),
                                  np.full((2, 64), 17.), np.geomspace(.05, 2000., 128).reshape(2, 64)])
def test_quantile_losses_and_strict_flags(cloud):
    draws = cloud.copy()
    if draws[0, 0] == 24.:
        draws[1, -4:] = [1.e4, 10001., 24.e3, 24001.]
    row = dict(max_radius_km=125., volumes_km3=[13., 19., 50.], beyond_survey_km3=8.,
               joint_volume=dict(quantiles_km3=np.quantile(draws, [.025, .5, .975])))
    observed = audit.volume("single", draws, row)
    same_scores(observed, metrics.volume_scores(row, 24.))
    same_scores(observed, draw_summary(draws))
    if draws[0, 0] == 24.:
        assert observed["above_10000_km3"] == 3 and observed["above_1000_medians"] == 1
        assert observed["covered"] == 1


def test_fake_two_grid_forecast_and_diagnostic_boundaries():
    xy = np.array([[i, -i] for i in (0., 2., 5., 23., .5, 3., 7., 22.)])
    area = np.array([[3., 6., 9., 12.], [2., 5., 8., 11.]])
    data = SimpleNamespace(xy=xy[:4], censored=np.array([True, False, False, False]),
                           reported_minimum=np.array([False, False, True, True]))
    draws = np.arange(1., 129.).reshape(2, 64)
    pred = np.log(np.array([[.1, 1., 3., .2], [50., 2., 30., 3.], [73., 4., 90., 6.]]))
    arrays = dict(draws=draws, log_cm=np.hstack((pred, pred+.1)))
    fit = dict(screen_retained=.99998, min_relative_ess=.1, max_ep_residual=2.9e-6,
               log_evidence_scramble_range=.099)
    last = dict(sample_refinement=[.119, .059, .119], split_relative_difference=[.149, .079, .149],
                maximum_field_quadrature_relative_difference=.009)
    row = dict(identity=dict(survey_sha256="stand-in"), mode="fake", fit_checks=fit, map_error=[0., .009, .009],
               volumes_km3=[12., 19., 50.], beyond_survey_km3=12., passed=True,
               max_radius_km=design.EARTH.rho(data.xy).max(),
               joint_volume=dict(quantiles_km3=np.quantile(draws, [.025, .5, .975]), refinement=[last]))

    def scores():
        return audit.forecast("fork", 1701, data, row, arrays, xy, area)

    result = scores()
    same_scores(result, metrics.score("fork", 1701, row, arrays["log_cm"], xy, area))
    same_scores(result, draw_summary(draws))
    same_scores(result, dict(fit_ok=1, map_ok=1, draw_ok=1, sites=4, upper=1, minima=2,
                             max_radius_km=row["max_radius_km"]))
    fit["max_ep_residual"] = 3.e-6
    row["map_error"][0] = .01
    last["split_relative_difference"][1] = .08
    same_scores(scores(), dict(fit_ok=0, map_ok=0, draw_ok=0, passed=0))


def manufactured():
    for j, (name, seed, arm, mode) in enumerate(product(audit.PULSES, audit.SEEDS,
                                                        independent.ARMS, independent.MODES)):
        scores = {key: np.sin(j+k/3.) for k, key in enumerate(independent.COLUMNS)}
        scores.update(covered=int(j % 4 != 3), passed=int(arm != "truncated" and j % 5 != 4))
        yield dict(shape=name, seed=seed, arm=arm, mode=mode, survey_sha256=f"fake-{arm}", **scores)


def test_full_table_audit_replays_empty_groups_and_retains_changed_scores(monkeypatch, tmp_path):
    rows = list(manufactured())
    table = pd.DataFrame(rows)
    pairs = pd.DataFrame(primary.pair_scores(table))
    frames = dict(trials=table, pairs=pairs, summary=pd.DataFrame(primary.summaries(table)),
                  contrasts=pd.DataFrame(primary.summaries(pairs, paired=True)))
    for key, frame in frames.items():
        assert len(frame) == independent.COUNTS[key]
        frame.iloc[::-1].to_csv(tmp_path/(key+".csv"), index=False, float_format="%.12g")

    def fake(_):
        return {p.name: independent.digest(p) for p in tmp_path.glob("*.csv")}, rows

    monkeypatch.setattr(independent, "guarded_records", fake)
    output = tmp_path/"test-audit"
    checks = independent.report(tmp_path, output)
    assert any(r["empty"] > 0 for r in checks)
    assert independent.report(tmp_path, output, True) == checks
    pairs["delta_covered"] = pairs["delta_covered"].astype(float)
    pairs.loc[0, "delta_covered"] += 1.e-12
    pairs.loc[1, "delta_log_error"] += .1
    pairs.to_csv(tmp_path/"pairs.csv", index=False)
    with pytest.raises(ValueError, match="Investigate 2 differing"):
        independent.report(tmp_path, output)
    with (output/"differences.csv").open() as file:
        changed = list(csv.DictReader(file))
    assert [p["column"] for p in changed] == ["delta_covered", "delta_log_error"]


def test_complete_roster_and_matching_required_before_audit(monkeypatch, tmp_path):
    def blocked(path, release):
        assert path == tmp_path and release is True
        raise ValueError("Incomplete dummy cohort")

    monkeypatch.setattr(independent, "require_complete", blocked)
    with pytest.raises(ValueError, match="Incomplete dummy cohort"):
        independent.report(tmp_path, tmp_path/"absent")
    assert not list(tmp_path.iterdir())
    rows = list(manufactured())
    with pytest.raises(ValueError, match="Missing or duplicate"):
        list(independent.paired(rows[:-1]))
    rows[1]["survey_sha256"] = "wrong"
    with pytest.raises(ValueError, match="Unmatched comparison"):
        list(independent.paired(rows))
    with pytest.raises(ValueError, match="Duplicate trials"):
        independent.indexed(rows+[rows[0]], "trials")
