"""Exercise simultaneous score limits without accessing the prospective challenge results."""

from collections import Counter
from itertools import product

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular import calibration_prospective_precision as audit
from benchmarks.wrapped_angular.calibration_design import ARMS, MODES
from benchmarks.wrapped_angular.calibration_metrics import COMPARISONS
from benchmarks.wrapped_angular.calibration_simulation_limits import (
    LIMIT, METRICS, TARGETS, cdf_record, classify, consequences, trial_limits,
)
from benchmarks.wrapped_angular.calibration_summary import EXTRA, pair_scores, summaries


def test_precision_does_not_score_a_partial_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "progress", lambda *a, **k: {"partial": Counter(passed=251, missing=1)})
    monkeypatch.setattr(audit, "tables", lambda *a: pytest.fail("Scoring requested before completion"))
    with pytest.raises(ValueError, match="incomplete"):
        audit.study(tmp_path)


def test_strict_and_inclusive_counts_ties_and_near_endpoint():
    assert TARGETS == 1260 and np.exp(LIMIT) == pytest.approx(2*5*252*5/.05)
    volumes = np.full((2, 1024), 4.)
    result = cdf_record(volumes, 4.)
    assert result["count_lt"] == 0 and result["count_le"] == volumes.size
    assert result["status"] == "inside" and result["covered_lower"] == result["covered_upper"] == 1
    assert result["interval_score_lower"] == result["interval_score_upper"] == 0.
    assert cdf_record(volumes, 4.1)["status"] == "above"
    assert cdf_record(volumes, 3.9)["status"] == "below"
    positive = np.arange(1., 2049.).reshape(2, -1)
    near = cdf_record(positive, 51.5)
    assert near["status"] == "unresolved" and near["covered_lower"] == 0 and near["covered_upper"] == 1
    # A lower cutoff exactly on 0.025 can include the observation, whereas
    # the upper equality may be a CDF plateau extending from smaller values.
    unknown = (0., np.inf)
    assert classify(4., (.1, .975), (.15, .975), unknown, unknown) == "unresolved"
    assert classify(4., (0., .2), (.025, .3), unknown, unknown) == "inside"


@pytest.mark.parametrize("truth", [1., 2.2, 4., 7.5, 20.])
def test_interval_score_extrema_include_vertices_and_kinks(truth):
    rectangle = [(2., 3.), (3.5, 6.), (7., 8.)]
    result = consequences(truth, rectangle, "unresolved")
    candidates = [(*span, np.clip(truth, *span)) for span in rectangle]
    scores = []
    for lo, mid, hi in product(*candidates):
        scores.append(np.log(hi/lo)+40.*max(0., np.log(lo/truth), np.log(truth/hi)))
        error = abs(np.log(mid/truth))
        assert result["draw_abs_log_error_lower"]-1.e-13 <= error <= result["draw_abs_log_error_upper"]+1.e-13
    np.testing.assert_allclose([result["interval_score_lower"], result["interval_score_upper"]],
                               [min(scores), max(scores)], atol=1.e-13)


def test_inapplicable_draw_method_is_vacuous():
    history = [dict(regional_draws_per_population=256, maximum_source_refinement_km3=.1)]
    result = trial_limits(np.ones((2, 256)), history, 1.)
    assert result["status"] == "failure"
    assert result["cdf_le_lower"] == result["covered_lower"] == 0.
    assert result["cdf_lt_upper"] == result["covered_upper"] == 1.
    assert result["interval_score_upper"] == result["log_width_upper"] == np.inf


def test_full_summary_shapes_and_pair_direction_with_dummy_numbers():
    # The artificial factorial design has no trial observations or predictions.
    rows = []
    for n, (shape, seed, arm, mode) in enumerate(product("abcd", range(3), ARMS, MODES)):
        facts = dict.fromkeys(COMPARISONS+EXTRA, .25)
        facts.update(passed=int(not (arm == "detected" and mode == MODES[1])), covered=n%2,
                     interval_score=1.+n/20.)
        for key in METRICS:
            facts[f"{key}_lower"] = 0.
            facts[f"{key}_upper"] = 1. if key == "covered" else facts[key]+1.
        rows.append(dict(shape=shape, seed=seed, arm=arm, mode=mode, survey_sha256="same",
                         status="unresolved", **facts))
    table = pd.DataFrame(rows)
    baseline = pd.DataFrame(pair_scores(table))
    paired = pd.DataFrame(audit.paired(table, baseline))
    ordinary = pd.DataFrame(audit.summaries(table, pd.DataFrame(summaries(table))))
    compared = pd.DataFrame(audit.summaries(paired, pd.DataFrame(summaries(baseline, True)), True))
    assert [len(t) for t in (table, paired, ordinary, compared)] == [252, 384, 42, 64]
    assert (paired.delta_covered_lower == -1.).all() and (paired.delta_covered_upper == 1.).all()
    assert (paired.delta_interval_score_lower < paired.delta_interval_score).all()
    assert (paired.delta_interval_score_upper > paired.delta_interval_score).all()
    assert compared.loc[compared.blocks == 0, "delta_covered_lower"].isna().all()
    assert ordinary.loc[ordinary.blocks == 0, "covered_upper"].isna().all()
