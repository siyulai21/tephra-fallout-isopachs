"""Validate the signed Pollena component joins, masked predictions and paired scores."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.enco_filters import STUDIES
from benchmarks.wrapped_angular.enco_pollena_components import CHECKS, INPUT, MODES, PANELS
from benchmarks.wrapped_angular.enco_pollena_mask import KEY, LABELS, LAWS


STUDY = STUDIES / "enco-pollena-components"
ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return pd.read_csv(STUDY / (name+".csv"))


def test_original_paired_rows_and_known_exceptions():
    table = pd.read_csv(STUDY / "joins.csv", keep_default_na=False)
    assert len(table) == 123 and table.source_id.is_monotonic_increasing and table.evidence_id.is_unique
    assert set(table.fitting_row) == set(range(2, 125))
    assert not table.duplicated(["longitude", "latitude"]).any()
    assert not table.duplicated(["utm33n_e_m", "utm33n_n_m"]).any()
    assert table.group.value_counts().to_dict() == {
        "complete": 37, "erosion": 17, "main-only": 51, "ash-only": 18}
    index = table.set_index("source_id")
    assert index.loc[36, "ash_cm"] == "0" and index.loc[36, "group"] == "main-only"
    assert index.loc[101, "erosion_flag"] == "N/A" and index.loc[101, "group"] == "complete"
    main, ash = [table[k].replace("", "0").astype(int) for k in ("main_cm", "ash_cm")]
    np.testing.assert_array_equal(main+ash, table.total_cm)
    np.testing.assert_array_equal((main > 0) & (ash > 0) & (table.erosion_flag != "Y"), table.group == "complete")
    np.testing.assert_array_equal(table.reported_kind == "measurement", table.group == "complete")
    # The replay binds to 61df518f. Check the matching on-disk fitting edition when present.
    path = ROOT / "data/inputs/vesuvius-pollena-472-di-vito-2024-fitting.csv"
    if path.is_file() and sha256(path.read_bytes()).hexdigest() == INPUT:
        fit = pd.read_csv(path)
        by_row = table.sort_values("fitting_row")
        np.testing.assert_array_equal(fit.EvidenceID, by_row.evidence_id)
        np.testing.assert_array_equal(fit.Thickness, by_row.total_cm)
        np.testing.assert_allclose(fit.Lon, by_row.longitude, atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(fit.Lat, by_row.latitude, atol=1.e-9, rtol=0.)


def test_held_predictions_and_both_nonspatial_benchmarks():
    joins = read("joins")
    known = joins[joins.group == "complete"].set_index("evidence_id")
    table = read("forecasts")
    assert len(table) == 2220 and set(table.input_sha256) == {INPUT}
    assert set(table.evidence_id) == set(known.index) and set(table.observed_part) == {"main", "ash"}
    assert set(table.panel) == set(PANELS) and set(table["mode"]) == set(MODES) and set(table.law) == set(LAWS)
    assert not table.duplicated(KEY+["evidence_id"]).any()
    assert (table.cdf_left >= 0.).all() and (table.cdf_right <= 1.).all()
    assert (table.cdf_left <= table.cdf_right).all()
    values = table[["p_"+k for k in LABELS]].to_numpy()
    assert ((0. <= values) & (values <= 1.)).all() and (np.diff(values, axis=1) <= 1.e-12).all()
    np.testing.assert_array_equal(table.total_cm, known.loc[table.evidence_id].total_cm)
    for mask in ("main", "ash"):
        targets = table[table.observed_part == mask]
        np.testing.assert_array_equal(targets.observed_cm, known.loc[targets.evidence_id, mask+"_cm"])
    for k, multiplier in zip(LABELS, (5, 8, 20, 40, 80), strict=True):
        event = (4*table.total_cm > multiplier*table.observed_cm).astype(int)
        np.testing.assert_array_equal(event, table["event_"+k])
        np.testing.assert_allclose((event-table["p_"+k])**2, table["brier_"+k], atol=1.e-14, rtol=0.)
    primary = table[["brier_"+k for k in LABELS[:3]]].mean(axis=1)
    np.testing.assert_allclose(primary, table.primary_brier, atol=1.e-14, rtol=0.)
    group = ["panel", "mode", "evidence_id", "observed_part"]
    reference = table[table.law == "threshold"].set_index(group).primary_brier
    np.testing.assert_allclose(table.set_index(group).primary_brier-reference.reindex(table.set_index(group).index),
                               table.difference_from_threshold.to_numpy(), atol=1.e-14, rtol=0.)
    actual = table[table.law.isin(("threshold", "uniform", "high"))]
    np.testing.assert_array_equal(actual.cdf_left, actual.cdf_right)
    for label, left in (("covered_50", .25), ("covered_95", .025)):
        np.testing.assert_array_equal(actual[label], actual.cdf_left.between(left, 1.-left))
    simple = table[table.law == "point"]
    assert (simple.cdf_left == 1.).all() and not simple.covered_95.any()
    assert not simple[["p_"+k for k in LABELS]].any().any()
    for (target, mask), rows in table[table.law == "empirical"].groupby(["evidence_id", "observed_part"]):
        assert len(rows) == len(MODES)*len(PANELS)
        part = mask+"_cm"
        peers = known.drop(index=target)
        ratios = np.sort(peers.total_cm/peers[part])
        truth = known.loc[target, "total_cm"]/known.loc[target, part]
        for k, level in zip(LABELS, (1.25, 2., 5., 10., 20.), strict=True):
            np.testing.assert_allclose(rows["p_"+k], np.mean(ratios > level), atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(rows.cdf_left, np.mean(ratios < truth))
        np.testing.assert_allclose(rows.cdf_right, np.mean(ratios <= truth))
        np.testing.assert_array_equal(rows.covered_50, ratios[8] <= truth <= ratios[26])
        np.testing.assert_array_equal(rows.covered_95, ratios[0] <= truth <= ratios[35])


def test_aggregate_scores_and_independent_factors():
    rows, scores = read("forecasts"), read("scores").set_index(KEY)
    assert len(scores) == 60 and scores.index.is_unique
    for key, block in rows.groupby(KEY):
        item = scores.loc[key]
        assert item.sites == len(block) == 37
        d = block.difference_from_threshold.to_numpy()
        omitted = np.array([np.delete(d, i).mean() for i in range(37)])
        np.testing.assert_allclose([item.mean_brier, item.mean_difference, item.deletion_low, item.deletion_high],
                                   [block.primary_brier.mean(), d.mean(), omitted.min(), omitted.max()],
                                   rtol=0., atol=1.e-14)
        np.testing.assert_array_equal([item.better, item.tied, item.worse],
                                      [(d < 0.).sum(), (d == 0.).sum(), (d > 0.).sum()])
        assert item.covered_50 == block.covered_50.sum() and item.covered_95 == block.covered_95.sum()
        np.testing.assert_allclose([item.mean_cdf_left, item.mean_cdf_right],
                                   [block.cdf_left.mean(), block.cdf_right.mean()])
        for label in LABELS:
            assert item["events_"+label] == block["event_"+label].sum()
            np.testing.assert_allclose(item["mean_p_"+label], block["p_"+label].mean(), atol=1.e-14)
            np.testing.assert_allclose(item["mean_brier_"+label], block["brier_"+label].mean(), atol=1.e-14)
    checks, geometry = read("checks"), read("geometry")
    assert len(checks) == 18 and len(geometry) == 6
    for table in (checks, geometry):
        assert set(table.input_sha256) == {INPUT} and set(table.components) == {225792}
    for _, block in checks.groupby(["panel", "mode"]):
        np.testing.assert_array_equal(block.position, CHECKS)
    assert (checks.total_variation < 1.e-8).all() and (checks.max_prediction_difference < 1.e-8).all()
    assert (checks.target_perturbation_factor == 11.).all()
    for row in geometry.itertuples():
        assert row.training_minima == (86 if row.panel == "with_minima" else 0)
        assert row.training_rows == 36+row.training_minima and row.positions == row.training_rows+1
        assert len(row.shape_prior_sha256) == 64


def test_complementary_thresholds_and_opposite_fraction_results():
    rows = read("forecasts")
    keys = ["panel", "mode", "evidence_id"]
    emp = rows[rows.law == "empirical"]
    main = emp[emp.observed_part == "main"].set_index(keys).sort_index()
    ash = emp[emp.observed_part == "ash"].set_index(keys).sort_index()
    assert main.index.equals(ash.index) and len(main) == 6*37
    # For share F and threshold t, 1/F > t iff 1/(1−F) < t/(t−1).
    # The paired primary thresholds reverse, and no observed ratio equals one.
    for a, b in (("1_25", "5"), ("2", "2"), ("5", "1_25")):
        np.testing.assert_array_equal(main["event_"+a]+ash["event_"+b], 1)
        np.testing.assert_allclose(main["p_"+a]+ash["p_"+b], 1., atol=1.e-14, rtol=0.)
        np.testing.assert_allclose(main["brier_"+a], ash["brier_"+b], atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(main.primary_brier, ash.primary_brier, atol=1.e-14, rtol=0.)
    scores = read("scores")
    for part, events in (("main", [11, 1, 0, 0, 0]), ("ash", [37, 36, 26, 12, 2])):
        group = scores[scores.observed_part == part]
        np.testing.assert_array_equal(group[["events_"+label for label in LABELS]], np.tile(events, (30, 1)))
        fractions = group[group.law.isin(("uniform", "high"))]
        assert len(fractions) == 12
        if part == "main":
            assert (fractions.deletion_high < 0.).all()
        else:
            assert (fractions.deletion_low > 0.).all()
