"""Verify nested exact-law identities and stored-mixture controls from compact receipts."""

import csv
from decimal import Decimal
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from scipy.special import logsumexp

from benchmarks.wrapped_angular.enco_filters import STUDIES
from benchmarks.wrapped_angular.enco_huilo import LOG_TOL
from benchmarks.wrapped_angular.enco_huilo_study import EXCLUSION, HISTORY, LAWS


def read(slug, name):
    df = pd.read_csv(STUDIES/"enco-huilo"/(name+".csv"))
    assert set(df.slug) == set(HISTORY)
    subset = df[df.slug == slug]
    assert (subset.input_sha256 == HISTORY[slug][0]).all()
    return subset


@pytest.mark.parametrize("slug", HISTORY)
def test_disjoint_labels_and_reproduction(slug):
    checks = read(slug, "checks")
    assert len(checks) == 1
    c = checks.iloc[0]
    assert c.posterior_sha256 == HISTORY[slug][1]
    assert len(bytes.fromhex(c.assignment_hash)) == 32
    assert c.assignments == 8192 and 0 <= c.zero_weights < 8192
    assert c.max_beta_error < 1.e-7 and c.weight_total_variation < 1.e-8
    assert max(c.direct_log_excess, c.direct_log_shortfall, c.previous_log_crossing) <= LOG_TOL
    a = read(slug, "categories")
    p = read(slug, "populations")
    assert tuple(a.category) == EXCLUSION and tuple(p.population) == LAWS
    np.testing.assert_array_equal(a.positive_draws, [0, 0, 0, c.assignments-c.zero_weights])
    np.testing.assert_array_equal(a.components.to_numpy()[::-1].cumsum()[::-1], p.components.iloc[:-1])
    np.testing.assert_array_equal(p.components.iloc[:3], [225792, c.refined, c.retained])
    assert 0 < a.components.iloc[-1] <= a.positive_draws.iloc[-1]
    leads = a[a.components > 0]
    assert (leads.lead_group.between(0, 255) & leads.lead_shape.between(0, 881)).all()
    assert (leads.lead_floor_km3 <= leads.floor_km3*(1.+1.e-13)).all()
    assert (a.floor_km3 >= 0.).all()
    old = pd.read_csv(STUDIES/"enco-tilt"/"bounds.csv")
    row = old[(old.slug == slug) & (old.cells == 256) & (old["mode"] == "crosswind-polar")].iloc[0]
    np.testing.assert_allclose([c.previous_floor_km3, a.original_floor_km3.sum()], row.best_floor_km3, rtol=1.e-9)
    np.testing.assert_allclose(c.previous_log_event_upper, row.log_event_ceiling, atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(c.log_event_upper_change, p.log_evidence_upper.iloc[0]-c.previous_log_event_upper,
                               atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("slug", HISTORY)
def test_two_exact_readings_with_fresh_normalizers(slug):
    a = read(slug, "categories")
    p = read(slug, "populations").iloc[:-1]
    q = a.mass_order128.to_numpy()
    np.testing.assert_allclose(q.sum(), 1., atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(np.r_[0., q[:-1].cumsum()], p.lost_order128, atol=1.e-12, rtol=0.)
    for df, prefix in ((a, "mass"), (p, "lost")):
        triple = df[[prefix+"_"+k for k in ("lower", "order128", "upper")]].to_numpy()
        assert np.isfinite(triple).all() and triple.min() >= 0. and triple.max() <= 1.
        assert (np.diff(triple, axis=1) >= -1.e-12).all()
    cols = ["log_evidence_"+k for k in ("lower64", "lower", "order128", "upper", "upper64")]
    logs = p[cols].to_numpy()
    assert np.isfinite(logs).all() and logs.max() <= 1.e-12
    assert (np.diff(logs, axis=1) >= -1.e-10).all() and (np.diff(logs, axis=0) <= 1.e-10).all()
    np.testing.assert_allclose(-np.expm1(logs[:, 2]-logs[0, 2]), p.lost_order128, atol=1.e-12, rtol=0.)
    # Removing groups changes both the numerator and the denominator.
    expected = a.floor_km3.to_numpy()[::-1].cumsum()[::-1]*np.exp(logs[0, 3]-logs[:, 3])
    np.testing.assert_allclose(expected, p.lower_km3, rtol=1.e-11, atol=0.)
    old = pd.read_csv(STUDIES/"calibration"/"screen"/"results.csv")
    row = old[(old.survey == slug) & (old.context == "archive") & (old.effective == "crosswind-polar")].iloc[0]
    np.testing.assert_allclose(row.actual_loss, p.lost_order128.iloc[1], atol=1.e-12, rtol=1.e-8)
    assert row.screen_selected == p.components.iloc[1]


@pytest.mark.parametrize("slug", HISTORY)
def test_annuli_include_full_disk_and_all_orderings(slug):
    c = read(slug, "checks").iloc[0]
    a = read(slug, "annuli")
    p = read(slug, "populations").set_index("population")
    assert len(a) == 4*(16+32) and not a.duplicated(["population", "cells", "low_km"]).any()
    for law in LAWS[1:]:
        best = []
        for cells, n in ((512, 16), (2048, 32)):
            group = a[(a.population == law) & (a.cells == cells)].sort_values("low_km")
            assert len(group) == n and (group.high_km > group.low_km).all() and group.low_km.iloc[0] == 0.
            np.testing.assert_allclose(group.low_km.iloc[1:], group.high_km.iloc[:-1], rtol=0., atol=0.)
            np.testing.assert_allclose(np.pi*group.high_km.iloc[-1]**2, c.area_km2, rtol=1.e-13)
            np.testing.assert_allclose(np.exp(group.log_upper_km3), group.upper_km3, rtol=1.e-11, atol=1.e-300)
            total = np.exp(logsumexp(group.log_upper_km3))
            np.testing.assert_allclose(total, p.loc[law, f"upper_{cells}_km3"], rtol=1.e-11)
            best.append(total)
        np.testing.assert_allclose(min(best), p.loc[law, "best_upper_km3"], rtol=1.e-11)
        if law != "stored":
            assert p.loc[law, "lower_km3"] <= min(best)
    grid = pd.read_csv(STUDIES/"enco-tail"/"posterior-tails.csv")
    values = grid[grid.slug == slug].expectation_km3
    np.testing.assert_allclose([values.min(), values.max()], [c.grid_min_km3, c.grid_max_km3], rtol=1.e-13)
    assert c.grid_max_km3 <= p.loc["stored", "best_upper_km3"]
    pairs = read(slug, "comparisons")
    assert list(zip(pairs.earlier, pairs.later)) == list(combinations(LAWS, 2))
    for x in pairs.itertuples():
        ratio = p.loc[x.earlier, "lower_km3"]/p.loc[x.later, "best_upper_km3"]
        np.testing.assert_allclose(ratio, x.ratio_lower, rtol=1.e-12)
        assert x.strictly_larger == (ratio > 1.)


def test_post_hoc_restrictions_have_common_exact_conditioning_only():
    from benchmarks.wrapped_angular.enco_huilo_corollaries import EXACT, THRESHOLDS, assemble

    folder = STUDIES/"enco-huilo"
    inputs = [pd.read_csv(folder/(k+".csv")) for k in ("populations", "categories")]
    expected = pd.DataFrame(assemble(*inputs))
    saved = pd.read_csv(folder/"corollaries.csv")
    pd.testing.assert_frame_equal(saved, expected, atol=1.e-12, rtol=1.e-12, check_dtype=False)
    for slug in HISTORY:
        rows = saved[saved.slug == slug]
        assert len(rows) == 18 and "stored" not in set(rows.later)
        assert (rows.strictly_larger == (slug == "mocho-huilo")).all()
        assert (rows.strictly_larger == (rows.ratio_lower > 1.)).all()
        assert (rows.strictly_larger == (rows.difference_lower_km3 > 0.)).all()
        assert set(zip(rows.earlier, rows.later)) == set(combinations(EXACT, 2))
        for _, trial in rows.groupby(["earlier", "later"]):
            np.testing.assert_allclose(trial.threshold_km3, THRESHOLDS, rtol=1.e-12)
            assert (np.diff(trial.probability_above_upper) <= 1.e-14).all()
            assert (np.diff(trial.share_above_lower) <= 1.e-14).all()
            assert (trial.share_above_and_omitted_lower <= trial.share_above_lower+1.e-14).all()
            assert (trial.share_above_and_omitted_lower <= trial.omitted_share_lower+1.e-14).all()


@pytest.mark.parametrize("slug", HISTORY)
def test_independent_full_denominator_signs_from_decimal_categories(slug):
    # Work directly from the published decimal text without the post hoc code.
    # (mean_G − mean_H) P(G) = E[V; D] − P(D) mean_H, under full conditioning.
    def table(name):
        with (STUDIES/"enco-huilo"/(name+".csv")).open(newline="") as f:
            return [row for row in csv.DictReader(f) if row["slug"] == slug]

    categories = table("categories")
    populations = table("populations")
    signs = []
    for i, j in combinations(range(4), 2):
        u = Decimal(populations[j]["best_upper_km3"])
        contrast = sum(Decimal(x["floor_km3"])-u*Decimal(x["mass_upper"]) for x in categories[i:j])
        signs.append(contrast > 0)
        if slug == "mocho-huilo" and j == i+1:
            assert contrast > Decimal(["15601.10", "4490.20", "6014.92"][i])
    assert signs == [slug == "mocho-huilo"]*6
