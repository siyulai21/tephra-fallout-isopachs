"""Cross-check full-prior tilt receipts and all disjoint radial contributions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from benchmarks.wrapped_angular.enco_censored import CASES, CONTROLS, CANDIDATES, RADII
from benchmarks.wrapped_angular.enco_tilt import HALF_ANGLES

ROOT = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance"
STUDY = ROOT / "enco-tilt"


def test_complete_tilt_cohort_and_sector_totals():
    prior = pd.read_csv(ROOT / "enco-censored/bounded-surveys.csv").set_index(["slug", "mode"])
    totals = pd.read_csv(STUDY / "bounds.csv")
    bands = pd.read_csv(STUDY / "bands.csv")
    assert len(totals) == 40 and set(totals.slug) == set(CASES+CONTROLS)
    assert len(bands) == totals.bands.sum()
    assert set(zip(totals.slug, totals["mode"], strict=True)) == set(prior.index)
    for (slug, mode), rows in totals.groupby(["slug", "mode"]):
        old = prior.loc[slug, mode]
        assert list(rows.cells) == ([256] if mode in CANDIDATES else [256, 512])
        for r in rows.itertuples():
            assert old.input_sha256 == r.input_sha256 and old.components == r.components == 225792
            assert old.bands_floor_km3 == r.previous_floor_km3
            assert r.terms == len(HALF_ANGLES)*r.components*r.bands
            assert 0 < r.coordinate_terms <= r.terms
            assert r.half_degrees in HALF_ANGLES and r.log_contribution <= r.best_log_floor+1.e-8
            for k in ("log_event_floor", "log_event_ceiling"):
                np.testing.assert_allclose(getattr(r, k), old[k], atol=1.e-8, rtol=0.)
            block = bands[(bands.slug == slug) & (bands["mode"] == mode) & (bands.cells == r.cells)]
            assert len(block) == r.bands and (block.input_sha256 == r.input_sha256).all()
            np.testing.assert_array_equal(block.start, RADII[-1-r.bands:-1])
            np.testing.assert_array_equal(block.end, RADII[-r.bands:])
            assert (block.best_log_floor+1.e-8 >= block.fixed_log_floor).all()
            assert (block.best_log_floor+1.e-8 >= block.norm_log_floor).all()
            for name in ("best", "fixed", "norm"):
                logged = name+"_log_floor"
                total = logsumexp(block[logged])
                np.testing.assert_allclose(total, getattr(r, logged), atol=1.e-8, rtol=0.)
                np.testing.assert_allclose(total, np.log(getattr(r, name+"_floor_km3")), atol=1.e-8, rtol=0.)
            if np.isfinite(old.ceiling_km3):
                assert r.best_floor_km3 <= old.ceiling_km3


def test_enclosed_expectations_and_pirehueico_numerator_identity():
    totals = pd.read_csv(STUDY / "bounds.csv")
    disks = pd.read_csv(ROOT / "enco-envelope/ceilings.csv")
    fine = disks[disks.level == 1].set_index(["slug", "mode"])
    for r in totals.itertuples():
        if (r.slug, r.mode) in fine.index:
            assert r.best_floor_km3 < fine.loc[r.slug, r.mode].upper_km3
    identity = json.loads((STUDY / "pirehueico-checks.json").read_text())
    original = totals[~totals["mode"].isin(CANDIDATES)]
    a = original[(original.cells == 256) & (original.slug == identity["slug"])].iloc[0]
    assert a.input_sha256 == identity["input_sha256"]
    np.testing.assert_allclose(a.best_floor_km3, identity["initial_floor_km3"], rtol=1.e-9)
    normal, taper = CANDIDATES
    enco = totals[totals.slug == "mocho-enco"]
    normalized = enco[enco["mode"] == normal].iloc[0]
    assert fine.loc["mocho-enco", taper].upper_km3 < normalized.fixed_floor_km3 <= normalized.best_floor_km3


def test_every_leading_sector_has_a_converged_direct_untilted_check():
    totals = pd.read_csv(STUDY / "bounds.csv")
    leading = pd.read_csv(STUDY / "leading-check.csv")
    controls = pd.read_csv(ROOT / "enco-censored/bounded-surveys.csv").set_index(["slug", "mode"])
    keys = ["slug", "mode", "cells"]
    expected = totals.set_index(keys)
    assert expected.index.is_unique
    checks = leading.groupby(keys)
    assert set(checks.groups) == set(expected.index)
    for key, rows in checks:
        item = expected.loc[key]
        prior = controls.loc[key[0], key[1]]
        assert 2 <= len(rows) <= 4 and list(rows.order) == [16, 32, 48, 64][:len(rows)]
        assert set(rows.input_sha256) == {item.input_sha256}
        assert set(rows.group_id) == {item.group_id} and set(rows.shape_id) == {item.shape_id}
        assert set(rows.events) == {prior.intervals+prior.upper_only}
        np.testing.assert_allclose(rows.registered_log_term, item.log_contribution, atol=1.e-11, rtol=0.)
        np.testing.assert_allclose(rows.jensen_log_slack, rows.jensen_log_term-item.log_contribution,
                                   atol=1.e-10, rtol=0.)
        assert rows.max_log_change.isna().sum() == 1 and np.isnan(rows.max_log_change.iloc[0])
        terms = ["jensen_log_term"]
        if rows.events.iloc[0] <= 3:
            terms.append("box_log_term")
            assert rows.box_log_term.notna().all()
            assert rows.box_log_term.iloc[-1]+1.e-8 >= rows.jensen_log_term.iloc[-1]
            if rows.events.iloc[0] == 0:
                np.testing.assert_array_equal(rows.box_log_term, rows.jensen_log_term)
        else:
            assert rows.box_log_term.isna().all()
        change = np.abs(np.diff(rows[terms].to_numpy(), axis=0)).max(axis=1)
        np.testing.assert_allclose(rows.max_log_change.iloc[1:], change, atol=1.e-10, rtol=0.)
        assert rows.max_log_change.iloc[-1] <= 1.e-8
        assert rows.jensen_log_slack.iloc[-1] >= -1.e-8


def test_posthoc_pirehueico_denominator_substitution_without_changing_the_numerator():
    """Same conditional event, sector numerator and prior on both geographic resolutions."""
    slug = "mocho-pirehueico"
    candidates = pd.read_csv(STUDY / "bounds.csv")
    boundaries = pd.read_csv(ROOT / "enco-envelope/ceilings.csv")
    inputs = pd.read_csv(ROOT / "enco-censored/bounded-surveys.csv").set_index(["slug", "mode"])
    lower, upper = {}, {}
    for mode in CANDIDATES:
        source = inputs.loc[slug, mode]
        assert source.rows == 30 and source.intervals == 3 and source.upper_only == 0
        assert source.minima_as_points == 1 and source.shared_coordinates == 0
        rows = candidates[(candidates.slug == slug) & (candidates["mode"] == mode)]
        assert len(rows) == 1 and rows.iloc[0].cells == 256
        tilt = rows.iloc[0]
        levels = boundaries[(boundaries.slug == slug) & (boundaries["mode"] == mode)].sort_values("level")
        np.testing.assert_array_equal(levels.cells, [512, 2048])
        assert set(levels.input_sha256) == {tilt.input_sha256} == {source.input_sha256}
        assert set(levels.components) == {tilt.components} == {source.components} == {225792}
        np.testing.assert_equal(tilt.log_event_ceiling, source.log_event_ceiling)
        np.testing.assert_equal(tilt.log_event_floor, source.log_event_floor)
        assert levels.log_event_floor.nunique() == levels.log_event_ceiling.nunique() == 1
        floor = levels.log_event_floor.iloc[0]
        improved = levels.log_event_ceiling.iloc[0]
        assert tilt.log_event_floor <= floor < improved < tilt.log_event_ceiling
        numerator = tilt.best_log_floor+tilt.log_event_ceiling
        new = np.exp(numerator-improved)
        check = tilt.best_floor_km3*np.exp(tilt.log_event_ceiling)/np.exp(improved)
        np.testing.assert_allclose(new, check, rtol=1.e-10)
        upper[mode] = levels.upper_km3.min()
        # Far larger than the serialization error. Not a floating-point certificate.
        lower[mode] = new*np.exp(-1.e-7)
        assert tilt.best_floor_km3 < lower[mode] < upper[mode]
    normalized, tapered = CANDIDATES
    assert upper[tapered] < 80.609 < 139.59 < lower[normalized]
