"""Integrity of the fixed 29-case numerical study, independent of live case changes."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmarks.wrapped_angular.enco_transport import MODES

STUDY = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance/enco-tail"
THRESHOLDS = ("1e4", "1e6", "planet")
DIAGNOSTICS = ["expectation_km3", *[f"{side}_{k}" for k in THRESHOLDS for side in ("lower", "upper")]]


def close(a, b):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), atol=1.e-15, rtol=1.e-8)


def test_study_grid_pairs_and_family_contributions():
    all_cases = pd.read_csv(STUDY / "posterior-tails.csv")
    screen = pd.read_csv(STUDY / "enco-screen.csv")
    for table, keys, count in [(all_cases, ["slug"], 29),
                               (screen, ["mode", "population"], 6)]:
        paired = table.groupby(keys)
        assert len(paired) == count
        assert len(table) == 2*count
        for _, rows in paired:
            np.testing.assert_array_equal(rows[["radial_order", "bearings", "phase"]],
                                          [[12, 72, .5], [20, 144, .25]])
        assert np.isfinite(table[DIAGNOSTICS]).all().all()
        assert (table.expectation_km3 > 0.).all()
        for key in THRESHOLDS:
            lo, hi = table["lower_" + key], table["upper_" + key]
            assert ((lo >= 0.) & (lo <= hi + 1.e-15) & (hi <= 1.)).all()
    by_case = all_cases[all_cases.radial_order == 20].set_index("slug")
    enco = by_case.loc["mocho-enco"]
    families = pd.read_csv(STUDY / "enco-families.csv")
    close(families.weight.sum(), 1.)
    close(families[DIAGNOSTICS].sum(), enco[DIAGNOSTICS])
    # Direct observation-space conditioning, independently of production fitting.
    refits = all_cases.assign(mode="crosswind-polar")
    refits = refits[refits.slug == "mocho-enco"].set_index(["mode", "radial_order"])
    for _, row in screen[(screen.population == "retained") & (screen["mode"] == "crosswind-polar")].iterrows():
        fit = refits.loc[(row["mode"], row.radial_order)]
        assert row.components == fit.components
        close(row[DIAGNOSTICS], fit[DIAGNOSTICS])
    norm = json.loads((STUDY / "normalization.json").read_text())
    assert norm["max_log_weight_error"] < 1.e-8
    assert norm["components"] == norm["finite_log_weights"] == screen.components.max()
    cross = norm["normalized_laws_archive_weights"]["expectation_floor_km3"]
    assert cross/norm["normalized_ceiling_km3"] > 1.e19
    wedge = json.loads((STUDY / "wedge.json").read_text())
    points = pd.read_csv(STUDY / "point-wedges.csv").set_index("slug")
    assert len(points) == 7
    for slug, row in points.iterrows():
        assert row.input_sha256 == by_case.loc[slug].input_sha256
        assert row.retained_components == by_case.loc[slug].components
        close(np.log(row.expectation_floor_km3), row.log_expectation_floor_km3)
        assert 0. < row.largest_contribution_floor_km3 <= row.expectation_floor_km3
    close(wedge["expectation_floor_km3"], points.loc["mocho-enco"].expectation_floor_km3)


def test_survival_counts_and_legacy_replay():
    archive = pd.read_csv(STUDY / "posterior-tails.csv")
    fine = archive[archive.radial_order == 20].set_index("slug")
    survival = pd.read_csv(STUDY / "survival.csv")
    for slug, group in survival.groupby("slug"):
        row = fine.loc[slug]
        assert (group.posterior_sha256 == row.posterior_sha256).all()
        assert group.planet.sum() == 1
        assert (group.draws == row.draws).all()
        assert (np.diff(group.volume_km3) > 0.).all()
        for key in ("exceedances", "lower", "upper"):
            assert (np.diff(group[key]) <= 1.e-12).all()
        for key, region in zip(THRESHOLDS, (group.volume_km3 == 1.e4, group.volume_km3 == 1.e6,
                                            group.planet), strict=True):
            point = group.loc[region].iloc[0]
            assert row["draws_over_" + key] == point.exceedances
            close([row["lower_" + key], row["upper_" + key]], [point.lower, point.upper])
        assert group.loc[group.exceedances == 0, "volume_km3"].min() == row.draw_max_km3
    enco = fine.loc["mocho-enco"]
    replay = json.loads((STUDY / "legacy-replay.json").read_text())
    assert replay["matches_archived_draws"]
    assert replay["posterior_sha256"] == enco.posterior_sha256
    assert replay["draws"] == enco.draws
    close(replay["archived_quantiles_km3"], replay["fine_quantiles_km3"])
    close(replay["archived_quantiles_km3"][-1], enco.draw_q975_km3)


@pytest.mark.parametrize("folder", [STUDY, *[STUDY / mode for mode in MODES]])
def test_stratified_budget_aggregation(folder):
    table = pd.read_csv(folder / "replicates.csv")
    summary = json.loads((folder / "stratified.json").read_text())
    assert len(summary["posterior_sha256"]) == 64
    packet = summary["packet"]
    expected = folder.name if folder != STUDY else "crosswind-polar"
    assert packet["mode"] == expected
    assert packet["input_sha256"] == json.loads((STUDY / "wedge.json").read_text())["input_sha256"]
    release_lo, release_hi = np.asarray(packet["simultaneous_95pct_mc_ranges_km3"]).T
    q_independent = np.asarray(summary["16384"]["weighted_quantiles_km3"])
    assert np.all((release_lo <= q_independent) & (q_independent <= release_hi))
    if folder == STUDY:
        replay = json.loads((folder / "legacy-replay.json").read_text())
        assert summary["posterior_sha256"] == replay["posterior_sha256"]
        assert packet["draws"] == replay["draws"]
        close(packet["reported_quantiles_km3"], replay["archived_quantiles_km3"])
    assert set(table.per_scale) == {4096, 16384}
    for count, part in table.groupby("per_scale"):
        info = summary[str(count)]
        assert part.replicate.tolist() == list(range(info["replicates"])) == list(range(8))
        assert (part.draws == 4*count).all()
        assert part.draws.sum() == info["draws"]
        q = np.asarray(info["weighted_quantiles_km3"])
        lo, hi = np.array(info["simultaneous_95pct_mc_ranges_km3"]).T
        assert np.all((lo <= q) & (q <= hi))
        assert np.all(np.diff(q) > 0.)
        repq = part[[f"refined_grid_{label}_km3" for label in ("lower", "median", "upper")]].to_numpy()
        assert np.all((repq.min(axis=0) <= q) & (q <= repq.max(axis=0)))
        close(sum(info["upper_tail_core_fractions"].values()), 1.)
        assert 0 <= info["upper_tail_median_fraction_beyond_300_km"] <= 1.


def test_crossed_component_laws_reproduce_full_diagonal_on_both_grids():
    full = pd.read_csv(STUDY / "enco-screen.csv")
    full = full[full.population == "full"].set_index(["mode", "radial_order"]).sort_index()
    table = pd.read_csv(STUDY / "enco-exchange.csv")
    modes = ("crosswind-polar", *MODES)
    assert len(table) == 18
    assert set(zip(table.conditional_law, table.weight_source, table.radial_order, strict=True)) == {
        (law, weight, order) for law in modes for weight in modes for order in (12, 20)
    }
    diagonal = table[table.conditional_law == table.weight_source].set_index(
        ["conditional_law", "radial_order"]).sort_index()
    assert diagonal.index.tolist() == full.index.tolist()
    close(diagonal[DIAGNOSTICS], full[DIAGNOSTICS])
    assert np.isfinite(table[DIAGNOSTICS]).all().all()
    assert (table.expectation_km3 > 0.).all()
    for key in THRESHOLDS:
        lo, hi = table["lower_" + key], table["upper_" + key]
        assert ((lo >= 0.) & (lo <= hi) & (hi <= 1.)).all()
    for _, rows in table.groupby("radial_order"):
        values = rows.set_index(["conditional_law", "weight_source"]).expectation_km3
        archive, normalized, tapered = modes
        assert abs(values[archive, normalized]/values[normalized, normalized]-1.) < .0021
        assert values[archive, tapered] > values[archive, archive] > values[tapered, archive]
