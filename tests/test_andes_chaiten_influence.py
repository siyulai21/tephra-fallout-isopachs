"""The coastal comparison is conditional. Reconstruct its inputs, accounting and scope."""
import json

import numpy as np
import pandas as pd
import pytest

from benchmarks import andes_chaiten_influence as influence

COASTAL_PACKET = "bb92df99beedc5c2a6e05dedec0b7a7149a0df4d417e617218183bc260da858f"


def test_signed_coastal_surveys_and_global_changes():
    results = influence.verify(influence.OUT).set_index("scenario")
    assert results["observations"].tolist() == [328]+[329]*6
    assert results["method"].tolist() == ["signed"]*2+["refit"]*5
    assert results["regional_numerics_passed"].all() and results["integration_passed"].all()
    stamp = json.loads((influence.OUT/"receipt.json").read_text())["packets"]
    assert stamp["coastal"]["posterior_sha256"] == COASTAL_PACKET
    assert all(v["passed"] and v["map_difference"] == 0 for v in stamp.values())
    volumes = results["median_map_km3"]
    increases = volumes.iloc[1:]/volumes.iloc[0]-1
    np.testing.assert_allclose(100*increases, [12.17, 11.38, 9.48, 15.51, 10.86, 8.50], atol=.005)
    assert volumes.iloc[0] == pytest.approx(.33986244356995765)
    assert volumes.iloc[1] == pytest.approx(.38122153760533406)


def test_eastern_change_exceeds_four_fifths_under_both_integration_rules():
    rows = pd.read_csv(influence.OUT/"fields.csv", nrows=2)
    # The earlier table preserves the absolute relative difference of quadrature
    # rules. Use both possible signs for each model, without assuming cancellation.
    change = rows.median_map_km3.diff().iloc[-1]
    west = rows.W_km3.diff().iloc[-1]
    err = (rows.max_relative_refinement*rows.median_map_km3).sum()
    west_err = (rows.W_km3*rows.W_refinement).sum()
    assert .834 < 1-(west+west_err)/(change-err) < 1-(west-west_err)/(change+err) < .839
    inside = rows[["NE30_km3", "SE30_km3", "W30_km3"]].sum(axis=1)
    assert inside.diff().iloc[-1]/change == pytest.approx(.84191225)
    # A small total difference does not certify each directional partition.
    assert rows.max_relative_refinement.max() < .000001 < .01 < rows.NE_refinement.min()


def test_first_coverage_gap_and_last_sample_are_separate():
    p = np.zeros(len(influence.KM))
    p[[1, 2, -1]] = .1
    result = list(influence.reach(p, {"control": 0}))
    assert result[0]["n_at_or_above"] == 3
    assert result[0]["gaps"] == 1 and result[0]["outer_ge"]
    assert result[0]["first_km"] == .5 and result[0]["last_km"] == 150
    assert result[1]["last_km"] == -1 and not result[1]["outer_ge"]
    observed = pd.read_csv(influence.OUT/"reach.csv")
    assert observed.gaps.max() == 0
    edge, = observed.loc[observed.outer_ge].itertuples()
    assert (edge.scenario, edge.ray, edge.level_mm, edge.last_km) == ("4-mm", "right", .1, 150)


def test_pointwise_field_remains_in_tension_at_earlier_observation():
    sites = pd.read_csv(influence.OUT/"sites.csv")
    before = sites.query("scenario == 'omit'").set_index("site")
    after = sites.query("scenario == 'coastal'").set_index("site")
    assert before.loc["village", "q975_mm"] < .1
    assert after.loc["village", "median_mm"] < 2 < after.loc["village", "q975_mm"]
    assert 1 < before.loc["F30", "q025_mm"] < after.loc["F30", "q025_mm"]
    assert after.loc["F30", "median_mm"] > 2*before.loc["F30", "median_mm"]


def test_receipt_compatibility_requires_both_exact_revisions():
    from benchmarks.andes_chaiten_replay import matches

    archived = json.loads((influence.OUT / "receipt.json").read_bytes())
    del archived["packets"]
    current = influence.recipe()
    assert matches(archived, current)
    assert matches(current, current)
    assert not matches(current, archived)
    for recipe in [archived, current]:
        changed = dict(recipe["scorer_sha256"], **{"andes_chaiten_challenge.py": "0" * 64})
        assert not matches(archived, dict(recipe, scorer_sha256=changed))
        assert not matches(dict(recipe, scorer_sha256=changed), current)
    assert not matches(archived, dict(current, spacing_m=500))
