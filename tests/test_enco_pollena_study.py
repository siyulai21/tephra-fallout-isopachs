"""Recompute every published Pollena population consequence from the archived inputs."""

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.enco_censored import CANDIDATES, CROSSWIND_POLAR
from benchmarks.wrapped_angular.enco_filters import POPULATIONS, STUDIES
from benchmarks.wrapped_angular.enco_pollena import CASE, INPUT, REUSE, verify_disk


STUDY = STUDIES / "enco-pollena"


def read(name):
    table = pd.read_csv(STUDY / (name+".csv"))
    assert set(table.slug) == {CASE} and set(table.input_sha256) == {INPUT}
    return table


def test_archive_and_both_point_filters():
    f = read("filters").set_index("mode")
    assert len(f) == 3 and set(f.index) == {CROSSWIND_POLAR, *CANDIDATES}
    assert (f.components == 225792).all()
    assert (f.prefix_count+f.first_lost_count == f.components).all()
    assert (f.retained_count+f.second_lost_count == f.prefix_count).all()
    np.testing.assert_allclose(f.prefix_mass+f.first_lost_mass, 1., atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(f.retained_mass+f.cumulative_lost_mass, 1., atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(f.cumulative_lost_mass, f.first_lost_mass+f.second_lost_mass, rtol=1.e-10)
    np.testing.assert_allclose(f.second_lost_mass/f.prefix_mass, f.second_loss_within_prefix, rtol=1.e-10)
    assert (f.shortfall_before_last > 0.).all() and (f.excess_after_last > 0.).all()
    assert (f.last_prefix_weight > f.next_weight).all()
    assert (f.smallest_kept_in_prefix > 1.e-8).all() and (f.largest_removed_in_prefix < 1.e-8).all()
    assert (f.screen_total_variation < 1.e-10).all() and (f.refinement_total_variation < 1.e-10).all()
    old = f.loc[CROSSWIND_POLAR]
    assert old.archived_max_weight_error < 1.e-10 and f.archived_max_weight_error.count() == 1
    assert old.prefix_count == 9221 and old.retained_count == 9118
    np.testing.assert_allclose(old.prefix_mass, .999990005196734, rtol=1.e-11)
    audit = pd.read_csv(STUDIES / "enco-tail/point-wedges.csv").set_index("slug").loc[CASE]
    assert audit.input_sha256 == INPUT and audit.retained_components == old.retained_count
    np.testing.assert_allclose(old.retained_mass, audit.retained_mass, rtol=1.e-11)


def test_both_resolutions_and_disjoint_annuli():
    ceilings, rings = read("ceilings"), read("annuli")
    assert set(ceilings["mode"]) == set(rings["mode"]) == set(CANDIDATES)
    assert len(ceilings) == 4 and len(rings) == ceilings.radial.sum()
    assert (ceilings.components == 225792).all()
    for mode in CANDIDATES:
        subset = ceilings[ceilings["mode"] == mode].sort_values("level")
        annuli = rings[rings["mode"] == mode]
        verify_disk(*subset.to_dict("records"), annuli.to_dict("records"))
        assert subset.upper_km3.is_monotonic_decreasing
        np.testing.assert_allclose(subset.upper_km3/subset.threshold_km3, subset.upper_planet_probability)


def test_probability_and_expectation_comparisons_by_population():
    f = read("filters").set_index("mode")
    ceilings = read("ceilings").set_index(["mode", "level"])
    p, e = read("probabilities"), read("expectations")
    archived = pd.read_csv(STUDIES / "continuous-volume/retained.csv")
    r = archived[(archived.slug == CASE) & (archived.cells == 4096)].iloc[0]
    probs = REUSE*np.array([r.probability_floor_1e4, r.probability_floor_1e6, r.probability_floor_planet])
    old = pd.read_csv(STUDIES / "enco-censored/bounded-surveys.csv").set_index(["slug", "mode"])
    prior = old.loc[CASE, CROSSWIND_POLAR]
    assert prior.rows == 123 and prior.minima_as_points == 86 and prior.intervals == prior.upper_only == 0
    tilt = pd.read_csv(STUDIES / "enco-tilt/bounds.csv").set_index(["slug", "mode", "cells"])
    assert len(p) == 36 and len(e) == 12
    assert set(e.population) == set(POPULATIONS) and set(e["mode"]) == set(CANDIDATES)
    assert not e.duplicated(["mode", "level", "population"]).any()
    for row in e.itertuples(index=False):
        part = p[(p["mode"] == row.mode) & (p.level == row.level) & (p.population == row.population)]
        u = ceilings.loc[row.mode, row.level]
        t = np.array([1.e4, 1.e6, u.threshold_km3])
        np.testing.assert_allclose(part.threshold_km3, t, rtol=1.e-12)
        full = row.population == "full"
        a = 1. if full else f.loc[CROSSWIND_POLAR, row.population+"_mass"]
        b = 1. if full else f.loc[row.mode, row.population+"_mass"]
        left = probs*f.loc[CROSSWIND_POLAR, "retained_mass"]/a
        right = np.minimum(1., u.upper_km3/(t*b))
        np.testing.assert_allclose([row.original_mass, row.revised_mass], [a, b], rtol=1.e-13)
        np.testing.assert_allclose(part.original_lower, left, rtol=1.e-12)
        np.testing.assert_allclose(part.revised_upper, right, rtol=1.e-12)
        np.testing.assert_array_equal(part.original_strictly_higher, left > right)
        step = (t[2]-t[1])*left[2]+(t[1]-t[0])*left[1]+t[0]*left[0]
        np.testing.assert_allclose(row.original_step_floor_km3, step, rtol=1.e-12)
        np.testing.assert_allclose(row.revised_upper_km3, u.upper_km3/b, rtol=1.e-12)
        assert row.step_exceeds_upper == (step > row.revised_upper_km3)
        if full:
            floors = [REUSE*tilt.loc[CASE, CROSSWIND_POLAR, j].best_floor_km3 for j in (256, 512)]
            np.testing.assert_allclose([row.original_tilt_256_km3, row.original_tilt_512_km3], floors, rtol=1.e-12)
            np.testing.assert_allclose(row.original_bands_floor_km3, REUSE*prior.bands_floor_km3, rtol=1.e-12)
            assert row.bands_exceeds_upper == (row.original_bands_floor_km3 > row.revised_upper_km3)
            assert row.other_revised_mode != row.mode
            for mode, floor in ((row.mode, row.revised_tilt_256_km3),
                                (row.other_revised_mode, row.other_revised_tilt_256_km3)):
                np.testing.assert_allclose(floor, REUSE*tilt.loc[CASE, mode, 256].best_floor_km3, rtol=1.e-12)
            assert row.revised_tilt_256_km3 <= row.revised_upper_km3
            assert row.other_revised_strictly_higher == (row.other_revised_tilt_256_km3 > row.revised_upper_km3)
        else:
            for value in (row.original_bands_floor_km3, row.original_tilt_256_km3, row.original_tilt_512_km3,
                          row.revised_tilt_256_km3, row.other_revised_tilt_256_km3):
                assert np.isnan(value)
        strongest = max(step, row.original_tilt_256_km3, row.original_tilt_512_km3,
                        row.original_bands_floor_km3) if full else step
        assert row.original_strictly_higher == (strongest > row.revised_upper_km3)


def test_separately_registered_tapered_refinement_and_probability_transfers():
    from benchmarks.wrapped_angular.enco_pollena_refinement import check, conclusions, previous

    new = read("refinement")
    annuli = read("refinement-annuli")
    probs = read("refinement-probabilities")
    assert len(new) == 1 and len(annuli) == 64 and len(probs) == 9
    assert set(annuli["mode"]) == {CANDIDATES[1]} and set(annuli.level) == {2}
    row = new.iloc[0].to_dict()
    check(row, annuli)
    # The calculation consumes only the disk ledger. The other fields are
    # consequences being checked and must not enter the reconstruction.
    expected, also = conclusions({k: row[k] for k in previous("ceilings").columns})
    pd.testing.assert_frame_equal(new, pd.DataFrame([expected]), check_dtype=False, rtol=1.e-12, atol=0.)
    pd.testing.assert_frame_equal(probs, also.reset_index(drop=True), check_dtype=False,
                                  rtol=1.e-12, atol=0.)
    assert row["below_normalized_lower"] == (row["upper_km3"] < row["normalized_lower_km3"])
    assert row["below_rounded_normalized_lower"] == (row["upper_km3"] < 8.203)
    assert row["upper_km3"] < 4.523 < 8.203 < row["normalized_lower_km3"]
    assert row["normalized_lower_km3"] > 1.81*row["upper_km3"]
    parent = previous("annuli")
    children = annuli.upper_km3.to_numpy().reshape(-1, 2).sum(axis=1)
    assert (children < .9275*parent.upper_km3.to_numpy()).all()
    largest = np.argmax(parent.upper_km3.to_numpy()-children)
    assert parent.low_km.iloc[largest] == 6144 and parent.high_km.iloc[largest] == 9216
    assert parent.upper_km3.iloc[largest]-children[largest] > .708
    initial = previous("probabilities")
    assert (probs.revised_upper.to_numpy() <= initial.revised_upper.to_numpy()).all()
    np.testing.assert_allclose(probs.original_lower, initial.original_lower, rtol=1.e-12)
    np.testing.assert_allclose((probs.revised_mass*probs.threshold_km3*probs.revised_upper),
                               row["upper_km3"], rtol=1.e-12)
    np.testing.assert_array_equal(probs.original_strictly_higher, probs.original_lower > probs.revised_upper)
    np.testing.assert_array_equal(probs.original_strictly_higher, probs.threshold_km3 > 1.e4)
    assert np.all(probs.groupby("threshold_km3").revised_upper.max().to_numpy() <
                  np.array([.00045231, 4.524e-6, 4.176e-12]))
