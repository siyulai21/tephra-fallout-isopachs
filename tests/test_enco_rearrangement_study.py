"""Audit the sharp upper-bound experiment without rerunning full posterior calculations."""

import numpy as np
import pandas as pd
from scipy.special import log_ndtr

from benchmarks.wrapped_angular.enco_censored import CANDIDATES, CROSSWIND_POLAR
from benchmarks.wrapped_angular.enco_filters import POPULATIONS, STUDIES
from benchmarks.wrapped_angular.enco_moments import ORDERS
from benchmarks.wrapped_angular.enco_rearrangement import STEPS
from benchmarks.wrapped_angular.enco_rearrangement_study import DIGEST, SLUG, frozen


STUDY = STUDIES / "enco-rearrangement"


def read(name, *, survey=True):
    frame = pd.read_csv(STUDY / (name+".csv"))
    if survey:
        assert set(frame.input_sha256) == {DIGEST} and set(frame.slug) == {SLUG}
    return frame


def test_direct_scalar_controls_and_dependence_examples():
    paired, iso = read("paired", survey=False), read("isotropic", survey=False)
    assert len(paired) == 66 and len(iso) == 72
    assert set(iso.level) == {-1, 0, 1} and set(iso["mode"]) == set(CANDIDATES)
    np.testing.assert_allclose(iso.log_truth, log_ndtr(np.log(100.)-np.log(iso.threshold_km3)), rtol=1.e-11)
    assert set(paired.law) == {"constant", "mixed", "independent", "one_normal", "opposed", "wide", "narrow"}
    dependent = paired[paired.law.isin(("independent", "opposed", "one_normal"))]
    for _, block in dependent.groupby(["threshold_km3", "step"]):
        assert len(block) == 3 and block.log_limit.nunique() == 1
        assert block.log_tangent.nunique() == 1 and block.log_truth.nunique() >= 2
    assert np.isneginf(paired[(paired.law == "constant") & (paired.threshold_km3 == 2.)].log_truth).all()
    assert paired.unresolved.any() and not iso.unresolved.any()
    for frame in (paired, iso):
        assert (frame.log_truth <= frame.log_limit+1.e-8).all()
        assert (frame.log_secant <= frame.log_limit+1.e-8).all()
        assert (frame.log_limit <= frame.log_combined+1.e-8).all()
        np.testing.assert_allclose(frame.log_combined, np.minimum(frame.log_tangent, frame.log_moment))
        np.testing.assert_array_equal(frame.unresolved, np.isneginf(frame.log_secant) & np.isfinite(frame.log_limit))
    reduced = read("reduced", survey=False)
    assert len(reduced) == 16 and set(reduced.components) == {882}
    assert set(reduced["mode"]) == set(CANDIDATES)
    assert set(zip(reduced.radial_order, reduced.bearings, strict=True)) == {(6, 16), (10, 32)}
    assert (reduced.quadrature_log_expectation < reduced.disk_log_expectation).all()
    assert (reduced.quadrature_log_tangent < reduced.disk_log_tangent).all()


def test_every_moment_reproduced_then_both_sides_of_implicit_ceiling_nested():
    current, old = read("orders"), frozen("orders")
    trial = read("comparison")
    control = frozen("comparison")
    axes = ["mode", "level", "order", "threshold_km3"]
    assert len(current) == len(old) == 16*len(ORDERS)
    assert not current.duplicated(axes).any() and set(current.order) == set(ORDERS)
    for name in ("log_component_ratio", "log_global_ratio"):
        np.testing.assert_allclose(current.sort_values(axes)[name], old.sort_values(axes)[name],
                                   atol=1.e-9, rtol=0.)
    assert np.abs(current.global_log_difference).max() < 1.e-9
    assert np.abs(current.component_log_difference).max() < 1.e-9
    assert len(trial) == 32 and len(control) == 16
    assert set(trial.components) == {225792} and set(trial.cells) == {512, 2048}
    assert ((0. <= trial.probability_lower) & (trial.probability_lower <= trial.combined_upper)).all()
    assert (trial.log_implicit_secant <= trial.log_combined_upper+1.e-10).all()
    assert (trial.log_combined_upper <= trial.log_implicit_tangent+1.e-10).all()
    assert (trial.log_combined_upper <= np.log(trial.moment_upper)+1.e-10).all()
    assert (trial.moment_upper <= trial.component_first+1.e-12).all()
    assert (trial.component_first <= trial.global_first+1.e-12).all()
    np.testing.assert_allclose(trial.log_implicit_gap, trial.log_implicit_tangent-trial.log_implicit_secant,
                               atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(np.exp(trial.log_combined_upper), trial.combined_upper, rtol=1.e-11)
    np.testing.assert_allclose(trial.log_improvement, np.log(trial.moment_upper/trial.combined_upper),
                               atol=1.e-10, rtol=0.)
    assert (trial.unresolved_log_contribution_upper <= trial.log_implicit_tangent+1.e-10).all()
    assert ((trial.unresolved_components >= 0) & (trial.unresolved_components <= 225792)).all()
    assert ((trial.moment_better_components >= 0) & (trial.moment_better_components <= 225792)).all()
    for (mode, level, threshold), group in trial.groupby(["mode", "level", "threshold_km3"]):
        assert tuple(group.step) == STEPS
        prior = control[(control["mode"] == mode) & (control.level == level)
                        & np.isclose(control.threshold_km3, threshold, rtol=1.e-12)].iloc[0]
        assert prior.cells == group.cells.iloc[0]
        np.testing.assert_allclose(group.moment_upper, prior.upper_probability, rtol=1.e-9)
        np.testing.assert_allclose(group.global_first, prior.global_first, rtol=1.e-9)
        np.testing.assert_allclose(group.component_first, prior.component_first, rtol=1.e-9)
        assert np.diff(group.log_implicit_tangent).item() <= 1.e-10
        assert np.diff(group.log_implicit_secant).item() >= -1.e-10
        assert np.diff(group.log_combined_upper).item() <= 1.e-10


def test_two_stages_and_population_probability_implications():
    weights = read("filters").set_index("mode")
    assert weights.index.is_unique
    old = pd.read_csv(STUDIES / "enco-tail/enco-screen.csv")
    pop = read("populations")
    best = read("comparison")
    best = best[(best.level == 1) & (best.step == .25)]
    floors = frozen("lower")
    assert len(pop) == 36 and set(pop.population) == set(POPULATIONS)
    assert set(weights.index) == set(pop["mode"]) == {CROSSWIND_POLAR, *CANDIDATES}
    assert not pop.duplicated(["mode", "population", "threshold_km3"]).any()
    assert weights.loc[CROSSWIND_POLAR, "prefix_count"] == 41292
    assert weights.loc[CROSSWIND_POLAR, "archived_max_weight_error"] < 1.e-10
    for mode, w in weights.iterrows():
        earlier = old[(old["mode"] == mode) & (old.population == "retained")]
        np.testing.assert_array_equal(earlier.components, [w.retained_count]*2)
        np.testing.assert_allclose(earlier.posterior_mass, w.retained_mass, rtol=1.e-11)
        assert w.first_lost_count+w.second_lost_count+w.retained_count == w.components == 225792
        assert w.first_lost_count+w.prefix_count == 225792
        assert w.largest_removed_in_prefix < 1.e-8 < w.smallest_kept_in_prefix
        assert w.last_prefix_weight > w.next_weight
        assert w.shortfall_before_last > 0. and w.excess_after_last > 0.
        assert max(w.refinement_total_variation, w.screen_total_variation) < 1.e-10
        np.testing.assert_allclose(w.second_lost_mass/w.prefix_mass, w.second_loss_within_prefix, rtol=1.e-10)
        np.testing.assert_allclose(w.first_lost_mass+w.second_lost_mass, w.cumulative_lost_mass, rtol=1.e-10)
        np.testing.assert_allclose([w.prefix_mass+w.first_lost_mass, w.retained_mass+w.cumulative_lost_mass],
                                   1., atol=1.e-14, rtol=0.)
        lower = floors[floors["mode"] == mode].sort_values("threshold_km3").lower_probability.to_numpy()
        upper = (np.ones(4) if mode == CROSSWIND_POLAR else
                 best[best["mode"] == mode].sort_values("threshold_km3").combined_upper.to_numpy())
        for label, delta in zip(POPULATIONS, (0., w.first_lost_mass, w.cumulative_lost_mass), strict=True):
            rows = pop[(pop["mode"] == mode) & (pop.population == label)].sort_values("threshold_km3")
            np.testing.assert_allclose(rows.omitted_mass, delta, rtol=1.e-11)
            lo, hi = np.maximum(0., lower-delta)/(1.-delta), np.minimum(1., upper/(1.-delta))
            np.testing.assert_allclose(rows.lower_probability, lo, rtol=1.e-10)
            np.testing.assert_allclose(rows.upper_probability, hi, rtol=1.e-10)
            verdict = np.where(lo > .025, "above", np.where(hi <= .025, "at most", "unresolved"))
            np.testing.assert_array_equal(rows.percentile_975, verdict)


def test_precision_at_one_hundred_and_previous_sector_controls():
    trial = read("comparison")
    for j, step in enumerate(STEPS):
        part = trial[trial.step == step]
        failed = part[part.unresolved_components > 0]
        assert len(failed) == 5 and failed.unresolved_components.sum() == 2592
        assert failed[failed.threshold_km3 > 1.e12].unresolved_components.sum() == 2572
        row = failed[failed.threshold_km3 == 1.e6].iloc[0]
        assert row["mode"] == "tapered-advection" and row.level == 1 and row.unresolved_components == 20
        assert (failed.unresolved_log_contribution_upper < np.log(2.67e-229)).all()
        assert part.moment_better_components.sum() == (8639, 0)[j]
    fine = trial[(trial.step == .25) & (trial.level == 1) & (trial.threshold_km3 == 100.)]
    assert len(fine) == 2
    assert np.all(np.exp(fine.log_implicit_gap) < 1.0016)
    assert np.all(fine.probability_lower < .025)
    assert np.all(np.exp(fine.log_implicit_secant) > .025)
    archived = STUDIES / "continuous-volume"
    pop = read("populations")
    for name in ("full", "retained"):
        controls = pd.read_csv(archived/(name+".csv"))
        controls = controls[(controls.slug == SLUG) & (controls.cells == 4096)]
        assert len(controls) == (3 if name == "full" else 1)
        for r in controls.itertuples():
            assert r.input_sha256 == DIGEST
            a = pop[(pop["mode"] == r.mode) & (pop.population == name) & (pop.threshold_km3 > 100.)]
            historical = np.array([r.probability_floor_1e4, r.probability_floor_1e6, r.probability_floor_planet])
            transferred = a.sort_values("threshold_km3").lower_probability.to_numpy()
            assert np.all(transferred > historical) if name == "full" else np.all(transferred < historical)
