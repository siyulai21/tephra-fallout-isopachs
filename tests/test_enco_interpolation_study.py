"""Reconstruct aggregate checks without repeating the all-component disk sweep."""

from itertools import permutations, product

import numpy as np
import pandas as pd
from scipy.special import log_ndtr

from benchmarks.wrapped_angular.enco_censored import CANDIDATES, CROSSWIND_POLAR
from benchmarks.wrapped_angular.enco_filters import STUDIES
from benchmarks.wrapped_angular.enco_interpolation import PASSES, TOL
from benchmarks.wrapped_angular.enco_moments import ORDERS
from benchmarks.wrapped_angular.enco_rearrangement import STEPS
from benchmarks.wrapped_angular.enco_rearrangement_study import DIGEST, SLUG, frozen


CURRENT = STUDIES/"enco-interpolation"
EARLIER = STUDIES/"enco-rearrangement"
KEY = ["mode", "level", "steps", "strips"]


def read(name):
    return pd.read_csv(CURRENT/(name+".csv"))


def test_synthetic_controls_and_independent_geometric_evaluations():
    table = read("synthetic")
    assert len(table) == 144 and set(table.order) == {12, 24}
    assert set(table.perturbed) == {0, 1}
    assert set(table.covariance) == {"deterministic", "singular", "positive"}
    keys = ["order", "perturbed", "covariance", "functional", "parameter"]
    assert not table.duplicated(keys).any() and (table.log_direct <= table.log_upper+TOL).all()
    assert set(table[table.functional == "order"].parameter) == set(ORDERS)
    assert set(table[table.functional == "probability"].parameter) == {.001, .025, .5, .99, 1.}
    geom = read("geometry")
    assert len(geom) == 64 and set(geom.cells) == {512, 2048}
    assert set(geom.radial_divisions) == {64, 128} and set(geom.support) == {0., 1.}
    assert set(geom.power) == {1., 2.} and set(geom.scale_km) == {3., 12., 48., 192.}
    assert not geom.duplicated(["level", "support", "power", "scale_km", "radial_divisions"]).any()
    assert (geom.points > 0).all() and (geom[["signed_error_excess", "nesting_excess"]] <= TOL).all().all()
    transport = read("transport")
    assert len(transport) == 16 and set(transport.shapes) == {882}
    assert set(transport["mode"]) == set(CANDIDATES)
    assert not transport.duplicated(["mode", "scale_km", "steps"]).any()
    assert (transport.maximum_log_excess <= TOL).all()


def test_shared_gaussian_and_reduced_positive_quadrature_controls():
    iso = read("isotropic")
    assert len(iso) == 96 and set(iso.score_spacing) == set(STEPS)
    assert set(iso["mode"]) == set(CANDIDATES) and set(iso.steps) == {4, 8}
    assert (iso.fine_cells == iso.cells*iso.steps**2).all()
    np.testing.assert_allclose(iso.truth_log_probability, log_ndtr(np.log(100./iso.threshold_km3)), rtol=1.e-11)
    assert (iso.truth_log_probability <= iso.log_tangent+TOL).all()
    np.testing.assert_allclose(iso.log_tangent, iso.log_direct, atol=TOL, rtol=0.)
    assert (iso.maximum_moment_error <= TOL).all() and (iso.minimum_log_slack >= -TOL).all()
    reduced = read("reduced")
    assert len(reduced) == 56 and set(reduced.components) == {882}
    assert set(zip(reduced.radial_order, reduced.bearings)) == {(6, 16), (10, 32)}
    assert set(zip(reduced.steps, reduced.strips)) == set(PASSES)
    assert set(reduced["mode"]) == set(CANDIDATES) and set(reduced.order) == set(ORDERS)
    assert (reduced.quadrature_log_moment <= reduced.upper_log_moment+TOL).all()
    assert (reduced.component_overshoots >= 0).all() and (reduced.component_overshoots <= 882).all()
    np.testing.assert_array_equal(reduced.component_overshoots > 0, reduced.largest_log_norm_difference > TOL)
    assert (reduced.weight_error <= TOL).all()
    np.testing.assert_array_equal(reduced.nesting_excess.isna(), reduced.steps == 4)
    assert (reduced.nesting_excess[reduced.steps == 8] <= TOL).all()


def test_jacobian_remainder_explains_coarse_area_and_split_control():
    areas, split, reduced = read("areas"), read("split"), read("reduced")
    assert len(areas) == 16 and len(split) == 28
    assert (areas.remainder_lower_km2 > 0.).all() and (areas.remainder_upper_km2 > areas.remainder_lower_km2).all()
    assert (split.quadrature_log_moment <= split.upper_log_moment+TOL).all()
    keys = ["mode", "steps", "strips", "order"]
    old = reduced[reduced.radial_order == 6].set_index(keys).sort_index()
    new = split.set_index(keys).sort_index()
    pd.testing.assert_series_equal(old.upper_log_moment, new.upper_log_moment)
    for (n, angular, halved), group in areas.groupby(["radial_order", "bearings", "split"]):
        data = split if halved else reduced
        data = data[(data.radial_order == n) & (data.bearings == angular)]
        assert len(data) == 28
        allowance = 1.e-13*group.area_exact_km2
        assert (group.error_km2 >= group.remainder_lower_km2-allowance).all()
        assert (group.error_km2 <= group.remainder_upper_km2+allowance).all()
        np.testing.assert_allclose(data.area_km2, group.area_rule_km2.sum(), rtol=1.e-13)
        exact = group.area_exact_km2.sum()
        np.testing.assert_allclose(exact, np.pi*group.high_km.max()**2, rtol=1.e-13)
        deficit = 1.-group.area_rule_km2.sum()/exact
        if n == 6 and not halved:
            assert 1.e-6 < deficit < 5.e-6
        else:
            assert abs(deficit) < TOL and group.remainder_upper_km2.sum()/exact < TOL


def test_all_trials_and_moment_ratio_changes():
    expectation, table, probs = read("expectations"), read("orders"), read("comparison")
    trial_ids = {(mode, level, u, v) for mode, level, (u, v) in product(CANDIDATES, (0, 1), PASSES)}
    for data, count in ((expectation, 8), (table, 224), (probs, 64)):
        assert len(data) == count and set(data.slug) == {SLUG} and set(data.input_sha256) == {DIGEST}
        assert set(data.components) == {225792}
        assert set(data[KEY].itertuples(index=False, name=None)) == trial_ids
        np.testing.assert_array_equal(data.cells, 512*4**data.level)
        np.testing.assert_array_equal(data.vertices, np.where(data.level, 2112, 544))
    assert not expectation.duplicated(KEY).any() and not table.duplicated(KEY+["order", "threshold_km3"]).any()
    assert not probs.duplicated(KEY+["step", "threshold_km3"]).any()
    assert (expectation.lower_km3 <= expectation.upper_km3).all() and (expectation.mass_error <= TOL).all()
    nesting = expectation[["transport_excess", "basis_excess"]]
    np.testing.assert_array_equal(nesting.isna().all(axis=1), expectation.steps == 4)
    assert (nesting[expectation.steps == 8] <= TOL).all().all()
    earlier = pd.read_csv(EARLIER/"orders.csv").set_index(["mode", "level", "order", "threshold_km3"])
    by_id = expectation.set_index(KEY)
    for k, block in table.groupby(KEY):
        assert set(block.order) == set(ORDERS)
        first = block[block.order == 1.]
        np.testing.assert_allclose(np.exp(first.log_global_ratio)*first.threshold_km3,
                                   by_id.loc[k, "upper_km3"], rtol=1.e-11)
        for item in block.itertuples():
            old = earlier.loc[item.mode, item.level, item.order, item.threshold_km3]
            for name in ("global", "component"):
                diff = getattr(item, "log_"+name+"_ratio")-old["log_"+name+"_ratio"]
                np.testing.assert_allclose(diff, getattr(item, name+"_log_change"), atol=1.e-10, rtol=0.)


def test_probability_comparisons_and_refined_score_rules():
    q = read("comparison")
    old = pd.read_csv(EARLIER/"comparison.csv").set_index(["mode", "level", "step", "threshold_km3"])
    assert ((0. <= q.probability_lower) & (q.probability_lower <= q.combined_upper)).all()
    assert (q.log_implicit_secant <= q.log_combined_upper+1.e-10).all()
    assert (q.log_combined_upper <= q.log_implicit_tangent+1.e-10).all()
    assert (q.unresolved_log_contribution_upper <= q.log_implicit_tangent+1.e-10).all()
    assert q.unresolved_components.between(0, 225792).all() and q.moment_better_components.between(0, 225792).all()
    np.testing.assert_allclose(q.log_improvement, np.log(q.moment_upper/q.combined_upper), atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(q.combined_log_change, np.log(q.combined_upper/q.previous_combined), atol=1.e-10)
    np.testing.assert_allclose(q.moment_log_change, np.log(q.moment_upper/q.previous_moment), atol=1.e-10)
    for item in q.itertuples():
        earlier = old.loc[item.mode, item.level, item.step, item.threshold_km3]
        np.testing.assert_allclose([item.previous_combined, item.previous_moment, item.probability_lower],
                                   [earlier.combined_upper, earlier.moment_upper, earlier.probability_lower], rtol=1.e-11)
    for _, group in q.groupby(KEY+["threshold_km3"]):
        assert tuple(group.step) == STEPS
        assert np.diff(group.log_implicit_tangent).item() <= 1.e-10
        assert np.diff(group.log_implicit_secant).item() >= -1.e-10
        assert np.diff(group.log_combined_upper).item() <= 1.e-10


def test_strongest_full_model_verdicts_and_all_directed_orderings():
    q, decisions, ordering = read("comparison"), read("decisions"), read("ordering")
    controls = frozen("lower").set_index(["mode", "threshold_km3"])
    assert len(decisions) == 12 and len(ordering) == 24
    assert not decisions.duplicated(["mode", "threshold_km3"]).any()
    assert set(decisions["mode"]) == {CROSSWIND_POLAR, *CANDIDATES}
    for row in decisions.itertuples():
        old = controls.loc[(row.mode, row.threshold_km3), "lower_probability"]
        np.testing.assert_allclose(row.lower, old, rtol=1.e-11)
        chosen = q[(q["mode"] == row.mode) & (q.threshold_km3 == row.threshold_km3)]
        ceiling = 1. if row.mode == CROSSWIND_POLAR else chosen[
            ["combined_upper", "previous_moment", "previous_combined"]].min().min()
        np.testing.assert_allclose(ceiling, row.upper, rtol=1.e-11)
        assert 0. <= row.lower <= row.upper <= 1.
        assert row.percentile_975 == ("above" if row.lower > .025 else "at most" if row.upper <= .025 else "unresolved")
    for t, group in ordering.groupby("threshold_km3"):
        block = decisions[decisions.threshold_km3 == t].set_index("mode")
        assert set(zip(group["first"], group.second)) == set(permutations(block.index, 2))
        for item in group.itertuples():
            d = block.loc[item.first, "lower"]-block.loc[item.second, "upper"]
            np.testing.assert_allclose(d, item.lower_minus_upper, rtol=1.e-10, atol=1.e-25)
            assert item.established_larger == (d > 0.)
