"""Recheck archived pair and spanning-tree comparisons without refitting."""

from itertools import product

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.enco_filters import STUDIES
from benchmarks.wrapped_angular.enco_vent_pairs import EPS, LABELS, TOL
from benchmarks.wrapped_angular.enco_vent_pairs_study import ARCHIVED, FACTORS, PRIOR, RINGS


ID = ["slug", "mode", "inner_km", "outer_km", "factor"]
LEVELS = ("marginal", "adjacent", "full")


def unions():
    return pd.read_csv(STUDIES/"enco-vent-pairs/unions.csv")


def test_registered_archive_coverage_and_reference_endpoints():
    df = unions()
    context = pd.read_csv(PRIOR/"context.csv").set_index("slug")
    assert len(df) == 29*4*2 and not df.duplicated(ID).any()
    assert set(context.index) == set(df.slug)
    expected = {(a, b, f) for (a, b), f in product(RINGS, FACTORS)}
    for name, block in df.groupby("slug"):
        item = context.loc[name]
        assert block["mode"].nunique() == 1
        assert set(zip(block.inner_km, block.outer_km, block.factor)) == expected
        assert (block.input_sha256 == item.input_sha256).all()
        assert (block.posterior_sha256 == item.posterior_sha256).all()
        assert (block.components == item.components).all()
        assert (block.active == item.components-item.zero_weight_components).all()
    assert (df.pairs == 24*df.active).all()
    assert ((df.substituted >= 0) & (df.substituted <= df.pairs)).all()
    assert ((df.opposing_in_tree >= 0) & (df.opposing_in_tree <= df.active)).all()
    assert df.clip_error_bound.between(0., EPS).all() and (df.min_sd >= 0.).all()
    key = df.set_index(ID)
    old = pd.read_csv(PRIOR/"contrasts.csv.gz")
    earlier = old[old.population == ARCHIVED].set_index(ID).loc[key.index]
    previous = earlier[["any_lower", "any_upper"]].to_numpy()
    repeated = key[["marginal_lower", "marginal_upper"]].to_numpy()
    np.testing.assert_allclose(np.max(np.abs(previous-repeated), axis=1), key.marginal_error,
                               atol=1.e-14, rtol=0.)
    assert key.marginal_error.max() <= TOL
    tiny = pd.read_csv(PRIOR/"small-log.csv")
    prior = tiny[tiny.population == ARCHIVED].set_index(ID)
    common = key.index.intersection(prior.index)
    assert len(common) and len(common) == key.small_log_error.notna().sum()
    before = prior.loc[common, ["log_any_lower", "log_any_upper"]].to_numpy()
    after = key.loc[common, ["log_marginal_lower", "log_marginal_upper"]].to_numpy()
    error = np.max(np.abs(after-before)/(1.+np.abs(before)), axis=1)
    np.testing.assert_allclose(key.loc[common, "small_log_error"], error, atol=1.e-13, rtol=0.)
    assert np.isfinite(error).all() and np.max(error) <= TOL


def test_all_pairs_nested_with_explicit_both_tails_and_classifications():
    df = unions()
    probabilities = df[list(LABELS)].to_numpy()
    yes = df["log_"+pd.Index(LABELS)].to_numpy()
    no = df["log_complement_"+pd.Index(LABELS)].to_numpy()
    assert np.isfinite(probabilities).all() and ((0. <= probabilities) & (probabilities <= 1.)).all()
    np.testing.assert_allclose(np.exp(yes), probabilities, atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(np.logaddexp(yes, no), 0., atol=1.e-13, rtol=0.)
    order = [0, 2, 4, 5, 3, 1]
    for p in (yes[:, order], no[:, order[::-1]]):
        assert np.all(p[:, :-1] <= p[:, 1:]+TOL)
    for k, name in enumerate(LEVELS):
        lo = probabilities[:, 2*k]
        hi = probabilities[:, 2*k+1]
        width = df[name+"_width"]
        np.testing.assert_allclose(width, hi-lo, atol=1.e-13, rtol=0.)
        np.testing.assert_allclose(width, np.exp(df[name+"_log_width"]), atol=1.e-13, rtol=0.)
        expected = np.where(lo > .5+TOL, "above", np.where(hi < .5-TOL, "below", "unresolved"))
        np.testing.assert_array_equal(df[name+"_decision"], expected)
    key = ID[:-1]
    base = df[df.factor == 1.].set_index(key).sort_index()
    doubled = df[df.factor == 2.].set_index(key).sort_index()
    assert base.index.equals(doubled.index)
    # Doubling implies an increase but an upper bound may respond non-monotonically.
    assert (doubled.pair_lower <= base.tree_upper+TOL).all()


def test_half_threshold_counts_spatial_context_and_tiny_probabilities():
    df = unions()
    assert df.pairs.sum() == 48_420_288
    assert (df.marginal_decision == "unresolved").sum() == 32
    np.testing.assert_array_equal(df.adjacent_decision, df.full_decision)
    remain = df[df.full_decision == "unresolved"]
    assert set(zip(remain.slug, remain.inner_km, remain.outer_km, remain.factor)) == {
        ("mocho-enco", 0., 1., 1.), ("tambora", 0., 1., 1.),
        ("tambora", 1., 3., 1.), ("minoan", 1., 3., 1.),
    }
    one = df[(df.outer_km == 1.) & (df.factor == 1.) & (df.marginal_decision == "unresolved")]
    context = pd.read_csv(PRIOR/"context.csv").set_index("slug")
    assert len(one) == 7 and (context.loc[one.slug].nearest_km > 1.).all()
    low = one[one.full_decision == "below"]
    assert len(low) == 5 and (low.tree_upper < .35).all()
    above = df[(df.factor == 2.) & (df.full_decision == "above")]
    assert list(above.slug) == ["aira-osumi"] and above.outer_km.item() == 10.
    zero = df.tree_upper == 0.
    assert zero.sum() == 31 and np.isfinite(df.loc[zero, ["log_tree_upper", "log_pair_lower"]]).all().all()
