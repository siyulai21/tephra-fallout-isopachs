"""Validate the frozen exceedance tables and the independent analytic controls."""

from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.wrapped_angular.enco_censored import CANDIDATES
from benchmarks.wrapped_angular.enco_envelope import CASES
from benchmarks.wrapped_angular.enco_moments import CELLS, ORDERS

ROOT = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance"
STUDY = ROOT / "enco-moments"


def test_all_orders_are_present_and_preserve_the_archived_disk_expectations():
    old = pd.read_csv(ROOT / "enco-envelope/ceilings.csv").set_index(["slug", "mode", "level"])
    floors = pd.read_csv(STUDY / "lower.csv").set_index(["slug", "mode", "threshold_km3"])
    assert floors.index.is_unique
    results = pd.read_csv(STUDY / "comparison.csv")
    orders = pd.read_csv(STUDY / "orders.csv")
    assert len(results) == 32 and len(orders) == len(results)*len(ORDERS)
    assert len(floors) == 24 and (floors.components == 225792).all()
    assert (floors.subdivisions == CELLS).all() and (floors.original_sectors == 24).all()
    assert (floors.sectors == 32).all() and (floors.log_lower >= floors.log_lower_original).all()
    np.testing.assert_allclose(np.log(floors.lower_probability), floors.log_lower, atol=1.e-10, rtol=0.)
    assert set(results.slug) == set(CASES) and set(results["mode"]) == set(CANDIDATES)
    for (slug, mode, level), rows in results.groupby(["slug", "mode", "level"]):
        control = old.loc[slug, mode, level]
        assert (rows.components == control.components).all()
        assert (rows.input_sha256 == control.input_sha256).all()
        assert (rows.cells == control.cells).all()
        np.testing.assert_allclose(rows.threshold_km3, [100., 1.e4, 1.e6, control.threshold_km3], rtol=1.e-9)
        assert (np.diff(rows.log_upper) <= 1.e-10).all()
        for r in rows.itertuples():
            t = r.threshold_km3
            a = floors.loc[slug, mode, t]
            assert a.input_sha256 == r.input_sha256 and a.lower_probability == r.lower_probability
            assert 0. <= r.lower_probability <= r.upper_probability <= r.best_single_order <= r.component_first
            assert r.component_first <= r.global_first <= 1.
            block = orders[(orders.slug == slug) & (orders["mode"] == mode) & (orders.level == level)
                           & (orders.threshold_km3 == t)]
            np.testing.assert_array_equal(block.order, ORDERS)
            assert (block.log_component_ratio <= block.log_global_ratio+1.e-10).all()
            np.testing.assert_allclose(np.log(block.global_upper), np.minimum(0., block.log_global_ratio), atol=1.e-10)
            np.testing.assert_allclose(np.log(block.component_upper), np.minimum(0., block.log_component_ratio), atol=1.e-10)
            np.testing.assert_allclose(np.log(control.upper_km3/t), block.log_global_ratio.iloc[0], atol=1.e-9, rtol=0.)
            assert block.global_upper.iloc[0] == r.global_first
            assert block.component_upper.iloc[0] == r.component_first
            assert block.component_upper.min() == r.best_single_order
    for _, block in orders.groupby(["slug", "mode", "order", "threshold_km3"]):
        assert list(block.level) == [0, 1]
        assert np.diff(block.log_component_ratio)[0] <= 1.e-8
        assert np.diff(block.log_global_ratio)[0] <= 1.e-8


def test_each_analytic_kernel_control_is_retained():
    tails = pd.read_csv(STUDY / "analytic.csv")
    moments = pd.read_csv(STUDY / "analytic-moments.csv")
    assert len(tails) == 48 and len(moments) == 56
    np.testing.assert_allclose(tails.log_oracle, tails.second_log_oracle, atol=1.e-10, rtol=0.)
    assert (tails.log_lower_original <= tails.log_lower).all()
    assert (tails.log_lower <= tails.log_oracle).all()
    assert (tails.log_oracle <= tails.log_upper).all()
    assert (tails.log_upper <= tails.log_upper_first).all()
    assert (moments.exact_joint_log_moment <= moments.upper_joint_log_moment).all()
    for table in (tails, moments):
        assert set(table["mode"]) == set(CANDIDATES)
        assert set(table.interval) == {False, True}
        assert set(table.level) == {0, 1}
        grouped = [a.drop(columns=["mode"]).reset_index(drop=True) for _, a in table.groupby("mode")]
        pd.testing.assert_frame_equal(*grouped)
    for _, rows in moments.groupby(["mode", "interval", "level"]):
        np.testing.assert_array_equal(rows.order, ORDERS)


def test_enco_probability_order_survives_idealized_component_retention():
    """A consequence of the old point weights, independent of Earth quadrature."""
    weights = pd.read_csv(ROOT / "enco-tail/enco-screen.csv")
    retained = weights[weights.population == "retained"]
    epsilon = .000054
    assert len(retained) == 6 and (1.-retained.posterior_mass < epsilon).all()
    f = pd.read_csv(STUDY / "lower.csv")
    f = f[f.slug == "mocho-enco"].set_index(["mode", "threshold_km3"]).sort_index()
    c = pd.read_csv(STUDY / "comparison.csv")
    c = c[(c.slug == "mocho-enco") & (c.level == 1)].set_index(["mode", "threshold_km3"]).sort_index()
    assert set(retained["mode"]) == set(f.index.get_level_values("mode"))
    floor = np.maximum(0., f.lower_probability-epsilon)/(1.-epsilon)
    ceiling = np.minimum(1., c.upper_probability/(1.-epsilon))
    original = floor.loc["crosswind-polar"]
    assert original.iloc[0] > .025 and original.loc[1.e4] > .01873
    for mode, cap in zip(CANDIDATES, (.01391, .003549), strict=True):
        assert (original.iloc[1:] > ceiling.loc[mode].iloc[1:]).all()
        assert ceiling.loc[mode, 1.e4] < cap
    assert floor.loc[CANDIDATES[0]].iloc[-1] == 0.
