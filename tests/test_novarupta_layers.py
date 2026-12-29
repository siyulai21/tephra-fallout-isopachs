"""Checks on the overlap inequalities, original volume arithmetic and draw accounting."""
from math import exp, log
import json

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from benchmarks import novarupta_draws as draws
from benchmarks import novarupta_omissions as omit
from benchmarks.novarupta_layers import Curve, LAYERS, aggregate, fixed_area, limit
from benchmarks.wrapped_angular.thin_fallout import bounds, report


# Feasible examples from varying all four coefficients within half a printed place.
# Compare Table 6 in Fierstein & Nathenson with Table 5a in Fierstein & Hildreth.
@pytest.mark.parametrize("layer,example,split_volumes,outputs", [
    ("A", Curve(335.96382, .05839566, 41.39494, .01403968), (1.50, 3.60, 5.10), (5.1, .48, .09)),
    ("B", Curve(136.99127, .05303351, 25.00511, .01591481), (.68, 1.65, 2.33), (2.3, .33, .14)),
    ("CDE", Curve(820.42909, .09957091, 34.22812, .02126900), (1.51, 1.19, 2.70), (2.7, .20, .07)),
    ("FGH", Curve(819.99359, .13007511, 37.38181, .01077489), (.82, 6.23, 7.05), (7.1, .80, .11)),
])
def test_continuous_examples_match_both_tables(layer, example, split_volumes, outputs):
    printed, split, half = LAYERS[layer]
    for key, step in (("proximal", .5), ("distal", .5), ("k", .0005), ("k1", half)):
        assert abs(getattr(printed, key) - getattr(example, key)) < step
    got = example.evaluate()
    assert abs(example.join - split) < .5
    for key, target in zip(("inner", "outer", "total"), split_volumes, strict=True):
        assert abs(got[key] - target) < .005
    for key, target, half in zip(("total", "thin", "fraction"), outputs, (.05, .005, .005), strict=True):
        assert abs(got[key] - target) < half
    # Appendix 1 gives bulk volumes in bands, before composition corrections.
    edges, bins = {"A": ([10], (2.64, 2.46)), "B": ([10], (.81, 1.51)),
                   "CDE": ([100, 10, 1], (1.03, .68, .79, .20)),
                   "FGH": ([100, 10], (.60, 2.46, 3.99))}[layer]
    limits = [0., *(max(log(example.proximal / h) / example.k, log(example.distal / h) / example.k1)
                     for h in edges), np.inf]

    def dv(x):
        return 2.e-5 * x * max(example.proximal * exp(-example.k * x), example.distal * exp(-example.k1 * x))

    for a, b, target in zip(limits[:-1], limits[1:], bins, strict=True):
        assert abs(quad(dv, a, b)[0] - target) < .005
    for key in ("total", "area", "cap", "excess", "thin"):
        assert limit(layer, -1).evaluate()[key] <= got[key] <= limit(layer, 1).evaluate()[key]


@pytest.mark.parametrize("layer", LAYERS)
def test_quad_and_positive_part(layer):
    curve = LAYERS[layer][0]
    edge = log(curve.distal) / curve.k1

    def dv(x):
        return 2.e-5 * x * max(curve.proximal * exp(-curve.k * x), curve.distal * exp(-curve.k1 * x))

    got = curve.evaluate()
    below = quad(dv, edge, np.inf)[0]
    inside = quad(dv, 0, edge, points=[curve.join])[0]
    assert got["thin"] == pytest.approx(below, abs=1.e-10)
    assert got["total"] == pytest.approx(inside + below, abs=1.e-10)
    assert got["cap"] == pytest.approx(below + edge**2 * 1.e-5)
    assert got["excess"] == pytest.approx(inside - edge**2 * 1.e-5)


def test_same_layer_marginals_can_give_different_tails():
    # Identical layer histograms, changing only overlap. Equality counts as thick.
    fields = np.array([[.5, 2., 0., 0.], [.5, 2., 0., 0.]])
    for shift, thin_total in [(0, 0.), (2, 1.)]:
        phases = np.array([fields[0], np.roll(fields[1], shift)])
        total = phases.sum(axis=0)
        assert total[total < 1].sum() == thin_total <= phases[phases < 1].sum()
        assert np.minimum(total, 1).sum() <= np.minimum(phases, 1).sum()
        assert np.maximum(total - 1, 0).sum() >= np.maximum(phases - 1, 0).sum()


def test_inside_radius_lower_bound_survives_numerical_and_rounding_errors():
    from benchmarks.wrapped_angular import wrapped_records
    from benchmarks.wrapped_angular.survey_extent import case_result
    from src.empirical_isopach.core.catalog import datasets

    record, = [r for r in wrapped_records(datasets()) if r["slug"] == draws.SLUG]
    row = pd.Series(case_result(record))
    low, high = report(draws.PACKET)["below_km3"]
    assert low < row.thin_km3 < high
    # Direct check inside a slightly smaller disk, independent of the hull integrator.
    with np.load(draws.PACKET / "median-grid.npz") as grid:
        r, y = grid["radii_km"], grid["log10_cm"]
    assert 643. < row.farthest_radius_km
    i = np.searchsorted(r, 643.)
    w = (643. - r[i-1]) / (r[i] - r[i-1])
    edge = (1. - w) * y[i-1] + w * y[i]
    assert max(edge.max(), y[i:].max()) < 0
    interior, _ = bounds(np.r_[r[:i], 643.], np.vstack((y[:i], edge)), 1., 16)
    assert interior > 2.006 > aggregate(1)["thin"]
    least, most = fixed_area(row.area_ge_1cm_km2)
    assert .124 < least < .126 and 1.382 < most < 1.383
    assert fixed_area(120000.)[1] == aggregate(1)["thin"]
    with pytest.raises(ValueError, match="break"):
        fixed_area(1.)
    assert low - row.beyond_farthest_km3 > aggregate(1)["thin"]
    assert row.grid_km3 - low - 1.e-5 * row.area_ge_1cm_km2 < aggregate(-1)["excess"]


def test_draw_identity_and_margin():
    expected = np.array([[17., 30.], [17., 18.]])
    group = np.array([[4., 6.], [5., 4.]])
    pair = np.stack([group, expected - group])
    results = [pair.copy() for _ in draws.RULES]
    results[-1][:, 1, 0] = [4., 13.]
    final = next(r for r in draws.summaries(expected, results)
                 if r["group"] == "near" and r["population"] == 2 and r["radial_order"] == draws.RULES[-1][0])
    assert final["draws"] == final["both_ok"] == 2 and final["both_switched"] == 1
    assert final["cap_switched"] == final["excess_switched"] == 1
    with pytest.raises(ValueError, match="coherent"):
        list(draws.summaries(expected[::-1], results))


def test_omission_and_near_group_membership():
    principal = omit.readings("principal")
    removed = omit.readings("no-hidden")
    assert len(removed) == len(principal) - 1
    assert removed == [r for r in principal if r["EvidenceID"] != "S82"]
    expected = np.array(json.loads((draws.PACKET / "earth-integrals.json").read_bytes())
                        ["joint_volume"]["final_draws_km3"])
    table = pd.read_csv(draws.HOME / "draws.csv")
    near = (abs(expected / 17.18 - 1.) <= .1).sum(axis=1)
    for order, _, _ in draws.RULES:
        rows = table[(table.radial_order == order) & (table.group == "near")]
        np.testing.assert_array_equal(rows.draws, near)
        window = (expected >= aggregate(-1)["total"]) & (expected <= aggregate(1)["total"])
        followup = table[(table.radial_order == order) & (table.group == "coefficient_totals")]
        np.testing.assert_array_equal(followup.draws, window.sum(axis=1))
    assert table.max_change_fraction.max() < .005
    assert not table.filter(like="_switched").fillna(0).to_numpy().any()


def test_released_omissions_match_input_membership_and_both_rules():
    table = pd.read_csv(draws.HOME / "omissions.csv").set_index("run")
    assert tuple(table.index) == omit.CASES
    for name, row in table.iterrows():
        sample, meta = omit.inputs(name)
        assert row.sites == len(sample.xy) and row.input_sha256 == meta["input_sha256"]
        assert row.S82_in_fit == (name not in {"no-hidden", "no-indexed"})
        assert row.regional_pass and row.max_change_fraction < .005
        assert row.cap_km3 + row.excess_km3 == pytest.approx(row.total_km3)
        assert min(row.cap_km3, row.coarse_cap_km3) > aggregate(1)["cap"]
        assert max(row.excess_km3, row.coarse_excess_km3) < aggregate(-1)["excess"]
