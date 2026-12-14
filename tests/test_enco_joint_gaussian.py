"""Static archive, Fréchet decomposition, Gaussian CDF and remainder controls."""
from itertools import product

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks.wrapped_angular.enco_joint_checks import controls
from benchmarks.wrapped_angular.enco_joint_gaussian import (
    CDF_ERROR, Limits, ORDERS, bivariate, defects, evaluate, event_box, factor, select,
)
from benchmarks.wrapped_angular.enco_joint_limits import (
    Band, archive, collect, controls as examples, frechet, law, pair, point, summary,
)


def test_gaussian_checks_include_signed_bounds_and_duplicate():
    checks = controls()
    assert {k: len(v) for k, v in checks.items()} == {"owen": 209, "defects": 7, "synthetic": 63}
    assert max(r["error"] for r in checks["owen"]) < 1.e-12
    assert max(r["error"] for r in checks["defects"]) < 1.e-11
    assert max(r["order_error"] for r in checks["synthetic"]) < 1.e-10
    duplicates = [x for x in checks["synthetic"] if x["case"] == "duplicate"]
    for event in range(3):
        v = {x["kind"]: x["integrated"] for x in duplicates if x["event"] == event}
        assert v["h"] < v["j"] < v["a"]


def test_equal_marginals_can_hide_a_large_change_in_either_contribution():
    for row in examples():
        expected = row["exact"]
        assert row["delta_j_low"] == pytest.approx(expected)
        assert row["delta_d_low"] == pytest.approx(expected)
        assert row["delta_"+row["example"]+"_low"] == pytest.approx(expected)
        assert row["delta_a_low"] == row["delta_b_low"] == row["delta_i_low"] == 0.
        assert row["delta_completion_low"] == 0.
        assert row["hidden_j_010"] == row["hidden_d_010"] == "yes"


def test_marginal_only_records_and_opposite_cdf_signs():
    data = archive()
    rows = collect(data)
    assert len(rows) == 210 and len(summary(rows)) == 108
    first = rows[0]
    a, _, _ = data[first["slug"]][1][first["first"], first["threshold"]]
    assert first["delta_a_low"] <= -float(a["difference"]) <= first["delta_a_high"]
    assert all(r["abs_d_low"] == 0. and r["hidden_d_010"] != "yes" for r in rows)


def test_covariance_envelopes_match_complete_piecewise_grid():
    grid = np.linspace(0., 1., 9)
    intervals = [Band(x, y) for x in grid for y in grid if x <= y]
    for a, b in product(intervals, repeat=2):
        result = frechet(a, b)
        x = grid[(a.low <= grid) & (grid <= a.high)]
        y = grid[(b.low <= grid) & (grid <= b.high)][:, None]
        upper = np.minimum(x, y)-x*y
        lower = np.maximum(0., x+y-1.)-x*y
        assert result["d"] == Band(lower.min(), upper.max())
        assert result["j"].intersect(result["i"]) == result["i"]


def test_hidden_requires_both_margins_below_cutoff_after_guards():
    p = law(point(.5), point(.5), point(.5), point(.3), point(.3))
    q = law(point(.49), point(.5), point(.2), point(.2), point(.2))
    row = pair(p, q, point(.5), point(.5), point(.49), point(.5))
    assert row["hidden_j_010"] == "open"
    assert row["hidden_j_025"] == "yes"
    assert row["delta_label_low"]+row["delta_residual_low"] == pytest.approx(row["delta_d_low"])


def test_legendre_remainder_is_a_refinement_at_all_supported_orders():
    for n in ORDERS:
        d = defects(n)
        assert len(d) == 16*n and not any(d[:2*n]) and min(d[2*n:]) > 0.
        for r in (0., .2, .75, .94, .99, .999999999999):
            assert 0. <= factor(n, r) <= min(1., r+1.e-10)**(2*n+1)+1.e-14
    c = np.eye(2)*.99999999999
    plan = select(np.eye(2), np.eye(2), c, .01)
    assert plan.order == 24 and not plan.goal_met and plan.remainder == 1.


def test_broadcast_and_propagation_of_widened_signed_endpoints():
    r = np.array([0., .4, -.8])
    grid = np.array([-.5, .1, .99, 4., -1.])[:, None]
    cdf = bivariate(grid, grid+1., r)
    assert cdf.shape == (5, 3)
    np.testing.assert_allclose(cdf[:, 0], ndtr(grid[:, 0])*ndtr(grid[:, 0]+1.), atol=1.e-14)
    lo = np.array([[-np.inf, -np.inf], [-.3, -np.inf], [-.3, -.2]])
    hi = np.broadcast_to([.5, .4], lo.shape)
    interval = event_box(lo, hi, .32)
    np.testing.assert_allclose(interval.high-interval.low, np.array([2., 4., 8.])*CDF_ERROR, atol=2.e-15)
    a, b, c = np.eye(2), np.array([[1., .32], [.32, 1.]]), np.array([[.6, -.15], [.1, .2]])
    cuts = np.tile([.9, .7], (3, 4, 1))
    result, _, _ = evaluate(a, b, c, cuts, lo[:, None], hi[:, None], .1)
    for k in range(3):
        single, _, _ = evaluate(a, b, c, cuts[k, 0], lo[k], hi[k], .1)
        np.testing.assert_allclose(result.low[k], single.low, atol=1.e-15)
        np.testing.assert_allclose(result.high[k], single.high, atol=1.e-15)
    assert (result.low <= result.high).all()


def test_singularities_and_empty_intervals_fail():
    with pytest.raises(np.linalg.LinAlgError):
        select(np.eye(2), np.eye(2), np.eye(2), .5)
    with pytest.raises(ValueError):
        evaluate(np.eye(2), np.eye(2), np.zeros((2, 2)), [.5, .4], [-1., -1.], [1., 1.],
                 .5, coincident=True)
    with pytest.raises(ArithmeticError):
        Limits(np.array([.5]), np.array([.4])).verify()
    with pytest.raises(ValueError):
        bivariate(0., .2, 1.1)
    with pytest.raises(ValueError):
        Band(.3, .5).intersect(Band(0., .2))
