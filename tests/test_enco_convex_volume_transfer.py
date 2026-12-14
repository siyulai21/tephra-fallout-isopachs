"""Manufactured common-label transfers with and without a reading event."""

import numpy as np
import pytest
from scipy.special import log_ndtr, ndtr, ndtri
from scipy.optimize import minimize_scalar

from benchmarks.wrapped_angular import enco_convex_volume_transfer as transfer
from benchmarks.wrapped_angular import enco_moment_study as prior
from benchmarks.wrapped_angular.enco_overlap import TOL, LOG_TOL, Weights
from benchmarks.wrapped_angular.enco_overlap_data import POINT, HIGH64, LOW64, REF


def label_laws(points):
    # Both targets share the same observations. Their point weights
    # differ and their event probabilities also differ if present.
    point = np.log([[.4, .6], [.6, .4]])[:, None, :, None]
    logs = np.broadcast_to(point, (2, 1, 2, 6)).copy()
    if not points:
        event = np.log([[.25, .70], [.51, .42]])
        logs[..., REF] += event[:, None]
        logs[..., [1, 2, 3, 4]] += event[:, None, :, None]+np.array([-.02, .01, -.005, .002])
    return logs


@pytest.mark.parametrize("adverse", [False, True])
def test_event_probability_direction(adverse):
    x = label_laws(False)
    src, p, q = transfer.probabilities(x, LOW64, HIGH64, adverse)
    guard = 2.*LOG_TOL*adverse
    np.testing.assert_allclose(src[0], np.log([.51, .42])-.02-guard)
    np.testing.assert_allclose(p[0], np.log([.25, .70])+.01+guard)
    np.testing.assert_allclose(q[0], np.log([.51, .42])+.01+guard)
    assert all((a == 0.).all() for a in transfer.probabilities(label_laws(True), POINT, POINT, adverse))
    with pytest.raises(ValueError):
        transfer.probabilities(x, POINT, POINT, adverse)
    x[1, 0, 0, REF] += .02
    with pytest.raises(ArithmeticError):
        transfer.probabilities(x, LOW64, HIGH64, adverse)


def test_projected_shift_and_split():
    u = np.array([0., 2., 1.])
    d = np.array([0., 2., .5])
    a, b, error = transfer.displacement(u, 2., d)
    np.testing.assert_allclose(a, [0., 1., .5])
    np.testing.assert_allclose(b, [0., np.sqrt(3.), 0.])
    assert error < 1.e-14
    with pytest.raises(ArithmeticError):
        transfer.displacement(u, 2., d-.01*(u == 1.))
    with pytest.raises(ValueError):
        transfer.displacement(u, 0., d)


def test_inverse_roundtrip_preserves_zero_shift_and_extreme_caps():
    p = np.array([0., -1.e-14, -.04, -800., -1.e6, -1.e-100])
    q = np.array([-10., -.1, -.01, -200., -700., 0.])
    d = np.array([20., 1., 0., .5, 30., 0.])
    before, size, receipt = transfer.clip(p, q, d, np.log(np.ones(6)/6.))
    assert np.all(size <= q) and np.all(before <= p)
    assert size[2] == p[2] and size[5] == p[5]
    assert np.all(size[3:5] < p[3:5])
    assert np.isfinite(size).all()
    assert receipt["clip_error"] < 1.e-10
    assert receipt["clip_charge"] < 1.e-10
    for bad in (np.nan, -np.inf, .1):
        x = p.copy()
        x[3] = bad
        with pytest.raises(ValueError):
            transfer.clip(x, q, d, q)


def law(masses):
    a = np.log(masses)
    return Weights.from_logs(a, a)


def test_clipped_cost_is_never_a_normalized_event_cap():
    p, q = law([.4, .6]), law([.3, .7])
    d = np.array([0., .4])
    hp = np.array([.02, .03])
    hq = np.array([.6, .4])
    result, rows = transfer.combined(p, q, d, np.log(hp), np.log(hq), .5, 1.)
    physical = .3*.6+.7*.4
    clipped = .3*.02+.7*ndtr(ndtri(.03)-.4)
    assert result["q_direct"] == pytest.approx(physical)
    assert result["q_budget"] == pytest.approx(physical)
    assert result["clipped_sum"] == pytest.approx(clipped)
    assert result["clipped_budget"] == pytest.approx(clipped)
    assert result["p_direct"] == pytest.approx(.4*.02+.6*.03)
    assert len(rows) == 4 and result["clipped"] == 2


@pytest.mark.parametrize("budget", [0., .003, .12, .4])
def test_dual_bounds_direct_two_label_allocation(budget):
    p, q = np.array([.2, .8]), np.array([.55, .45])
    d = np.array([.7, .25])
    hp, hq = np.array([.13, .45]), np.array([.8, .25])
    result, rows = transfer.combined(law(p), law(q), d, np.log(hp), np.log(hq), budget, 1.)

    def reward(first):
        second = min(hq[1], max(0., (budget-q[0]*first)/q[1]))
        return p@np.minimum(hp, ndtr(ndtri([first, second])+d))

    high = min(budget/q[0], hq[0])
    best = max(reward(0.), reward(high))
    if high > 0.:
        root = minimize_scalar(lambda y: -reward(y), method="bounded", bounds=(0., high),
                               options=dict(xatol=1.e-15))
        best = max(best, -root.fun)
    assert all(row["objective"]+result["clip_charge"] >= best-1.e-10 for row in rows)
    assert result["priced"] >= best-1.e-10
    assert result["priced"] <= result["p_direct"]+1.e-10
    if budget:
        assert result["priced"]-best < 1.e-6


@pytest.mark.parametrize("adverse", [False, True])
@pytest.mark.parametrize("points", [False, True])
def test_complete_threshold_and_receipts(points, adverse):
    logs = label_laws(points)
    left, right = (POINT, POINT) if points else (LOW64, HIGH64)
    top = logs[1, :, :, POINT]+np.log([.1, 1.])
    sigma = np.array([[.2]])
    shifts = np.array([[1., 1.]])
    u = np.array([[2.5, 2.]])
    bump = 2.*LOG_TOL*adverse
    parameters = prior.parameters(logs, top, sigma, shifts, left, right, adverse)
    event = transfer.probabilities(logs, left, right, adverse)
    moment = top-logs[1, :, :, POINT]+bump
    old = dict(threshold_km3=2., p_previous=1., q_previous=.85, p_floor=0., q_floor=0.,
               global_markov=np.exp(parameters[-1])/2.)
    result, caps, prices = transfer.threshold(old, parameters, moment, event, u, points=points, adverse=adverse)
    assert 0. < result["p_upper"] <= result["p_direct"]+TOL
    assert 0. < result["q_upper"] <= result["q_direct"]+TOL
    assert len(prices) == 4 and len(caps) == 2 and all(x["evaluated"] == 2 for x in caps)
    assert result["p_upper"] <= result["p_unrefined"]+TOL
