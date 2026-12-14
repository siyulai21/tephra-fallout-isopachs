"""Manufactured tests for probability changes under planar normalization."""

import numpy as np
import pytest
from scipy.special import erf, ndtr, ndtri

from benchmarks.wrapped_angular import enco_overlap as audit
from benchmarks.wrapped_angular import enco_overlap_check as check
from benchmarks.wrapped_angular import enco_overlap_verify as replay


def exact(p):
    with np.errstate(divide="ignore"):
        return audit.Weights.from_logs(np.log(p), np.log(p))


@pytest.mark.parametrize("a,b,d", [
    ([], [], []), ([1.], [0.], [-.1]), ([0.], [0., 0.], [1.]),
    ([np.nan], [0.], [0.]), ([0.], [0.], [np.inf]), ([0.], [1.], [0.]),
])
def test_malformed(a, b, d):
    with pytest.raises(ValueError):
        audit.extremum(a, b, d)


def test_invalid_enclosure_and_support():
    with pytest.raises(ValueError, match="positive evidence"):
        audit.Weights.from_logs([-np.inf], [0.])
    with pytest.raises(ValueError, match="Inverted"):
        audit.Weights.from_logs([0.], [-1.])
    p, q = exact([1., 0.]), exact([1., 1.e-200])
    with pytest.raises(ValueError, match="support"):
        audit.transfer(p, q, [0., 0.], .1, 1.)
    with pytest.raises(ValueError, match="probability"):
        audit.transfer(p, p, [0., 0.], 2., .1)
    with pytest.raises(ValueError, match="positive integer"):
        audit.derivative_bracket(p.low, p.low, [0., 0.], 0)
    with pytest.raises(ValueError, match="exact weights"):
        audit.variation(p, audit.Weights.from_logs([-1., -1.], [1., 1.]), [0., 0.], point=True)


def test_tiny_weights_are_explicit_and_near_cancellation_is_bounded():
    result = audit.extremum([-4.e4, -1., -np.inf], [-2., -4.e4, -np.inf], [1., 1., 2.])
    assert result.tiny == 2 and 0. < result.width < 1.e-290
    assert result.low == np.exp(-2.)
    tied = audit.extremum([0.], [0.], [1.e-15])
    assert tied.low == tied.high == erf(1.e-15/np.sqrt(8.))
    nearly = audit.extremum([0.], [-1.e-15], [1.e-15])
    assert nearly.fallback == 1 and nearly.low == 0. and nearly.high > 0.
    assert nearly.high <= tied.high
    remote = audit.extremum([0.], [-50.], [.5])
    assert remote.tiny == 1 and remote.low == 0. < remote.width
    zero = audit.extremum([-np.inf], [-np.inf], [1.])
    assert zero.tiny == 0 and zero.low == zero.high == 0.
    # A subnormal shift may have no representable subdivision. Its closed
    # form includes a positive tiny allowance. Reject the failed diagnostic.
    d = np.nextafter(0., 1.)
    underflow = audit.extremum([0.], [0.], [d])
    assert underflow.tiny == 1 and underflow.low == 0. < underflow.high
    with pytest.raises(ArithmeticError, match="integrated probability"):
        audit.derivative_bracket([0.], [0.], [d], 32)


def test_derivative_nesting_and_reverse():
    p = exact([.2, .2, .4, .2, 0.])
    q = exact([.1, .2, .45, .25, 0.])
    d = [2., 1., .5, 0., 1.]
    result = audit.variation(p, q, d, point=True)
    low, high = audit.derivative_bracket(p.low, q.low, d, 32)
    a, b = audit.derivative_bracket(p.low, q.low, d, 128, chunk=1)
    assert low < a < result["state_low"] <= result["state_high"] < b < high
    assert abs(result["label_low"]-.1) < 1.e-14
    assert abs(result["forward"]-result["reverse"]) < 1.e-14
    assert result["state_high"] < result["affinity_tv_upper"]


def test_interval_weight_excess_contains_exact_result():
    p, q = exact([.1, .2, .7]), exact([.01, .4, .59])
    d = [0., .4, 1.]

    def surround(w):
        return audit.Weights.from_logs(w.low-.01, w.high+.01)

    x, y = surround(p), surround(q)
    exact_tv = audit.variation(p, q, d, point=True)
    enclosed = audit.variation(x, y, d, point=False)
    for kind in ("label", "state"):
        assert enclosed[f"{kind}_low"] < exact_tv[f"{kind}_low"]
        assert exact_tv[f"{kind}_high"] < enclosed[f"{kind}_high"]
    r = np.array([.1, .7, .2])
    achieved = np.exp(q.low)@ndtr(ndtri(r)+d)
    value, proposals = audit.transfer(x, y, d, np.exp(p.low)@r, enclosed["state_high"])
    assert achieved < value["best"] <= value["additive"]
    assert len(proposals) == 3 and all(achieved < z["objective"] for z in proposals)


def test_optimum_outside_search_never_extrapolates():
    p = exact([.5, .5])
    q = exact([np.exp(-100.), 1.])
    result, proposals = audit.transfer(p, q, [0., 0.], .7, .5)
    assert not result["bracketed"] and result["best"] == 1.
    assert all(-32. <= x["log_lambda"] <= 32. for x in proposals)


def test_direct_positive_integrals_and_event_transfer():
    assert len(list(check.weighted())) == 48
    examples = list(check.curves())
    assert len(examples) == 23
    assert examples[-1]["state_tv"] > .59 and examples[-1]["marginal_tv"] == 0.
    row = check.tilt(.8, -2., 1.)
    assert 0. < row["probit_slope"] < 1.
    assert row["prob_above_half"] < row["transfer"]
    other = check.disconnected()
    assert other["direct"] > other["would_be_upper"]


def test_vertex_positive_geometry():
    rows = list(check.geometry())
    assert len(rows) == 14
    assert all(x["log_direct"] < x["log_ceiling"] for x in rows)


def test_alternate_arithmetic_with_ties_and_underflow():
    p = np.log(np.array([.1, .6, .3, 1.]))
    q = np.log(np.array([.35, .2, .45, 1.]))
    p[-1], q[-1] = -4.e4, -2.e4
    d = np.array([.4, 0., 1., .5])
    a, b = replay.normalize(p-2., p+2.)
    w = audit.Weights.from_logs(p-2., p+2.)
    np.testing.assert_allclose([a, b], [w.low, w.high], atol=1.e-12)
    inc, mass = replay.direct(p, q, d)
    np.testing.assert_allclose(inc, audit.extremum(p, q, d).low, rtol=0., atol=1.e-14)
    assert 0. < mass < .4
    tied, none = replay.direct(q, q, np.zeros_like(d))
    assert tied == none == 0.
