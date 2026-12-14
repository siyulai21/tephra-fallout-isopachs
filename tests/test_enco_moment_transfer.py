"""Small manufactured controls for conditional volume limits."""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr, ndtri

from benchmarks.wrapped_angular.enco_moment_checks import controls, exact
from benchmarks.wrapped_angular.enco_moment_transfer import (
    Budget, compare, direct, log_caps, log_density, power, tangency,
)


def test_manufactured_field_and_threshold_controls():
    result = controls()
    assert {k: len(v) for k, v in result.items()} == {"joins": 72, "budgets": 9, "fields": 4}
    assert max(row["error"] for v in result.values() for row in v) < 1.e-8
    by_name = {row["example"]: row for row in result["budgets"]}
    assert by_name["inactive"]["choice"] == "zero"
    assert by_name["binding"]["choice"] != "zero"
    assert by_name["zero_cap"]["p_upper"] == 0.
    assert by_name["one_cap"]["p_upper"] == 1.
    assert by_name["rare"]["p_upper"] > 0.
    assert by_name["tiny_shift"]["p_upper"] == pytest.approx(.61, abs=1.e-10)
    for row in result["fields"]:
        assert row["q"] <= row["gaussian"] <= row["markov"]
        assert row["p"] <= row["p_upper"] <= row["p_direct"]
        assert row["q_error"] < 1.e-12


def test_joint_broadcast_and_continuous_limits():
    levels = np.array([-np.inf, -900., -60., -2., -1., 0., 1., 3., 10., np.inf])
    sd = np.array([0., 1.e-13, 1.e-5, .01, .1, .5, 1., 3., 4.])[:, None]
    m, c = log_caps(levels[None], tangency(sd))
    assert m.shape == c.shape == (len(sd), len(levels))
    assert np.all(c <= m) and np.all(np.isneginf(c[:, 0]))
    assert (np.diff(c, axis=1) >= 0.).all()
    assert np.array_equal(m[0], c[0])
    assert np.allclose(m[1], c[1], rtol=0., atol=1.e-11)
    assert np.all(c[3:, 1:6] < m[3:, 1:6])
    assert np.all(c[:, -1] == 0.)
    assert np.isfinite(c[:, 1:]).all()


def test_exact_log_normal_control_and_mixing_at_half_join():
    for sd in (.02, .3, 1., 2., 4.):
        root = brentq(lambda y: log_density(y)-log_ndtr(y)-np.log(sd), -sd, 12.)
        point = sd*(root+.5*sd)
        x = np.array([point-np.log(2.), point+1., point+4.])
        _, bound = log_caps(x, tangency(sd))
        truth = log_ndtr(x/sd-.5*sd)
        assert np.all(bound >= truth-1.e-12)
        np.testing.assert_allclose(bound[1:], truth[1:], atol=1.e-12)
        assert bound[0] == pytest.approx(log_ndtr(root)-np.log(2.), abs=2.e-9)


def test_remote_log_probability_quantile_and_atom():
    # The ordinary source CDF underflows at -40, but power at d=40 is one half.
    shift = np.array([40., 1., 0., 1.e-20])
    x = np.array([log_ndtr(-40.), -np.inf, -820., 0.])
    z, y = power(x, shift)
    assert z[0] == pytest.approx(-40., abs=1.e-10)
    assert np.exp(y[0]) == pytest.approx(.5, abs=1.e-10)
    np.testing.assert_array_equal(y[1:], x[1:])
    q = np.array([0., -np.inf, -1000., -np.inf])
    out = direct(q, x, shift)
    assert out["upper"] == pytest.approx(.5, abs=1.e-10)
    assert out["reserve"] > 0.


def test_zero_source_lower_and_flat_ties():
    p = np.log([.6, .2, .2])
    q = np.array([np.log(.6), -np.inf, -np.inf])
    d = np.array([0., 0., .4])
    h = np.log([.9, .8, .2])
    auction = Budget.prepare(p, q, d, h)
    result = auction.price(0., .1)
    expected = .1+.2*.8+.2*ndtr(ndtri(.2)+.4)
    assert result["objective"] == pytest.approx(expected, abs=1.e-12)
    assert result["ties"] == 1
    assert result["active_cost"] == 0.
    assert result["capped"] == 2


def test_conditional_prices_against_independent_constrained_optima():
    # Independent inverse of the scalar Lagrange multiplier, with a cap
    # on the first label active at the larger budgets.
    a, b = np.array([.45, .2, .35]), np.array([.1, .5, .4])
    d = np.array([.3, .6, 2.])
    cap = np.array([.2, .7, .8])

    def solution(t):
        z = (np.log(a/b)-t)/d-.5*d
        return np.minimum(cap, ndtr(z))

    for r in (1.e-7, .01, .1, .25, .65):
        root = brentq(lambda t: b@solution(t)-r, -30., 30.)
        truth = a@ndtr(ndtri(solution(root))+d)
        result, attempts = compare(exact(a), exact(b), d, np.log(cap), r, 1.)
        assert result["bracketed"]
        assert result["p_upper"] == pytest.approx(truth, abs=1.e-10)
        assert min(row["objective"] for row in attempts) >= truth-1.e-13
        assert {row["proposal"] for row in attempts} == {"left", "right", "unit", "zero"}


@pytest.mark.parametrize("sigma", [-1.e-5, 4.1, np.inf, np.nan])
def test_invalid_inputs(sigma):
    with pytest.raises(ValueError):
        tangency(sigma)
    with pytest.raises(ValueError):
        log_caps(np.array([np.nan]), tangency(0.))
    with pytest.raises(ValueError):
        power(np.array([.1]), np.array([.2]))
    with pytest.raises(ValueError):
        Budget.prepare([0.], [0.], [-.1], [-.1])
