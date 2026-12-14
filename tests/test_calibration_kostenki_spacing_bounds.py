"""Manufactured controls for conditional call/put dominance, tails and decisions."""

from math import exp, log, sqrt

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr

from benchmarks.wrapped_angular import calibration_kostenki_bounds as base
from benchmarks.wrapped_angular import calibration_kostenki_spacing_bounds as b


def option(mu, variance, k, *, call):
    d = (mu-log(k))/sqrt(variance)
    m = exp(mu+.5*variance)
    return m*ndtr(d+sqrt(variance))-k*ndtr(d) if call else k*ndtr(-d)-m*ndtr(-d-sqrt(variance))


@pytest.mark.parametrize("z", [-2., -.01, 0., .02, 1.5])
def test_log_mean_and_variance_dominance_for_both_signs(z):
    s, delta, L, H, D = 1.3, .6, .47, .13, .15
    nu2 = .4
    large = nu2+delta**2
    left = min((s+H)*z, (s-L)*z)-D-.5*delta**2
    right = max((s+H)*z, (s-L)*z)+D
    for mu in (-D, .03, D):
        for g in (-L, -.1, H):
            for w in (0., (delta**2-g*g)/2., delta**2-g*g):
                actual = mu+(s+g)*z
                for k in (.1, 1., 4.):
                    assert option(left, large, k, call=False)+1.e-12 >= option(actual, nu2+w, k, call=False)
                    assert option(right, large, k, call=True)+1.e-12 >= option(actual, nu2+w, k, call=True)


def test_dropping_lower_shift_breaks_put_comparison():
    sigma2, extra, k = .1, .6, 20.
    a = option(0., sigma2, k, call=False)
    assert option(0., sigma2+extra, k, call=False) < a
    assert option(-extra/2., sigma2+extra, k, call=False) >= a


@pytest.mark.parametrize("upper", [False, True])
def test_piecewise_normal_inversions(upper):
    s, L, H = 1.2, .7, .3
    f = max if upper else min
    for x in (-2., -.2, 0., .1, 1.6):
        root = brentq(lambda z: f((s+H)*z, (s-L)*z)+x, -20., 20.)
        p = b.probability(np.asarray(x), s, L, H, upper=upper)
        assert abs(p-ndtr(-root)) < 1.e-12


def parameters(a):
    return {k: np.array(v)*a for k, v in dict(D=[.01, .3], d2=[.07, .2],
                                               L=[.13, .4], H=[.1, .25]).items()}


def test_zero_disk_recovers_original_sums_and_expansion_is_conservative(monkeypatch):
    law = base.Law([.3, .7], [-1.5, .4], [.7, 1.5], [.5, .81])
    x = 1.35
    full = law.sums(x, 512)
    zero, _, _ = b.sums(law, parameters(0.), x, 512)
    for key in full:
        np.testing.assert_allclose(full[key], zero[key], atol=1.e-14, rtol=0.)
    monkeypatch.setattr(base, "STEPS", (64, 256, 512))
    old = None
    for radius, a in [(0, 0.), (10, .01), (100, .1), (1000, 1.)]:
        row, history, checks = b.evaluate(law, parameters(a), radius, x, [0, 1])
        assert len(checks) == 4 and len(history) >= 2
        if old is not None:
            b.check_growth(old, row)
            with pytest.raises(ValueError, match="contracted"):
                b.check_growth(row, old)
        old = row


def test_strict_universal_direction_and_uncertified_reversal():
    assert b.classify(.003, .024999) == "high"
    assert b.classify(.976, .99) == "low"
    assert b.classify(.026, .974) == "covered"
    assert b.classify(.01, .025) == "unresolved"
    assert b.classify(.975, .98) == "unresolved"
    assert b.classify(.01, .04) == "unresolved"
    assert b.overlaps(dict(minus_left=.001, minus_right=.002, plus_left=.025, plus_right=.026))
    with pytest.raises(ValueError, match="Reversed"):
        b.classify(.1, .05)


def test_inversion_guard_and_nonpositive_threshold():
    law = base.Law([.5, .5], [-1., .2], [.07, .4], [.5, .9])
    with pytest.raises(ValueError, match="slope"):
        b.sums(law, parameters(1.), 1., 64)
    with pytest.raises(ValueError, match="threshold"):
        b.sums(law, parameters(0.), 0., 64)
