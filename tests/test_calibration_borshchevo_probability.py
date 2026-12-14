"""Checks on strict endpoint handling and movement of Normal-mixture quantiles."""

from itertools import product
import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from benchmarks.wrapped_angular import calibration_borshchevo_probability as p


def test_closed_intervals_and_thin_section():
    assert p.outcomes(.025, .025) == p.outcomes(.975, .975) == ("covered",)
    assert p.sensitive(.025, .025) == ("low", "covered")
    assert p.sensitive(.975, .975) == ("covered", "high")
    assert p.outcomes(0., .025, open_left=True, open_right=True) == ("low",)
    assert p.outcomes(0., .025, open_left=True) == ("low", "covered")
    assert p.outcomes(.975, .999, open_left=True) == ("high",)
    assert p.outcomes(.024, .976) == p.ORDER
    assert p.sensitive(.01, .02) == ("low",)
    assert p.sensitive(.98, 1.) == ("high",)
    with pytest.raises(ValueError, match="Empty"):
        p.outcomes(.975, .975, open_left=True)


def test_quantile_guard_and_weight_sum():
    law = p.Curves([1.+9.e-11], [[3., -1.]], [[.5, .7]])
    for level in p.LEVELS:
        x, err, left, right = law.inverse(level)
        np.testing.assert_allclose(x, [3.+.5*ndtri(level), -1.+.7*ndtri(level)], atol=2.e-15)
        assert err.max() < 1.e-15 and min(left.min(), right.min()) > 1.e-9
    separated = p.Curves([.5, .5], [[-20.], [20.]], [[.1], [.1]])
    with pytest.raises(ValueError, match="Lost numerical"):
        separated.inverse(.5)
    for weights in ([.5, .51], [2., -1.], [np.nan, .5]):
        with pytest.raises(ValueError, match="probabilities"):
            p.Curves(weights, separated.mean, separated.left)
    with pytest.raises(ValueError, match="scales"):
        p.Curves([1.], [[0.]], [[0.]])


def test_probability_and_inverse_extrema_at_all_corners():
    w = [.3, .7]
    m = np.array([-2., 1.])
    s = np.array([.4, .8])
    dm, ds = np.array([.8, .6]), np.array([.1, .3])
    shifts = np.asarray(list(product([-1., 1.], repeat=4))).T
    law = p.Curves(w, m[:, None]+dm[:, None]*shifts[:2], s[:, None]+ds[:, None]*shifts[2:])
    base = p.Curves(w, m[:, None], s[:, None])
    lo, hi = p.envelope(base, dm, ds, ds*2., [.2, .1])
    for x in np.linspace(-4., 4., 23):
        assert lo.cdf(x)[0] == pytest.approx(law.cdf(x).min(), abs=2.e-15)
        assert hi.cdf(x)[0] == pytest.approx(law.cdf(x).max(), abs=2.e-15)
    for level in p.LEVELS:
        roots = law.inverse(level)[0]
        assert lo.inverse(level)[0][0] == pytest.approx(roots.max(), abs=2.e-13)
        assert hi.inverse(level)[0][0] == pytest.approx(roots.min(), abs=2.e-13)
    with pytest.raises(ValueError, match="continuity"):
        p.envelope(law, dm, ds, ds, [.2, .1])


def test_archived_probability_is_enough_for_an_upper_limit():
    # Equality in Jensen for one component with the minimum SD.
    floor = .045
    sd = np.sqrt(floor)
    probability = float(ndtr(3.))
    expected = 12.*np.exp(sd*(ndtri(.975)-3.))
    assert p.archive_upper(probability+p.CDF_ERROR) == pytest.approx(expected)
    weights = [.31, .69]
    law = p.Curves(weights, [[.2], [-1.]], [[.87], [1.]])
    measured = law.cdf(np.log(12.))[0]
    assert p.archive_upper(measured) >= np.exp(law.inverse(.975)[0][0])
    for h in (.04, .15, .25):
        assert law.cdf(np.log(12.)-h)[0] >= ndtr(ndtri(measured)-h/sd)
    with pytest.raises(ValueError, match="Invalid"):
        p.archive_upper(.5)
