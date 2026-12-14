"""Synthetic checks before any unscreened field integration."""

from itertools import product
from math import exp, log, sqrt

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks.wrapped_angular import calibration_kostenki_bounds as average
from benchmarks.wrapped_angular import calibration_kostenki_unscreened_precision as s


def test_fixed_budget_half_widths():
    for rate, v, expected in ((.95, .024, [.0911, .0626, .0440]),
                              (.5, .024, [.1247, .0892, .0607]),
                              (.95, .002, [.0286, .0193, .0133])):
        got = [100*s.planning(2**p, rate, v)[0] for p in (18, 19, 20)]
        np.testing.assert_allclose(got, expected, rtol=0., atol=.00005)
    assert s.PAIRS == 2**20 and s.CELLS == 32 and s.BLOCK == 4096
    assert s.LOSS == log(1600)
    with pytest.raises(ValueError):
        s.planning(10, 0., 1.)


def test_uniform_boundaries_and_independent_streams():
    for value in (0., 1., -1., np.inf, np.nan):
        with pytest.raises(ValueError, match="uniform"):
            s.stratify([value])
    v = np.ones(32)*.5
    v[-1] = np.nextafter(1., 0.)
    with pytest.raises(ValueError, match="boundary"):
        s.stratify(v)
    inputs = [s.stream(k, j).random((60, 32)) for k, j in product(range(2), range(3))]
    assert len(set(t.tobytes() for t in inputs)) == 6
    np.testing.assert_array_equal(inputs[1], s.stream(0, 1).random((60, 32)))
    assert np.all(np.diff(s.stratify(inputs[5]), axis=1) > 0.)


def test_label_probability_error_displacement_guard():
    for rate in (.3, .5, .95, 1.):
        radius = s.cdf_guard(rate)
        assert 0. < radius <= s.GUARD
        for slope in s.SLOPES:
            d = s.correction(np.asarray(slope))
            assert rate*radius*(slope-2.*d) >= s.PROPOSAL_TV*slope-1.e-22
    for rate in (0., .005, .25, 1.01):
        with pytest.raises(ValueError):
            s.cdf_guard(rate)


@pytest.mark.parametrize("m,sd,nu", [(1.2, .2, .3), (.8, 1.5, 1.4), (-1.1, .7, .9)])
def test_auxiliary_integrands_versus_independent_adaptive_quadrature(m, sd, nu):
    # Across all rows this uses the ordinary midpoint rule with 8192 cells.
    shifts = np.repeat(((np.arange(256)+.5)/256)[:, None], 32, axis=1)
    value, error = s.conditional(np.full(256, m), sd*sd, nu, shifts)
    assert error < 1.e-9
    for j, (name, t) in enumerate(s.CASES):
        if name == "single":
            direct = ndtr((m-log(t))/sqrt(sd**2+nu**2))
        else:
            direct, _ = average.adaptive(m, sd, nu, t, upper=name == "plus")
        assert abs(value[:, j].mean()-direct) < .5/8192+1.e-9
    with pytest.raises(ValueError):
        s.conditional([m], 0., nu, shifts[:1])
    with pytest.raises(ValueError):
        s.conditional([m], sd**2, nu, shifts[:1, :-1])


def test_moment_inequality_for_distinct_bounded_pairs():
    p = np.array([.15, .3, .55])
    ratio = np.array([1., 0., .75])
    obs = np.array([0., .5, 1.])
    for lam in s.SLOPES:
        d = float(s.correction(np.asarray(lam)))
        assert 0. < 2*d < lam
        for t in (0., .02, .5, .8, 1.):
            z = ratio*(obs-t)
            v = z-p@z
            for direction in (-1., 1.):
                integral = sum(p[i]*p[j]*exp(direction*lam*(v[i]+v[j])-d*(z[i]-z[j])**2)
                               for i, j in product(range(3), repeat=2))
                assert integral <= 1.+1.e-14


def test_bisection_against_quadratic_roots_and_extreme_limits():
    rng = np.random.default_rng(1726)
    ratios = rng.random((2, 2048))
    values = rng.random((2, 2048, 4))
    values[:, :, 0], values[:, :, 1] = 0., 1.
    for pairs in (ratios, ratios[[0, 0]], np.ones_like(ratios)):
        bounds = s.invert(s.grouped(pairs, values, 16))
        mean = np.sum(pairs[:, :, None]*values, axis=(0, 1))/pairs.sum()
        np.testing.assert_allclose(bounds.mean, mean, atol=1.e-12, rtol=0.)
        assert bounds.lower[0] == 0. and bounds.upper[1] == 1.
        assert bounds.max_error < 1.e-12
        assert np.all((0. < bounds.lower[2:]) & (bounds.upper[2:] < 1.))
    untouched = s.invert(s.grouped(np.zeros_like(ratios), values, 32))
    assert not untouched.denominator and np.all(np.isnan(untouched.mean))
    assert np.all(untouched.lower == 0.) and np.all(untouched.upper == 1.)
    with pytest.raises(ValueError):
        s.grouped(ratios, values, 6)


def test_same_marginal_rounding_propagation_under_mixture():
    # Include conditional sds reaching the smallest allowed value.
    weights = np.array([.65, .35])
    deviations = np.array([.3/sqrt(2.), .8])
    for x in np.linspace(-6., 6., 97):
        mean = np.array([x, x+.4])
        primary, low = (weights@ndtr((mean-log(t))/deviations) for t in (1.4, 1.35))
        assert primary <= low <= s.single_bound(primary)
    assert s.single_bound(0.) == s.GUARD
    assert s.single_bound(1.) == 1.
    with pytest.raises(ValueError):
        s.single_bound(1.+1.e-15)
