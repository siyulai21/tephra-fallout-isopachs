"""Small finite controls for both point filters and the probability/expectation transfers."""

import numpy as np
import pytest

from benchmarks.wrapped_angular.enco_filters import (
    COVERAGE, FLOOR, POPULATIONS, accounting, membership, restrict, stage_mass,
)
from benchmarks.wrapped_angular.enco_pollena import transfer, verify_disk


def test_exact_weight_floor_and_minimum_prefix():
    # The sum is exactly 1 in this order. Equality with the floor is dropped.
    w = np.array([1.-2.*FLOOR, FLOOR, FLOOR])
    assert w.sum() == 1.
    prefix, final = membership(w)
    np.testing.assert_array_equal(prefix, [True, True, True])
    np.testing.assert_array_equal(final, [True, False, False])
    r = accounting(w)
    assert r["first_lost_count"] == 0 and r["second_lost_count"] == 2
    assert r["largest_removed_in_prefix"] == FLOOR
    assert r["second_loss_within_prefix"] == 2.*FLOOR
    w = np.r_[.999999, np.repeat(1.e-6/99., 99)]
    a, b = membership(w)
    assert a.sum() == 96 and b.sum() == 96
    # Input order for the tied tiny weights is immaterial for these counts.
    w = np.r_[.999999, np.repeat(1.e-6/250., 250)]
    r = accounting(w)
    assert r["prefix_count"] == 96 and r["retained_count"] == 1
    np.testing.assert_allclose(r["second_loss_within_prefix"], 95.*4.e-9/r["prefix_mass"])
    assert r["first_lost_count"] + r["second_lost_count"] == 250


def test_crossing_prefix_and_exact_mass_accounting():
    w = np.r_[np.repeat((COVERAGE-1.e-6)/100., 100), 1.1e-6, np.repeat(9.9e-6/10., 10)]
    r = accounting(w)
    assert r["prefix_count"] == 101 and r["retained_count"] == 101
    np.testing.assert_allclose(r["shortfall_before_last"], 1.e-6)
    np.testing.assert_allclose(r["excess_after_last"], 1.e-7)
    np.testing.assert_allclose(r["first_lost_mass"], 9.9e-6)
    assert r["second_lost_mass"] == 0.
    np.testing.assert_allclose([stage_mass(r, s) for s in POPULATIONS], [1., .9999901, .9999901])


def test_nested_population_transfers_with_rare_and_extreme_losses():
    levels = np.array([1., 10., 100.])
    # Different components survive in the two laws. Both omit enormous values.
    w, y = np.array([.72, .24, .039999, .000001]), np.array([2., 20., 1.e12, 125.])
    v, x = np.array([.19, .009999, .8, .000001]), np.array([.1, .04, .2, 1.e9])

    def survival(weights, values, index):
        return weights[index] @ (values[index, None] > levels) / weights[index].sum()

    base = [0, 1]
    low = survival(w, y, base)
    for a, b in (([0, 1, 2, 3], [0, 1, 2, 3]), ([0, 1, 2], [0, 2, 3]), (base, [0, 2])):
        lower, upper, minimum, maximum = transfer(levels, low, w[base].sum(), w[a].sum(), v@x, v[b].sum())
        np.testing.assert_array_less(lower, survival(w, y, a)+1.e-15)
        np.testing.assert_array_less(survival(v, x, b), upper+1.e-15)
        assert minimum <= w[a]@y[a]/w[a].sum()
        assert maximum+1.e-12 >= v[b]@x[b]/v[b].sum()
        for p, event in zip(survival(w, y, np.arange(4)), survival(w, y, a), strict=True):
            left, right = restrict(p, p, 1.-w[a].sum())
            assert left-1.e-14 <= event <= right+1.e-14
    assert w@y > 1.e8*(w[base]@y[base]/w[base].sum())


def test_invalid_populations_excluded():
    for bad in (np.zeros(2), [1.2, -.2], [.5, np.nan], [[1.]]):
        with pytest.raises(ValueError):
            membership(bad)
    for bounds in ((.2, .1, .2), (0., 1., 1.), (0., 1., -.1)):
        with pytest.raises(ValueError):
            restrict(*bounds)
    for args in (([10., 1.], [.2, .1], .8, .9, 4., 1.),
                 ([1., 10.], [.1, .2], .8, .9, 4., 1.),
                 ([1., 10.], [.2, .1], .9, .8, 4., 1.)):
        with pytest.raises(ValueError):
            transfer(*args)


def test_annulus_increase_cannot_be_hidden_by_an_improved_total():
    rows, bands = [], []
    for level, values in enumerate(([4., 8.], [2., 2., 3., 3.])):
        n, count = len(values), 32*2**level
        rows.append(dict(level=level, cells=n*count, radial=n, bearings=count, threshold_km3=4.*np.pi/3.,
                         area_km2=4.*np.pi, log_event_floor=0., log_event_ceiling=0., upper_km3=sum(values)))
        bands.extend(dict(level=level, low_km=i*2./n, high_km=(i+1)*2./n, upper_km3=value)
                     for i, value in enumerate(values))
    verify_disk(*rows, bands)
    bands[2]["upper_km3"] += .01
    bands[-1]["upper_km3"] -= .01
    with pytest.raises(ArithmeticError, match="Increased annular"):
        verify_disk(*rows, bands)
