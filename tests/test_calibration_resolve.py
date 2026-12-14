"""Check monotone decisions on both sides of the reporting threshold and rounded TV limits."""

import numpy as np
import pytest
from scipy.special import log_ndtr, ndtr

from benchmarks.wrapped_angular.calibration_resolve import (
    BLOCK, N, best_repeat, event_limit, independent_bounds, scores, unresolved,
)


def test_flags_and_rounded_scores_are_nested_in_both_directions():
    first = np.array([-1., .8, 0., -12., 15.])
    second = np.array([.5, -.2, 0., -10., 12.])
    threshold = np.array([.3, -.5, 0., 0., 0.])
    sd = .5
    step = np.array([-1., -1.e-10, -1.e-11, 0., 1.e-11, 1.e-10, 1.])[:, None]
    noise = threshold-first+step
    shift = (second-first)/sd**2
    atom = log_ndtr((threshold-second)/sd)-log_ndtr((threshold-first)/sd)
    args = .5*(first+second), shift, threshold, atom
    a = scores(noise+first, *args)
    b = scores(noise+second, *args)
    np.testing.assert_array_equal(a[0], atom)
    np.testing.assert_array_equal(a[2], a[3])
    assert np.all(b >= a) and np.all((b.sum(axis=1) >= 0.) >= (a.sum(axis=1) >= 0.))


def test_binomial_lower_bound_and_coupling_violation():
    records = [dict(block=j, n=BLOCK, both0=48, changes=1000, both1=1000, reversed=0,
                    minimum_score_change=0.) for j in range(N//BLOCK)]
    result = event_limit(records)
    assert 0. < result["paired_lower"] < result["paired_rate"] == 1000/BLOCK
    records[-1].update(reversed=1, both0=47)
    with pytest.raises(ValueError, match="nesting"):
        event_limit(records)


def test_independent_bracket_encloses_single_site_censored_distance():
    mu, nu = np.array([-.5, -.5]), np.array([.8, .7])
    limits = np.array([1.8, 0.])
    assert best_repeat(mu, nu, .4, limits) == 1
    for first, second, a in zip(mu, nu, limits, strict=True):
        threshold = max(.5*(first+second), a)
        actual = abs(ndtr((threshold-first)/.4)-ndtr((threshold-second)/.4))
        grids = independent_bounds(0, "test", np.array([first]), np.array([second]), .4, np.array([a]))
        for result in grids:
            assert result["rounded_lower"] <= actual <= result["rounded_upper"]
            assert result["rounded_lower"] <= result["tv_low"] <= result["tv_high"] <= result["rounded_upper"]


def test_frozen_ten_case_selection():
    rows = unresolved()
    assert len(rows) == 10 and (rows.eighth_cm == .4).all()
    assert rows.length_km.value_counts().to_dict() == {0.: 6, 3.: 1, 300.: 3}
