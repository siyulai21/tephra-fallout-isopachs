"""Check restrictions by exact sums over manufactured finite posterior laws."""

import numpy as np
import pytest

from benchmarks.wrapped_angular.enco_huilo_corollaries import inequalities


def test_nested_mixtures_and_strict_threshold_ties():
    rng = np.random.default_rng(630572)
    for _ in range(128):
        volumes = np.exp(rng.normal(size=17)*6.)
        weights = np.exp(rng.normal(size=17)*3.)
        weights /= weights.sum()
        omitted = np.arange(len(weights)) < rng.integers(1, 17)
        threshold = volumes[rng.integers(len(weights))]
        above = volumes > threshold
        contributions = weights*volumes
        probability = weights[omitted].sum()
        mean = contributions.sum()
        removed = contributions[omitted].sum()
        rest = contributions[~omitted].sum()/weights[~omitted].sum()
        for slack in (1., 1.15):
            result = inequalities(mean/slack, rest*slack, removed/(slack**2), probability/slack,
                                  min(1., probability*slack), threshold)
            assert result["omitted_mean_term_lower_km3"] <= removed+mean*1.e-13
            assert result["difference_lower_km3"] <= mean-rest+1.e-12*max(mean, rest)
            assert result["ratio_lower"] <= mean/rest+1.e-12*max(mean/rest, 1.)
            assert result["conditional_omitted_mean_lower_km3"] <= removed/probability+mean*1.e-13/probability
            assert result["omitted_share_lower"] <= removed/mean+1.e-13
            assert result["probability_above_upper"]+1.e-13 >= weights[above].sum()
            assert result["share_above_lower"] <= contributions[above].sum()/mean+1.e-13
            assert result["share_above_and_omitted_lower"] <= contributions[above & omitted].sum()/mean+1.e-13


def test_common_conditioning_separates_overlapping_brackets():
    # Suppose a removed component of probability 0.001 has volume 15,000.
    # The parent mean exceeds the survivor mean by at least 14 even if all we
    # know is that it exceeds 20 and the survivor mean is at most 1,000.
    values = inequalities(20., 1000., 15., .0009, .001, 100.)
    assert values["strictly_larger"]
    assert values["difference_lower_km3"] == 14.
    assert values["ratio_lower"] == pytest.approx(1.014)
    # Allow enough mass that the renormalization can balance the deletion.
    values = inequalities(20., 1000., 15., .0009, .015, 100.)
    assert not values["strictly_larger"]
    assert values["difference_lower_km3"] == 0.
    assert values["ratio_lower"] == 1.


def test_rare_categories_empirically_irrelevant_to_quantiles_can_control_the_mean():
    # A point at one with a vanishingly rare point at 10^28. Every central
    # 95% interval may consist of one alone, yet nearly all expectation is lost.
    result = inequalities(1.e4, 1., 1.e4, 1.e-24, 1.e-24, 1.e10)
    assert result["share_above_and_omitted_lower"] > .9999
    assert result["probability_above_upper"] < 1.001e-10
    assert result["conditional_omitted_mean_lower_km3"] >= 1.e28
    empty = inequalities(1., 1., 0., 0., 0., 2.)
    assert not empty["omitted_share_lower"] and np.isnan(empty["conditional_omitted_mean_lower_km3"])
    with pytest.raises(ArithmeticError):
        inequalities(2., 1., 0., 0., 0., 2.)
    with pytest.raises(ValueError):
        inequalities(1., 1., .1, .2, .1, 2.)
