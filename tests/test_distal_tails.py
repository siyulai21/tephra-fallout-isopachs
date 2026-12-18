"""Manufactured rank laws and checks on the development comparison of distal forecasts."""

from math import exp, pi, sqrt

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from benchmarks import distal_tails as tails
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.visualization.deposit_field import PolarField


def rings(logs):
    x = np.arange(len(logs))  # x = sqrt(area), not radius
    return PolarField(x / sqrt(pi), np.tile(logs, (8, 1)).T / np.log(10.), 1.)


def test_monotone_area_rank_and_finite_earth_mass():
    # Direct: log t = 1-x. Continue from x=1 with twice its rate.
    field = rings([1, 0, -1, -2])
    logs = np.array([-0.25, 1., -2., 0., -1.5])
    result, x, anchor = tails.continue_map(field, logs, 1., 2.)
    assert anchor == pytest.approx(1.)
    np.testing.assert_allclose(x, [1.25, np.nan, 3., np.nan, 2.5])
    np.testing.assert_allclose(result, [-.5, 1., -4., 0., -3.])
    same, _, _ = tails.continue_map(field, logs, 1., 1.)
    np.testing.assert_allclose(same, logs)

    def column(u):
        value = tails.continue_map(field, [1. - u], 1., 2.)[0][0]
        return 2 * u * exp(value)
    # The disk includes the mapped core, with no area past sqrt(A)=3.
    assert quad(column, 0., 3., points=[1.])[0] == pytest.approx(2*exp(1)-4 + 1.5 - 3.5*exp(-4))


def test_rank_keeps_islands_and_holes():
    field = rings([2, 0, -2, 0, -2])
    result, x, anchor = tails.continue_map(field, [-1], 1., 1.)
    # The zero-width contour at x=3 adds no area at the anchor.
    assert anchor == pytest.approx(1.)
    assert x[0] == pytest.approx(sqrt(1.5**2 + 3.5**2 - 2.5**2))
    assert result[0] == pytest.approx(1. - x[0])


def test_plateau_at_anchor_is_allowed_but_thin_ties_collapse_area():
    field = rings([1, 0, 0, -1])
    _, _, x = tails.continue_map(field, [-.1], 1., 1.)
    assert x == pytest.approx(2.)
    seam = rings([1, 0, -1, -2])
    seam.log10_cm[3, [0, -1]] = seam.log10_cm[2, 0]
    with pytest.raises(ValueError, match="plateau"):
        tails.continue_map(seam, [-.1], 1., 1.)


@pytest.mark.parametrize("anchor, rate", [(0., 1.), (1., 0.), (1., -1.), (np.nan, 1.)])
def test_reject_non_decreasing_or_invalid_laws(anchor, rate):
    with pytest.raises(ValueError):
        tails.continue_map(rings([1, 0, -1]), [-.1], anchor, rate)


def readings():
    return Observations(np.zeros((4, 2)), np.zeros(4), [False, False, True, True],
                        np.zeros(4), np.arange(2, 6), lower_censored=[False, False, False, True],
                        reported_minimum=[False, True, False, False],
                        interval_log_upper=[np.nan, np.nan, np.nan, 1.])


def test_measurement_loss_and_one_sided_agreement_are_separate():
    truth = readings()
    direct, rival = np.array([2., -1., 1., 2.]), np.array([-1., 0., 0., 1.])
    result = tails.compare(truth, direct, rival)
    assert result.kind.tolist() == ["measured", "minimum", "upper", "interval"]
    np.testing.assert_allclose(result.delta, [-1., np.nan, np.nan, np.nan])
    np.testing.assert_allclose(result.direct_satisfies, [np.nan, 0., 0., 0.])
    np.testing.assert_allclose(result.exponential_satisfies, [np.nan, 1., 1., 1.])
    assert tails.average_delta(truth, direct, rival) == -1.


def test_threshold_membership_uses_only_conclusive_bounds():
    truth = readings()
    result = tails.compare(truth, np.zeros(4), np.zeros(4))
    np.testing.assert_allclose(result.reaches_1cm, [1., 1., np.nan, 1.])
    truth.log_value[:] = -1.
    result = tails.compare(truth, np.zeros(4), np.zeros(4))
    np.testing.assert_allclose(result.reaches_1cm, [0., np.nan, 0., np.nan])
    truth.interval_log_upper[3] = -.1
    assert tails.compare(truth, np.zeros(4), np.zeros(4)).reaches_1cm.iloc[3] == 0.


def test_missing_exponential_casts_no_votes():
    result = tails.compare(readings(), np.zeros(4), np.full(4, np.nan))
    assert result.exponential_satisfies.isna().all()
    assert result.delta.isna().all()
    assert result.direct_satisfies.sum() == 3


def test_missing_geographic_row_rejected(monkeypatch):
    def fake(folder, slug, expected, block, match):
        return {}, pd.DataFrame(dict(eruption=[slug, slug], row_id=[3, 4]))
    monkeypatch.setattr(tails, "survey", fake)
    with pytest.raises(ValueError, match="exactly once"):
        tails.geographic(None, None, range(3, 11))
