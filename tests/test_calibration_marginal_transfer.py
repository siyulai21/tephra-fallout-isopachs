"""Controls for the mixed training/probe cross-product allowance."""

from math import sqrt

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks.wrapped_angular.calibration_marginal_transfer import allowance, limits


def test_identity_and_zero_cross_product():
    exact = allowance(9, 0., 0., 0.)
    assert exact["allowance"] == exact["cross"] == 0.
    priors = allowance(9, 0., 0., 1.e-5)
    assert priors["allowance"] == 1.e-5
    assert priors["cross"] == 0.


def test_invalid_change_and_nonpositive_mixed_lower_limit():
    with pytest.raises(ValueError, match="positive lower"):
        allowance(6, 1.e-4, 30., 0.)
    with pytest.raises(ValueError, match="radius"):
        allowance(2, 1.e-10, 0., 0.)
    with pytest.raises(ValueError, match="Invalid basis"):
        allowance(1, 1.e-10, 2., 2.)


@pytest.mark.parametrize("direction", (-1., 1.))
def test_conditional_cdf_limit_at_fixed_completed_readings(direction):
    # One common log intercept and two regional corrections, with correlated residuals.
    b = np.array([4., 2., -1.])
    matrix = np.array([[4., 1., -1.], [4., 0., .5], [4., -2., .3]])
    changed = matrix.copy()
    changed[:, 1] += direction*1.e-7*np.array([1., -1., 0.])
    d = np.max(np.linalg.norm(changed-matrix, axis=1))
    bound = allowance(3, d, 5., 0.)
    sigma = np.eye(3)*.045 + np.ones((3, 3))*.1
    k = matrix@matrix.T + sigma
    y = np.linalg.cholesky(k) @ np.array([1., -2., 1.])
    thresholds = np.linspace(-4., 4., 121)

    def probe(design):
        cross = design @ b
        coefficient = np.linalg.solve(k, cross)
        mu = y @ coefficient
        variance = b@b-cross@coefficient
        return ndtr((thresholds-mu)/sqrt(variance)), variance

    full, variance = probe(matrix)
    mixed, other = probe(changed)
    assert variance >= bound["correct_floor"]
    assert abs(variance-other) <= bound["absolute_variance"]
    assert abs(variance-other) <= variance*bound["relative_variance"]
    difference = np.max(np.abs(full-mixed))
    assert 1.e-10 < difference < bound["sharp"] < bound["coarse"]
    assert bound["allowance"] == bound["sharp"]


def test_empty_direct_geometry_and_packet_outside_range():
    for packet, full in [(1., 1.+1.e-14), (1.+4.e-15, 1.)]:
        result = limits(full, full, packet, 0.)
        assert result["empty"] != result["invalid_packet"]
        assert result["geometry_sign"] == result["sign"] == "open"
        assert (result["geometry_lo"], result["geometry_hi"]) == (-1., 1.)
        assert result["full_upper"] == result["packet_upper"] == 1.
        assert result["lower"] <= 0. <= result["upper"]
    with pytest.raises(ValueError, match="Empty probability"):
        limits(1.+1.e-8, 1.+1.e-8, 1., 0.)


def test_two_sided_tolerance_on_interior_cdfs_and_geometric_widening():
    result = limits(.505, .506, .5, .003)
    assert result["lower"] == pytest.approx(.002-2.e-10, abs=1.e-14)
    assert result["upper"] == pytest.approx(.009+2.e-10, abs=1.e-14)
    assert result["sign"] == "above" and result["geometry_vs_001"] == "below"
    tiny = limits(.50000000001, .50000000002, .5, 0.)
    assert tiny["geometry_sign"] == "above" and tiny["sign"] == "open"
