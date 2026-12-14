"""Independent limits and adverse checks on two-site mixture predictions."""

import math
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from benchmarks.wrapped_angular import misti_alavi as m


@pytest.mark.parametrize("r", [-0.99, -0.5, 0.0, 0.4, 0.95, 0.999])
def test_zero_threshold_and_independence(r):
    assert m.bivariate(0.0, 0.0, r, 24) == pytest.approx(0.25 + math.asin(r) / (2 * math.pi), abs=1e-13)
    assert m.bivariate(0.42, -1.1, 0.0, 48) == pytest.approx(ndtr(0.42) * ndtr(-1.1), abs=1e-14)


@pytest.mark.parametrize("x,y,r", [(-0.3, 0.9, 0.42), (-0.4, 0.4, -0.92), (2.2, 1.6, 0.98), (0.4, 0.3, 0.93)])
def test_conditional_integral(x, y, r):
    def f(t):
        return np.exp(-t * t / 2) / np.sqrt(2 * np.pi) * ndtr((y - r * t) / np.sqrt(1 - r * r))

    expected, error = quad(f, -np.inf, x, epsabs=1.0e-13, epsrel=1.0e-13)
    assert error < 1e-11
    assert m.bivariate(x, y, r, 48) == pytest.approx(expected, abs=1e-11)
    assert m.bivariate(y, x, r, 48) == pytest.approx(expected, abs=1e-11)


def test_independent_residuals_can_give_a_dependent_pair():
    weights = np.array([0.5, 0.5])
    x = np.array([-3.0, 3.0])
    got = m.paired(weights, x, x, np.zeros(2))
    assert got["independent_le"] == pytest.approx(0.25)
    assert got["both_le"] > 0.49
    assert got["both_gt"] == pytest.approx(got["both_le"])
    with pytest.raises(ValueError, match="Gaussian"):
        m.bivariate(1, 1, 1.01, 24)


def test_univariate_training_condition_preserves_the_test_noise():
    # One signal shared by all sites, one independent noise per bed.
    # Signal variance 3, noise 1, training innovation = 4.
    mean, cov = m.condition(
        np.array([[4.0]]), np.array([[3.0], [3.0]]), np.array([[4.0, 3.0], [3.0, 4.0]]), np.array([[4.0]])
    )
    np.testing.assert_allclose(mean, [[3.0, 3.0]])
    np.testing.assert_allclose(cov, [[1.75, 0.75], [0.75, 1.75]])


def test_local_process_at_mixed_points():
    from src.empirical_isopach.models.wrapped_angular.geometry import local_kernel

    xy = np.array([[0.0, 0.0], [11.0, 0.0], [36.0, -5.0], [0.02, -0.01], [12.0, 3.0]])
    for axis in (1.0, 0.998, 1.001):
        p = xy * np.array([1 / axis, axis])
        for length in (3.0, 30.0, 300.0):
            np.testing.assert_allclose(
                m.mat(xy, xy, length, axis), local_kernel(p, p, length), rtol=1.0e-13, atol=1e-15
            )


def test_all_location_and_datum_alternatives():
    logs, pairs = m.records()
    assert pairs == [(0, 4), (1, 4), (2, 5), (3, 5)]
    assert {row["key"] for row in logs} == {"A-B", "E-B"}
    assert all(logs[i]["datum"] == logs[j]["datum"] for i, j in pairs)
