"""Independent likelihood arithmetic and preserved adverse numerical flags."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal
from benchmarks.wrapped_angular.volume_precision import decimal_log_density, discrepancy, resolve


def test_decimal_likelihood_with_and_without_gaussian_amplitude():
    b = np.array([[4.0, 1.1, 3.0], [4.0, 3.2, -2.0], [4.0, 0.0, 1.0], [4.0, 0.0, 1.0]])
    e = np.eye(4) * 0.3 + 0.08
    y = np.array([1.5, 3.1, 2.4, 3.0])
    m = np.array([2.0, 0.0, 1.0, 1.0])
    for flat in (True, False):
        exact = decimal_log_density(y, m, b, e, flat)
        d = (np.eye(4) - np.eye(4)[3])[:3] if flat else np.eye(4)
        target = multivariate_normal.logpdf(d @ (y - m), cov=d @ (b @ b.T + e) @ d.T)
        assert float(exact) == pytest.approx(target, abs=1.0e-11)
        if flat:
            assert exact == decimal_log_density(y, m + 250.0, b, e, True)


def test_keep_adverse_flags_and_reject_material_difference():
    a = np.array([0.0, -80.0, -1.0e8, -1.0e10])
    b = a + [0.0, 1.0e-12, 1.0e-6, 1.0e-5]
    r = discrepancy(a, b, np.array([-0.2, -0.2, -0.2, -np.inf]))
    assert r["label"] == 3 and r["flagged"] == 2 and r["flagged_positive"] == 1
    assert r["log_flagged"] == pytest.approx(-1.0e8)
    assert r["max_near"] == 0.0
    assert r["max_relative"] < 1.0e-9
    with pytest.raises(ArithmeticError):
        resolve(r, np.array([1.0]), np.array([0.0]), np.array([0.0]), np.ones((1, 1)), np.eye(1), False)
    with pytest.raises(ValueError):
        discrepancy([np.nan], [0.0], [0.0])
