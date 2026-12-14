"""Independent counts, constants, inversion controls and edge cases."""

from math import fsum, log

import numpy as np
import pytest

from benchmarks.wrapped_angular import calibration_component_precision as precision


def test_raw_moments_match_direct_estimator():
    rng = np.random.default_rng(1321)
    ratio = rng.uniform(size=(2, 8192))
    x = rng.uniform(size=(2, 8192, 4))
    raw = precision.aggregate(ratio, x, block=1024)
    assert raw.shape == (5, 8, 5)
    den, num, a, b, c = precision.checked(raw)
    assert den[0] == 16384 and c[0] == b[0] == 0.
    assert abs(num[0]-fsum(ratio.ravel())) < 1.e-10
    for j in range(4):
        for t in (0., .5, .975, 1.):
            v = ratio*(x[:, :, j]-t)
            assert abs(num[j+1]-t*den[j+1]-fsum(v.ravel())) < 1.e-9
            assert abs(a[j+1]-2*t*b[j+1]+t*t*c[j+1]-fsum((v[0]-v[1])**2)) < 1.e-9
    assert np.isclose(precision.LOG_COST, log(2*68*22*10/.05))
    raw[0, 0, 3] += .1
    with pytest.raises(ValueError):
        precision.checked(raw)


def test_constant_weights_and_simultaneous_edges():
    n = 32768
    p = np.array([0., .025, .5, 1.])
    ratio = np.full((2, n), .8)
    parts = precision.aggregate(ratio, np.broadcast_to(p, (2, n, 4)))
    raw, z, bounds, slack = precision.adjusted(parts, log(12.))
    target = np.r_[.8, p]
    width = precision.LOG_COST/(max(precision.SLOPES)*2*n*np.array([1., .8, .8, .8, .8]))
    np.testing.assert_allclose(raw.estimate, target, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(raw.low, np.maximum(0., target-width), atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(raw.high, np.minimum(1., target+width), atol=1.e-11, rtol=0.)
    assert raw.error <= 1.e-10 and z[0] < log(9.6) < z[1]
    assert np.all(bounds[:, 0] <= p) and np.all(bounds[:, 1] >= p)
    assert 0. < slack < 2.e-9


def test_absent_weight_returns_vacuous_limits():
    r = np.zeros((2, 8192))
    data = precision.aggregate(r, np.ones((2, 8192, 2)))
    a, z, p, allowance = precision.adjusted(data, 4.)
    assert np.isnan(a.estimate[1:]).all() and a.estimate[0] == 0.
    assert z[0] == -np.inf and allowance == 1.
    assert np.all(p == np.array([0., 1.]))


def test_rare_and_heterogeneous_paired_estimates():
    rng = np.random.default_rng(5548)
    ratio = rng.beta(1., .4, size=(2, 4096))
    values = rng.random((2, 4096, 3)) < np.array([.025, .5, .975])
    parts = precision.aggregate(ratio, values, block=128)
    interval = precision.invert(parts)
    assert np.all(interval.low <= interval.estimate) and np.all(interval.estimate <= interval.high)
    assert interval.error < 1.e-11
    with pytest.raises(ValueError):
        precision.adjusted(parts, np.inf)
