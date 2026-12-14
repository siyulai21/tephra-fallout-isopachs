"""Check fixed-threshold discordance bounds without using historical outcomes."""

from itertools import product

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_pairs import (
    acceptance, cuts, envelope, paired_radius, variance_limits,
)
from benchmarks.wrapped_angular.enco_draws import chernoff_interval


def test_pair_moment_bound_at_endpoints_and_interior():
    u = np.linspace(0., 1., 501)
    for t in (1e-3, .1, .5, .8, .999):
        c = -t - np.log1p(-t)
        for a in (t, -t):
            moment = ((1.-u)**2 + 2*u*(1.-u)*np.exp(a-c) + u**2*np.exp(2*a)) * np.exp(-2*a*u)
            assert moment.max() <= 1. + 1e-14
            np.testing.assert_allclose(moment[[0, -1]], 1., atol=1e-14)


def test_exact_heterogeneous_pair_distribution():
    p = np.array([.05, .15, .45, .6, .9])
    n = 2*len(p)
    arrays = np.array(list(product((0, 1), repeat=n))).reshape(-1, 2, len(p))
    mass = np.where(arrays, p, 1.-p).prod(axis=(1, 2))
    assert mass.sum() == pytest.approx(1., abs=1e-13)
    k = arrays.sum(axis=(1, 2))
    d = np.sum(arrays[:, 0] != arrays[:, 1], axis=1)
    assert d @ mass == pytest.approx(np.sum(2*p*(1-p)))
    limit = 1.3
    # The tilt's proxy probability is fixed independently of this CDF.
    radius = paired_radius(n, .5, d, limit)
    for sign in (1., -1.):
        tail = sign*(k-n*p.mean()) > radius
        assert 0. < mass[tail].sum() <= np.exp(-limit)


def test_tied_ranks_and_original_pair_assignments():
    draws = np.array([[3., 6., 2., 9., 2.], [2., 9., 3., 6., 2.]])
    values, k, d = cuts(draws)
    np.testing.assert_array_equal(values, np.sort(draws.ravel()))
    for j, x in enumerate(np.r_[0., np.unique(values)]):
        below = draws <= x
        assert k[j] == below.sum()
        assert d[j] == (below[0] != below[1]).sum()
    accepted = np.array([False, True, False, True, False])
    out = envelope(values, k, accepted, .1)
    assert out["parts"] == 2 and out["lower_km3"] == 2. and out["upper_km3"] == 9.
    assert envelope(values, k, ~np.ones_like(accepted), .1)["parts"] == 0


def test_discordance_variance_envelope_and_median_symmetry():
    v, limit = variance_limits(2048, 87)
    for k in (0, 1, 90, 512, 1024):
        assert v[k] == pytest.approx(min(.25, .5*chernoff_interval(k, 1024, limit)[1]))
    d = np.r_[np.arange(1024), np.arange(1024, -1, -1)]
    k = np.arange(len(d))
    a = acceptance(2048, .5, k, d)
    for valid in a.values():
        np.testing.assert_array_equal(valid, valid[::-1])
        assert valid[1024] and not valid[0]
