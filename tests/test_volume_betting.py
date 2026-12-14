"""Enumerate test expectations and verify interval inversion for the volume replication."""

from itertools import product
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr, ndtri

from benchmarks.wrapped_angular.volume_betting import (
    LIMIT,
    RATES,
    P_TOL,
    X_TOL,
    NORMALIZER,
    WeightedCDF,
    log_product,
    tail_set,
)
from benchmarks.wrapped_angular.volume_proposal import reference_centres


def test_e_values_have_unit_expectation_under_true_probability():
    prob = np.array([0.18, 0.30, 0.52])
    w = np.array([0.2, 1.0, 0.63])
    mass = w * np.array([0.1, 0.3, 0.9])
    q = mass @ prob / (w @ prob)
    e = np.zeros(2)
    for path in product(range(3), repeat=5):
        j = np.array(path)
        for k, (num, den) in enumerate(((mass, q), (w - mass, 1.0 - q))):
            score = np.exp(log_product(num[j], w[j], den))
            ref = np.mean([np.prod(1.0 + v * (num[j] / den - w[j])) for v in RATES])
            assert score == pytest.approx(ref, abs=1.0e-13)
            e[k] += np.prod(prob[j]) * score
    np.testing.assert_allclose(e, 1.0, atol=1.0e-13, rtol=0.0)
    assert np.exp(LIMIT) == pytest.approx(7560.0)


def test_constant_probabilities_and_complement_symmetry():
    w = np.linspace(0.65, 0.98, 2500)
    cdf = WeightedCDF(w[:, None], np.full((len(w), 1), 1.3), np.full((len(w), 1), 2.0))
    x = 1.6
    expected = ndtr(-0.6)
    upper = cdf.mass(x, True)
    lower = cdf.mass(x)
    np.testing.assert_allclose(upper + lower, w, atol=1.0e-15)
    q = cdf.survival_set(x)
    complement = tail_set(lower, upper, w)
    np.testing.assert_allclose(q.interval, 1.0 - np.array(complement.interval)[::-1], rtol=0.0, atol=P_TOL)
    assert q.interval[0] < expected < q.interval[1]
    for a, b in q.margins:
        assert a < 0 <= b
    assert np.max(np.abs(np.array(q.inner) - q.interval)) < P_TOL
    for p in (0.025, 0.5, 0.975):
        assert cdf.quantile(p) == pytest.approx(1.3 + ndtri(p) / 2, abs=1.0e-10)
        box = cdf.quantile_set(p)
        assert box.interval[0] < cdf.quantile(p) < box.interval[1]
        assert np.max(np.abs(np.array(box.inner) - box.interval)) < X_TOL
        for a, b in box.margins:
            assert a < 0 <= b
    # At n=1000 the extreme quantile itself is defined, but the simultaneous
    # test never rejects the outward edge. Keep that one-sided uncertainty.
    short = WeightedCDF(np.linspace(0.65, 0.98, 1000)[:, None], np.array([[1.3]]), np.array([[2.0]]))
    assert short.quantile_set(0.025).interval[0] == -np.inf
    assert short.quantile_set(0.975).interval[1] == np.inf
    zero = tail_set(w * 0.0, w, w)
    assert zero.interval[0] == 0.0 and 0.0 < zero.interval[1] < 1.0
    one = tail_set(w, w * 0.0, w)
    assert one.interval[1] == 1.0 and 0.0 < one.interval[0] < 1.0
    with pytest.raises(ValueError):
        log_product(upper, w, 0.0)


def test_positive_quadrature_for_two_means_and_different_weights():
    d = dict(final=np.array([3.0, 1.0]), a=np.array([-2.0, 4.0]), d2=np.array([0.3, 0.9]))
    law = WeightedCDF.from_draws(d, "reference")
    t = d["a"] + d["final"]
    means = reference_centres()

    def density(x):
        prior = np.exp(-0.5 * ((x - means) / 4) ** 2).mean() * NORMALIZER
        return prior * np.sum(np.exp(-0.5 * (x - t) ** 2 / d["d2"]) / np.sqrt(2 * np.pi * d["d2"]))

    total = quad(density, -np.inf, np.inf, epsabs=1.0e-13)[0]
    assert NORMALIZER * law.sum_w == pytest.approx(total, rel=1.0e-10)
    for x in (-2.0, 3.0, 5.0, 9.0):
        survival = quad(density, x, np.inf, epsabs=1.0e-13)[0] / total
        assert np.exp(law.log_survival(x)) == pytest.approx(survival, abs=1.0e-10)
    assert np.isfinite(law.log_survival(1000.0))
    for p in (0.025, 0.5, 0.975):
        q = law.quantile(p)
        assert quad(density, -np.inf, q)[0] / total == pytest.approx(p, abs=1.0e-8)
    assert law.quantile_set(0.5).interval == (-np.inf, np.inf)


def test_monotonicity_and_top_of_range():
    rng = np.random.default_rng(532)
    w = rng.random((150, 2)) * 0.45
    law = WeightedCDF(w, rng.normal(size=w.shape), rng.uniform(0.5, 8.0, w.shape))
    line = np.linspace(-3.0, 3.0, 50)
    plus = [log_product(law.mass(x), law.w, 0.7) for x in line]
    minus = [log_product(law.mass(x, True), law.w, 0.3) for x in line]
    assert np.all(np.diff(plus) > 0.0)
    assert np.all(np.diff(minus) < 0.0)
    with pytest.raises(ValueError):
        WeightedCDF(w * 10.0, law.centre, law.inv_sd)
