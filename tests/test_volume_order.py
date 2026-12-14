"""Tie the exact order argument to production centres and challenge its scope."""

from decimal import Decimal, localcontext
from fractions import Fraction as Q
import json
import math

import numpy as np
import pytest
from scipy.special import logsumexp

from benchmarks.wrapped_angular import volume_order as proof
from benchmarks.wrapped_angular.volume_labels import ARCHIVES, NOISES
from benchmarks.wrapped_angular.volume_proposal import (
    D,
    VAR,
    SHIFTS,
    SCALES,
    SHAPES,
    reference_centres,
    prior_law,
    posterior,
)

LAMBDA = 9 / 256


def test_grid_and_conditional_noise_match():
    assert D > 12000 and VAR == 16
    assert tuple(SCALES) == proof.SCALE
    assert tuple(sorted({q[0] for q in SHAPES})) == proof.REACH
    law = prior_law()
    assert law.centre.shape == (24,)
    assert np.all(law.sd == 4.0)
    np.testing.assert_allclose(law.weights, 1 / 24)
    low, high = np.asarray(list(proof.boxes())).T / proof.GRID
    assert np.all((low < law.centre) & (law.centre < high))
    for delta in SHIFTS.values():
        translated = prior_law(delta)
        np.testing.assert_allclose(translated.weights, law.weights)
        np.testing.assert_allclose(translated.centre - delta, law.centre)
        np.testing.assert_array_equal(translated.sd, law.sd)
    for sd in NOISES:
        for f, _, _ in ARCHIVES:
            assert sd**2 * (1 - f) >= 0.045


def test_all_exact_margins_preserved():
    raw = proof.certificate()
    assert json.dumps(raw, indent=2) + "\n" == proof.OUT.read_text()
    assert all(raw["passes"].values())
    assert min(map(Q, raw["registered_margins"].values())) == Q(92403, 10000)
    assert raw["layer_blocks"] == 2600 and max(map(Q, raw["layer_maxima"])) == Q(66661, 5200)
    assert raw["closest_interval"] == [800, 900] and raw["intervals"] == 180
    assert all(Q(v) > Q(67, 100) for v in raw["slack"].values())
    # A false spread enclosure cannot be certified just by choosing a centre.
    slack, _ = proof.slack([(-8000, -8000), (8000, 8000)], -50, 50)
    assert slack < 0


def test_exponential_and_integer_rounding():
    with localcontext() as ctx:
        ctx.prec = 60
        for x in (-6, -3, -1, 0, 1, 4, 6):
            lo, hi = proof.exponential(x)
            assert lo <= Q(Decimal(x).exp()) <= hi
        for d in (0, 1, 355, 901, 1034, 8901, 9000, 13000, 13500):
            lo, hi = proof.weight(d)
            assert lo <= Q((-((Decimal(d) / 1000) ** 2) / 32).exp()) * proof.UNIT <= hi
    with pytest.raises(ValueError):
        proof.exponential(4, 2)
    with pytest.raises(ValueError):
        proof.weight(-2)
    with pytest.raises(ArithmeticError):
        proof.weight(10**10)


def log_density(x, centres):
    return logsumexp(-0.5 * ((x[:, None] - centres) / 4) ** 2, axis=1)


def test_direct_log_curvature_and_shift_ratios():
    mu = reference_centres()
    x = np.linspace(-120, 120, 2401)
    z = (x[:, None] - mu) / 4
    density = np.exp(-0.5 * z**2)
    # Differentiate the unnormalised Gaussian functions, without the variance identity.
    f = density.sum(1)
    d1 = -(z * density).sum(1) / 4
    d2 = ((z**2 - 1) * density).sum(1) / 16
    curvature = (d1 / f) ** 2 - d2 / f
    assert curvature.min() > LAMBDA
    assert curvature.max() < 1 / 16 + 1.0e-10
    for delta in (0.01, math.log(100), 30.0):
        lr = log_density(x - delta, mu) - log_density(x, mu)
        slopes = np.diff(lr) / np.diff(x)
        assert min(slopes) > delta * LAMBDA - 1e-10
        assert max(slopes) < delta / 16 + 1e-10


def test_arbitrary_likelihood_log_odds_and_bimodal_reversal():
    mu = reference_centres()
    # A discrete likelihood reference measure with unequal masses and a gap.
    x = np.array([-2.0, -0.1, 0.0, 1.0, 2.0, 4.0])
    ll = np.log([1.0, 2.0, 7.0, 0.4, 0.2, 1.9])

    def odds(shift):
        lp = ll + log_density(x - shift, mu)
        return logsumexp(lp[3:]) - logsumexp(lp[:3])

    for delta in (0.01, math.log(100), 30.0):
        change = odds(delta) - odds(0.0)
        assert (x[3] - x[2]) * LAMBDA * delta < change < (x[-1] - x[0]) * delta / 16
    # Mixtures need not be log concave even with the same individual variances.
    z = np.array([-1.0, 1.0])
    centres = np.array([-8.0, 8.0])
    delta = 0.2
    observed = np.diff(log_density(z - delta, centres) - log_density(z, centres))[0]
    expected = delta / 8 + math.log(math.cosh((1 - delta) / 2) / math.cosh((1 + delta) / 2))
    assert observed == pytest.approx(expected, abs=1.0e-14)
    assert observed < 0


def test_minimum_quantile_shift_for_a_fixed_positive_gaussian_mixture():
    # Three likelihood terms share a common positive-variance Gaussian residual.
    a = np.array([-3.0, 2.0, 8.0])
    d2 = np.array([0.15, 0.4, 3.0])
    k = np.array([0.1, -1.0, -0.2])
    delta = math.log(100)
    v = 1 / (1 / 16 + 1 / min(d2))
    first = posterior(a, d2, k, centres=reference_centres())
    second = posterior(a, d2, k, centres=reference_centres() + delta)
    for q in (0.0001, 0.025, 0.5, 0.975, 0.9999):
        assert second.quantile(q) > first.quantile(q) + v * LAMBDA * delta


def test_independent_decimal_replay():
    from benchmarks.wrapped_angular.volume_order_decimal import replay

    rows = replay()
    assert [r[0] for r in rows] == [100, 50, 25]
    assert 7.0405 < float(rows[0][1]) < 7.0406  # Coarse ratio alone cannot prove the claim.
    assert max(float(r[1]) for r in rows[1:]) < 6.977
    assert all(float(r[-2]) < 4.022 and float(r[-1]) < 5.414 for r in rows)
