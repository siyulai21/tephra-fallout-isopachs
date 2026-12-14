"""Controlled checks of the contrast proposal and conditional amplitude integration."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm
from benchmarks.wrapped_angular.volume_proposal import (
    Contrast,
    NormalLaw,
    VAR,
    THRESHOLDS,
    posterior,
    prior_law,
    reference_centres,
)


def fixture():
    # Two distinct readings at a repeated position and an almost constant feature.
    b = np.array([[1.0, 3.0, 1.0], [1.0, 3.0, 1.0], [2.0, -1.0, 1.0 + 1e-8], [0.0, 0.0, 1.0]])
    noise = np.diag([0.2, 0.3, 0.3, 0.6]) + np.ones((4, 4)) * 0.2
    residual = np.array([[1.0, 1.3, 2.5, 1.2], [3.0, 2.3, -1.5, 9.0]])
    return b, noise, residual


def test_reference_differences_and_direct_marginal_likelihood():
    b, e, r = fixture()
    c = Contrast(b, e, r)
    cov = b @ b.T + e
    for i in range(len(b)):
        d = np.delete(np.eye(len(b)) - np.eye(len(b))[i], i, axis=0)
        s = d @ cov @ d.T
        gain = np.linalg.solve(s, d @ b)
        np.testing.assert_allclose(c.log_contrast, multivariate_normal.logpdf(r @ d.T, cov=s), atol=1e-12)
        np.testing.assert_allclose(c.coefficient_mean, r @ d.T @ gain, atol=1e-12)
        np.testing.assert_allclose(c.coefficient_covariance, np.eye(3) - gain.T @ (d @ b), atol=1e-12)
    for a0 in (0.0, -25.0):
        np.testing.assert_allclose(
            c.log_evidence(a0), multivariate_normal.logpdf(r - a0, cov=cov + VAR), atol=1e-11
        )
    # Exact sample moments via a unit covariance cubature rule.
    z0 = np.vstack((np.eye(3), -np.eye(3))) * np.sqrt(3.0)
    z, a, d2 = c.draw(np.zeros(len(z0), dtype=int), z0)
    np.testing.assert_allclose(z.mean(axis=0), c.coefficient_mean[0], atol=1e-12)
    np.testing.assert_allclose(np.cov(z, rowvar=False, ddof=0), c.coefficient_covariance, atol=1e-12)
    inv = np.linalg.inv(e)
    np.testing.assert_allclose(a, ((r[0] - z @ b.T) @ inv).sum(axis=1) / inv.sum())
    assert d2 == pytest.approx(1 / inv.sum())


def test_one_point_is_flat_on_shape_and_keeps_the_entire_prior_covariance():
    b, noise, r = fixture()
    c = Contrast(b[:1], noise[:1, :1], r[:, :1])
    np.testing.assert_allclose(c.log_contrast, 0.0, atol=1e-14)
    np.testing.assert_allclose(c.coefficient_covariance, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(c.coefficient_mean, 0.0, atol=1e-14)
    with pytest.raises(ValueError):
        Contrast(b[:0], noise[:0, :0], r[:, :0])


def test_permutations_and_shifted_observations_means_and_prior_centres():
    b, e, r = fixture()
    c = Contrast(b, e, r)
    normal = np.arange(6).reshape(2, 3) - 2.0
    ids = np.arange(2)
    z, a, d2 = c.draw(ids, normal)
    k = np.array([1.0, 2.0])
    centres = reference_centres()
    law = posterior(a, d2, k, centres=centres)
    rng = np.random.default_rng(751)
    for change in (0.0, 250.0, -250.0):
        order = rng.permutation(4)
        other = Contrast(b[order], e[np.ix_(order, order)], r[:, order] + change)
        np.testing.assert_allclose(other.log_contrast, c.log_contrast, rtol=0.0, atol=1e-11)
        u, shifted, dvar = other.draw(ids, normal)
        np.testing.assert_allclose(u, z, atol=1e-12)
        np.testing.assert_allclose(shifted, a + change, atol=1e-12)
        # A change in mean m by -change shifts the log integral by -change.
        # A change in y by change requires translating the volume law too.
        for delta in (0.0, change):
            shifted_law = posterior(shifted, dvar, k - change + delta, centres=centres + delta)
            np.testing.assert_allclose(shifted_law.log_weights, law.log_weights, atol=1e-12)
            np.testing.assert_allclose(shifted_law.centre, law.centre + delta, atol=1e-12)
            assert shifted_law.quantile(0.975) == pytest.approx(law.quantile(0.975) + delta, abs=1e-10)


@pytest.mark.parametrize("control", [None, 0.0, -1.8])
def test_conditional_evidence_and_cdf_by_direct_integration(control):
    obs, sd = np.array([1.8, 3.4]), np.array([0.6, 1.2])
    b = np.array([-0.5, 0.4])
    centres = np.array([1.0, -2.0])
    c = Contrast(b[:, None], np.diag(sd**2), obs)
    nodes, weights = np.polynomial.hermite.hermgauss(60)
    z, a, d2 = c.draw(np.zeros_like(nodes, dtype=int), np.sqrt(2) * nodes[:, None])
    k = 2.0 + 0.3 * z[:, 0]
    law = posterior(a, d2, k, centres=centres) if control is None else posterior(a, d2, k, control=control)
    law.log_weights += np.log(weights[:, None] * len(weights) / np.sqrt(np.pi))
    # Combine the Gaussian coefficient by hand in the data covariance.
    # Given t and independent t prior, y=t-2+(b-.3)z+noise.
    if control is None:
        given = multivariate_normal(cov=np.diag(sd**2) + np.outer(b - 0.3, b - 0.3))

        def density(t):
            return given.pdf(obs - (t - 2.0)) * norm.pdf(t, centres, 4.0).mean()
    else:
        # a+0.3z and Bz+a have correlated priors here.
        design = np.vstack(([1.0, 0.3], np.column_stack((np.ones(2), b))))
        cov = design @ np.diag([16.0, 1.0]) @ design.T + np.diag(np.r_[0.0, sd**2])
        joint = multivariate_normal(cov=cov)

        def density(t):
            return joint.pdf(np.r_[t - 2.0, obs] - control)

    exact = quad(density, -np.inf, np.inf, epsabs=1e-13)[0]
    assert np.exp(law.log_norm + c.log_contrast[0]) == pytest.approx(exact, rel=2e-10)
    for x in (2.0, 3.5, 4.5):
        target = quad(density, x, np.inf, epsabs=1e-13)[0] / exact
        assert np.exp(law.log_survival(x)) == pytest.approx(target, abs=5e-10)


def test_lognormal_tails_and_prior_shifts():
    centre = prior_law()
    assert np.exp(centre.log_norm) == pytest.approx(1.0)
    assert len(centre.weights) == 24
    assert centre.log_tail_moment(0.0) == pytest.approx(0.0)
    for x in THRESHOLDS:
        assert centre.log_tail_moment(0.0, x) == pytest.approx(centre.log_survival(x))
    for shift in (-np.log(100.0), np.log(100.0)):
        prior = prior_law(shift)
        assert prior.log_tail_moment(1.0) == pytest.approx(centre.log_tail_moment(1.0) + shift)
        for p in (0.025, 0.5, 0.975):
            assert prior.quantile(p) == pytest.approx(centre.quantile(p) + shift, abs=2e-11)
    law = NormalLaw(np.array([0.0]), 0.0, 1.0)
    assert law.log_survival(100.0) == pytest.approx(norm.logsf(100.0))
    assert law.log_tail_moment(1.0, 4.0) == pytest.approx(0.5 + norm.logsf(3.0))
    with pytest.raises(ValueError):
        NormalLaw(np.array([-np.inf]), 0.0, 1.0)
    with pytest.raises(ValueError):
        posterior([1.0], [1.0], [1.0])
