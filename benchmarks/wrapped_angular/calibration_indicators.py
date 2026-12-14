"""Deterministic lower bounds on distinguishability from reported outer-site thresholds."""

from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, roots_legendre

from .calibration_overlap_bounds import normal_interval
from .calibration_receipts import require


@lru_cache(maxsize=None)
def rule(order):
    x, w = roots_legendre(order)
    return .5*(1.+x), .5*w


def pair_covariance(x, y, rho, order):
    """Integrate the normal density derivative of the bivariate CDF over correlation."""
    nodes, weights = rule(order)
    r = rho[:, None]*nodes
    u, v = x[:, None], y[:, None]
    determinant = (1.-r)*(1.+r)
    pdf = np.exp(-.5*(u*u-2.*r*u*v+v*v)/determinant)/(2.*np.pi*np.sqrt(determinant))
    return rho*(pdf @ weights)


def conditioned(x, y, rho):
    """Integrate a centered conditional Gaussian probability over the shorter tail."""
    def integrand(value):
        p = ndtr((y-rho*value)/np.sqrt((1.-rho)*(1.+rho)))-ndtr(y)
        return np.exp(-.5*value*value)*p/np.sqrt(2.*np.pi)

    a, b = (x, np.inf) if x > 0. else (-np.inf, x)
    value = quad(integrand, a, b, epsabs=1.e-13, epsrel=1.e-12)[0]
    return -value if x > 0. else value


def covariance(z, correlation):
    """Means, covariances and the complete binary law for each observed pair."""
    p, complement = ndtr(z), ndtr(-z)
    matrix = np.diag(p*complement)
    i, j = np.triu_indices(len(z), 1)
    rho = correlation[i, j]
    require(np.all(np.abs(rho) < 1.), "A pair of binary outcomes is singular")
    order_error = integral_error = 0.
    cov = np.zeros(len(i))
    if np.any(rho):
        first = pair_covariance(z[i], z[j], rho, 16)
        cov = pair_covariance(z[i], z[j], rho, 32)
        k = int(cov.argmax())
        order_error = np.max(abs(cov-first))
        integral_error = abs(cov[k]-conditioned(z[i[k]], z[j[k]], rho[k]))
        require(max(order_error, integral_error) < 1.e-9, "Inconsistent binary covariance integration")
    matrix[i, j] = matrix[j, i] = cov
    laws = np.stack([p[i]*p[j]+cov, p[i]*complement[j]-cov,
                     complement[i]*p[j]-cov, complement[i]*complement[j]+cov], axis=1)
    require(laws.min() > -1.e-12 and laws.max() <= 1.+1.e-12, "Invalid binary pair probabilities")
    np.testing.assert_allclose(laws.sum(axis=1), 1., rtol=0., atol=1.e-12)
    return matrix, laws, order_error, integral_error


def ring(z):
    """Enumerate the final ring only under independence. Negative and positive outcomes both count."""
    values = np.ones(1)
    for x in z[-12:]:
        values = np.multiply.outer(values, [ndtr(-x), ndtr(x)]).ravel()
    np.testing.assert_allclose(values.sum(), 1., rtol=0., atol=1.e-12)
    return values


def moment(delta, matrix):
    """Choose the scalar statistic in standardized units. Scaling does not affect the result."""
    sd = np.sqrt(np.diag(matrix))
    require(np.isfinite(sd).all() and (sd > 0.).all(), "Unresolved binary variance")
    normalized = matrix/np.outer(sd, sd)
    np.linalg.cholesky(normalized)
    w = np.linalg.solve(normalized, delta/sd)/sd
    if not np.any(w):
        return 0.
    w /= np.linalg.norm(w)
    difference = w @ delta
    variance = w @ matrix @ w
    require(variance > 0., "Nonpositive weighted binary variance")
    return difference**2/(2.*variance+difference**2)


def binary(mu, nu, threshold, sd, correlation):
    """Use any deterministic cutoff observable from the reported log readings."""
    z0, z1 = (mu-threshold)/sd, (nu-threshold)/sd
    g0, p0, a0, b0 = covariance(z0, correlation)
    g1, p1, a1, b1 = covariance(z1, correlation)
    delta = np.sign(z1-z0)*normal_interval(np.minimum(z0, z1), np.maximum(z0, z1))
    values = dict(single_tv=np.max(abs(delta)), pair_tv=np.max(.5*abs(p1-p0).sum(axis=1)),
                  moment_lower=moment(delta, g0+g1))
    if not np.any(correlation[np.triu_indices(len(z0), 1)]):
        values["ring_tv"] = .5*abs(ring(z1)-ring(z0)).sum()
    best = max(values, key=values.get)
    correction = 4.*len(mu)*1.e-10/(sd*np.sqrt(2.*np.pi))
    return dict(**values, best=best, lower=max(0., values[best]-correction),
                rounding=correction, max_order_error=max(a0, a1), max_integral_error=max(b0, b1))
