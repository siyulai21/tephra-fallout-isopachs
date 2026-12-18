"""Predict a log sum and log ratio from two thickness fields, one reading or a sum.

See comparisons/phase-fields/st-vincent/PLAN.md. A projection under prior
moments is generally different from a nonlinear conditional expectation.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.special import expit, roots_hermitenorm


@lru_cache(maxsize=4)
def quadrature(order, degree):
    """Probabilists' orthonormal Hermite polynomials under a standard normal."""
    if not 2 <= degree < order:
        raise ValueError("Require 2 <= degree < quadrature order")
    t, weight = roots_hermitenorm(order)
    h = [np.ones_like(t), t]
    for j in range(2, degree + 1):
        h.append((t*h[-1] - np.sqrt(j-1)*h[-2]) / np.sqrt(j))
    return t, weight / np.sqrt(2*np.pi), np.asarray(h[2:])


def softplus_moments(mean, cov, order, degree):
    """Mean, linear slope and residual covariance of A(Z) = log(1 + exp Z).

    For jointly normal Z, order-j terms contribute the product of the
    coefficients times the j-th power of the correlation. Use integration
    by parts for the first-order coefficient. No off-diagonal independence
    approximation or product rule over the survey is needed.
    """
    t, weight, h = quadrature(order, degree)
    sd = np.sqrt(cov.diagonal())
    correlation = cov / np.outer(sd, sd)
    points = mean[:, None] + sd[:, None]*t
    a = np.logaddexp(points, 0.)
    coeff = (a * weight) @ h.T
    power = correlation.copy()
    residual = np.zeros_like(correlation)
    for c in coeff.T:
        power *= correlation
        residual += power * np.outer(c, c)
    return a @ weight, expit(points) @ weight, residual


def processes(xy, length, trend):
    """Working covariance for the independent reference and log ratio processes."""
    r = np.linalg.norm(xy, axis=1)
    h = np.log((1.+r)/6.)
    d = xy/(1.+r[:, None])
    smooth = np.exp(-.5*cdist(xy, xy, "sqeuclidean")/length**2)
    eye = np.eye(len(xy))
    k = 1. + .55**2*np.outer(h, h) + .8**2*(d @ d.T) + .65**2*smooth + .4**2*eye
    ell = .7**2 + .95**2*smooth + .65**2*eye
    return np.log(6.) - 1.5*h, k, np.log(.5) + trend*h, ell


def condition(mean, cov, given, value):
    if not given.any():
        return mean, cov
    cross = cov[np.ix_(~given, given)]
    coef = cho_solve(cho_factor(cov[np.ix_(given, given)]), cross.T).T
    return (mean[~given] + coef @ (value - mean[given]),
            cov[np.ix_(~given, ~given)] - coef @ cross.T)


@dataclass(frozen=True)
class Forecast:
    index: np.ndarray
    log_sum: np.ndarray
    log_ratio: np.ndarray


def _phase_first(depths, mu, k, m, ell, a, b, order, degree):
    """Joint law only. All observed log components are Gaussian.

    Condition on those first. X and Z now covary. The remaining log sums
    are a Gaussian linear part plus a residual orthogonal to both fields.
    """
    unit, obs = np.nonzero(np.isfinite(depths[:2]))
    keep = np.isnan(depths[:2]).all(axis=0)
    slope = (unit == 0) - b[obs]
    mean = mu[obs] - a[obs] + (unit == 0)*m[obs]
    rows = np.ix_(obs, obs)
    covariance = k[rows] + np.outer(slope, slope)*ell[rows]
    cross = np.vstack([k[keep][:, obs], ell[keep][:, obs]*slope])
    coef = cho_solve(cho_factor(covariance), cross.T).T
    dx, dz = np.split(coef @ (np.log(depths[unit, obs])-mean), 2)
    n = len(dx)
    update = coef @ cross.T
    kx = k[np.ix_(keep, keep)] - update[:n, :n]
    kz = ell[np.ix_(keep, keep)] - update[n:, n:]
    xz = -update[:n, n:]
    mz = m[keep] + dz
    ac, bc, gc = softplus_moments(mz, kz, order, degree)
    my = mu[keep] + dx + ac - a[keep] - b[keep]*dz
    d = bc - b[keep]
    ky = kx + xz*d + (xz*d).T + np.outer(d, d)*kz + gc
    zy = xz.T + kz*d
    known = np.isfinite(depths[2, keep])
    yhat, zhat = my[~known], mz[~known]
    if known.any():
        alpha = cho_solve(cho_factor(ky[np.ix_(known, known)]),
                          np.log(depths[2, keep][known])-my[known])
        yhat += ky[np.ix_(~known, known)] @ alpha
        zhat += zy[np.ix_(~known, known)] @ alpha
    return Forecast(np.flatnonzero(keep)[~known], yhat, zhat)


def predict(xy, first, second, total, *, law, length=3., trend=-1., order=80, degree=40,
            phase_first=False):
    """Use positive cm or NaN. A blank triplet requests a new prediction.

    Resolve complete pairs exactly, then project onto the log of each
    remaining observation using moments conditional on the pairs. With
    phase_first under the joint law condition on all log phases instead.
    """
    if law not in ("joint", "fractions") or length <= 0:
        raise ValueError("Check law and correlation length")
    xy = np.asarray(xy, float)
    depths = np.array([first, second, total], dtype=float)
    if xy.shape != (len(xy), 2) or depths.shape != (3, len(xy)) or not np.isfinite(xy).all():
        raise ValueError("Position or depth layout")
    if np.any(np.isinf(depths) | (depths <= 0)):
        raise ValueError("Thickness must be positive or missing")
    one, two, summed = np.isfinite(depths)
    if np.any(summed & (one | two)):
        raise ValueError("Do not enter a sum alongside its parts")
    pair = one & two
    target = ~(one | two | summed)
    if not target.any():
        raise ValueError("No forecast requested")
    q = int(law == "joint")
    mu, k, m, ell = processes(xy, length, trend)
    a, b, g = softplus_moments(m, ell, order, degree)
    if phase_first:
        if not q:
            raise ValueError("Only the joint law has Gaussian log phases")
        if (one | two).any():
            forecast = _phase_first(depths, mu, k, m, ell, a, b, order, degree)
            if not np.isfinite([forecast.log_sum, forecast.log_ratio]).all():
                raise ArithmeticError("Invalid conditioned means")
            return forecast

    # With two depths, Z and X are observed without inversion or sampling.
    log_first, log_second = np.log(depths[:2, pair])
    z = log_first - log_second
    v = np.logaddexp(z, 0.) - a[pair] - b[pair]*(z-m[pair])
    x = np.logaddexp(log_first, log_second) - q*v
    mx, kx = condition(mu, k + (1-q)*g, pair, x)
    mz, kz = condition(m, ell, pair, z)
    keep = ~pair
    if pair.any():
        ac, bc, gc = softplus_moments(mz, kz, order, degree)
    else:
        ac, bc, gc = a, b, g

    # At any remaining location a single phase subtracts A from Y.
    # U1 also adds Z. A target uses the coefficients of the sum.
    single = (one | two)[keep].astype(float)
    u1 = one[keep].astype(float)
    mean_v = ac - a[keep] - b[keep]*(mz-m[keep])
    offset = q*mean_v - single*ac + u1*mz
    slope = q*(bc-b[keep]) - single*bc + u1
    residual = q - single
    mean = mx + offset
    covariance = kx + np.outer(slope, slope)*kz + np.outer(residual, residual)*gc
    test = target[keep]
    train = ~test
    yhat, zhat = mean[test], mz[test]
    if train.any():
        y = np.log(np.nanmax(depths[:, keep][:, train], axis=0))
        alpha = cho_solve(cho_factor(covariance[np.ix_(train, train)]), y - mean[train])
        yhat += covariance[np.ix_(test, train)] @ alpha
        zhat += kz[np.ix_(test, train)] @ (slope[train]*alpha)
    if not (np.isfinite(yhat).all() and np.isfinite(zhat).all()):
        raise ArithmeticError("Invalid projected means")
    return Forecast(np.flatnonzero(target), yhat, zhat)
