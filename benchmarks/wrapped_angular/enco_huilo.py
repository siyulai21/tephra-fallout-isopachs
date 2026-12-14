"""Event probability brackets and whole-disk expectation bounds at Huilo and Satsuma.

The exact event target is always reconstructed from the point-conditioned
Gaussian law. Stored coefficients are used only for the separate packet control.
"""

from dataclasses import replace

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtri_exp

from src.empirical_isopach.models.wrapped_angular import geometry as geo
from .enco_censored import marginal_log_mass
from .enco_envelope import transport_ceiling


DIVISIONS = (64, 256)
LOG_TOL = 1.e-7
TOL = 1.e-8


def order_pair(means, chol, lo, hi):
    """Interval or tighter upper first. Reflect an interval entirely above zero."""
    if (means.ndim != 2 or means.shape[1] != 2 or chol.shape != (2, 2)
            or lo.shape != (2,) or hi.shape != (2,)
            or not np.isfinite(means).all() or not np.isfinite(chol).all() or not np.isfinite(hi).all()
            or not (lo < hi).all() or np.isfinite(lo).sum() > 1 or np.any(np.diag(chol) <= 0.)
            or chol[0, 1] != 0.):
        raise ValueError("Require two nonsingular Gaussian readings and at most one lower endpoint")
    variance = chol@chol.T
    sd = np.sqrt(np.diag(variance))
    rho = variance[0, 1]/(sd[0]*sd[1])
    if not -1. < rho < 1.:
        raise ArithmeticError("Unresolved correlation")
    a, b = (lo-means)/sd, (hi-means)/sd
    if np.isfinite(lo).any():
        which = np.full(len(means), np.argmax(np.isfinite(lo)))
    else:
        which = b.argmin(axis=1)
    i = np.arange(len(means))
    l, h, u = a[i, which], b[i, which], b[i, 1-which]
    flip = l > 0.
    return np.where(flip, -h, l), np.where(flip, -l, h), u, np.where(flip, -rho, rho)


def pair_brackets(means, chol, lo, hi):
    """Monotone probability sums on two nested equal-conditional-mass partitions."""
    left, right, b, rho = order_pair(means, chol, lo, hi)
    logmass = marginal_log_mass(0., 1., left, right)
    n = DIVISIONS[-1]
    t = np.arange(1, n)/n
    logp = np.logaddexp(log_ndtr(left)[:, None]+np.log1p(-t), log_ndtr(right)[:, None]+np.log(t))
    z = ndtri_exp(logp)
    if not np.isfinite(z).all():
        raise ArithmeticError("Unresolved Gaussian interior quantile")
    z = np.column_stack((left, z, right))
    shift = np.multiply(rho[:, None], z, out=np.zeros_like(z), where=rho[:, None] != 0.)
    f = log_ndtr((b[:, None]-shift)/np.sqrt((1.-rho)*(1.+rho))[:, None])
    if np.isnan(f).any():
        raise ArithmeticError("Invalid endpoint in the conditional bracket")
    rows = []
    for count in DIVISIONS:
        y = f[:, ::n//count]
        less = logmass+logsumexp(np.minimum(y[:, 1:], y[:, :-1]), axis=1)-np.log(count)
        greater = logmass+logsumexp(np.maximum(y[:, 1:], y[:, :-1]), axis=1)-np.log(count)
        gap = np.exp(logmass)*np.abs(np.exp(y[:, -1])-np.exp(y[:, 0]))/count
        np.testing.assert_allclose(np.exp(greater)-np.exp(less), gap, rtol=0., atol=1.e-12)
        rows.extend((less, greater))
    table = np.column_stack(rows)
    if (not np.isfinite(table).all() or np.any(table > 1.e-12)
            or np.any(np.diff(table[:, [0, 2, 3, 1]], axis=1) < -LOG_TOL)):
        raise ArithmeticError("Invalid or nonnested Gaussian event bounds")
    return table


def mass_range(target, other):
    """Integrate complementary log evidence bounds, permitting an empty side."""
    a, b = target
    c, d = other
    if (a > b or c > d or (not np.isfinite(a) and not np.isfinite(c))
            or np.isnan([a, b, c, d]).any() or np.isposinf([a, b, c, d]).any()):
        raise ValueError("Invalid or empty joint model")
    return np.exp(a-np.logaddexp(a, d)), np.exp(b-np.logaddexp(b, c))


def occupied_counts(category, assignments, weights):
    """Keep an identity once if any of its archived weights are positive."""
    if (weights.shape != (len(assignments),) or assignments.shape != (len(weights), 2)
            or not np.issubdtype(assignments.dtype, np.integer) or not np.isfinite(weights).all()
            or np.any(weights < 0.) or np.any(assignments < 0) or np.any(assignments >= category.shape)):
        raise ValueError("Invalid assignments or archived weights")
    np.testing.assert_allclose(weights.sum(), 1., atol=1.e-12, rtol=0.)
    result = category.copy()
    result[result == 3] = 2
    draws = np.zeros_like(category, dtype=int)
    np.add.at(draws, tuple(assignments[weights > 0.].T), 1)
    if np.any(result[draws > 0] != 2):
        raise ValueError("Occupied identity outside the retained proposal")
    result[draws > 0] = 3
    return result, draws


def original_transport(grid, scale, law):
    """Add back a spatially constant offset for each original shape and branch."""
    if law.mode not in (geo.CROSSWIND_POLAR, geo.LOCAL_DIRECTION):
        raise ValueError("Require the original polar transport")
    normalized = replace(law, mode=geo.NORMALIZED_TRANSPORT)
    reach, e, _ = np.asarray(geo.SHAPES).T
    offset = geo.log_planar_amplification(scale, reach, e)
    return transport_ceiling(grid, scale, normalized)+np.tile(offset, 3)


def event_upper(c, d, mu, chol, transform, lo, hi):
    """Largest single-reading probabilities over each admissible tilt box.

    The joint probability is at most each marginal probability. Here
    transform = Cov(readings, coefficients) = H T, conditionally on points.
    """
    center = c@transform.T
    half = d@np.abs(transform).T
    sigma = np.linalg.norm(chol, axis=1)
    upper = np.zeros((len(c), len(mu)))
    for j in range(len(lo)):
        left = mu[None, :, j]+(center[:, j]-half[:, j])[:, None]
        right = mu[None, :, j]+(center[:, j]+half[:, j])[:, None]
        opt = np.clip(.5*(lo[j]+hi[j]), left, right) if np.isfinite(lo[j]) else left
        logp = marginal_log_mass(opt, sigma[j], lo[j], hi[j])
        np.minimum(upper, logp, out=upper)
    if not np.isfinite(upper).all():
        raise ArithmeticError("Unresolved shifted marginal probability")
    return upper


def log_moment(c, d, beta, covariance):
    """Upper on the log Gaussian moment for each combination of cell and label."""
    projection = c@covariance
    quadratic = np.sum(.5*(c*projection+d*d)+np.abs(projection)*d, axis=1)
    if np.any(quadratic < 0.) or np.any(d < 0.):
        raise ArithmeticError("Invalid covariance allowance")
    return c@beta.T+d@np.abs(beta).T+quadratic[:, None]


def annular_log_masses(grid, base, c, d, beta, covariance, shape, *, event=None):
    """One column per component before applying its point likelihood or packet mass."""
    values = np.linalg.eigvalsh(covariance)
    if (not np.isfinite(values).all() or values[0] < -1.e-12 or values[-1] > 1.+1.e-12
            or np.max(np.abs(covariance-covariance.T)) > 1.e-12):
        raise ValueError("The coefficient covariance must be a symmetric contraction")
    if event is not None:
        mu, chol, T, lo, hi = event
        if mu.shape != (len(beta), 2) or chol.shape != (2, 2) or T.shape != (2, c.shape[1]):
            raise ValueError("Wrong conditional dimensions")
        np.linalg.cholesky(covariance-T.T@T)
        transform = chol@T
    rows = []
    # Keep at most a few hundred 882-shape rows in memory at once. No
    # geographic evaluation, component, or positive area is dropped.
    step = max(1, 256//grid.count)*grid.count
    for start in range(0, len(grid.area), step):
        sl = slice(start, start+step)
        estimate = log_moment(c[sl], d[sl], beta, covariance)
        estimate += base[sl][:, shape]
        if event is not None:
            estimate += event_upper(c[sl], d[sl], mu, chol, transform, lo, hi)
        estimate += np.log(grid.area[sl]*1.e-5)[:, None]
        if not np.isfinite(estimate).all():
            raise ArithmeticError("Nonfinite cell integral")
        rows.append(logsumexp(estimate.reshape(-1, grid.count, len(beta)), axis=1))
    return np.vstack(rows)
