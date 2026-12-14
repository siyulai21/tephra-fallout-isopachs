"""Independent probability calculations for the preliminary Gaussian event screen."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_triangular
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri_exp, roots_legendre

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.likelihood import interval_log_probability
from src.empirical_isopach.models.wrapped_angular.geometry import (
    NOISES, SCALES, Continuation, basis, local_kernel, transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES, screen
from .calibration_receipts import require

COUNTS = (2, 4, 8, 16, 32)
TAIL = 12.


@dataclass
class Components:
    point: np.ndarray  # Log point evidence including a common-scale prior
    screen: np.ndarray  # Production score, including independent event probabilities
    lower: np.ndarray  # Standardized bounds, shape (component, event)
    upper: np.ndarray
    logp: np.ndarray  # Individual log probabilities
    correlation: np.ndarray  # For one event, the correlation of two co-located readings
    mode: str
    group_size: int


def gaussian_block(data, means, gram, independent):
    """Return the point density and the conditional Gaussian for every bounded event."""
    exact, bound = ~data.censored, data.censored
    noise = independent**2 + data.log_sd**2 + 1e-9
    k = gram + np.diag(noise)
    chol = np.linalg.cholesky(k[np.ix_(exact, exact)])
    residual = solve_triangular(chol, (data.log_value[exact] - means[:, exact]).T, lower=True)
    score = -.5 * np.sum(residual**2, axis=0) - np.log(np.diag(chol)).sum() - .5 * exact.sum() * np.log(2. * np.pi)
    projection = solve_triangular(chol, k[np.ix_(exact, bound)], lower=True)
    mu = means[:, bound] + residual.T @ projection
    cov = k[np.ix_(bound, bound)] - projection.T @ projection
    return score, mu, cov, noise


def conditional(data, means, gram, independent):
    """Standardize one or two correlated events after conditioning on all point readings."""
    score, mu, cov, noise = gaussian_block(data, means, gram, independent)
    bound = data.censored
    sd = np.sqrt(np.diag(cov))
    if bound.sum() == 1:
        rho = 1. - noise[bound][0] / cov[0, 0]
        require(0. <= rho < 1., "Invalid co-location covariance")
    else:
        rho = cov[0, 1] / (sd[0] * sd[1])
        require(-1. < rho < 1., "Degenerate conditional covariance")
    interval = data.interval[bound]
    original = data.log_value[bound]
    lo = (np.where(interval, original, -np.inf) - mu) / sd
    hi = (np.where(interval, data.interval_log_upper[bound], original) - mu) / sd
    lp = log_ndtr(hi)
    if interval.any():
        lp[:, interval] = interval_log_probability(lo[:, interval], hi[:, interval])
    return score, lo, hi, lp, np.full(len(means), rho)


def candidate_groups(data, latitude, mode):
    """Yield means, covariance terms and priors in the exact production order on canonical data."""
    require(not np.any(data.lower_censored & ~data.interval), "One-sided minima must use the point policy")
    axis = EarthDomain.wgs84(latitude).axis_scale
    geometry = Continuation.from_training(mode, data.xy, axis)
    xy = data.xy * [1. / axis, axis]
    distances = {length: local_kernel(xy, xy, length) for f, length, _ in ARCHIVES if f}
    prior = geometry.log_shape_prior
    for scale in SCALES:
        means = transported_mean(data.xy, axis, scale, geometry)
        for amplitude, power in GEOMETRIES:
            b = basis(data.xy, axis, scale, amplitude, power, "wrapped", geometry)
            gram = b @ b.T
            for noise in NOISES:
                for f, length, weight in ARCHIVES:
                    signal = gram + f * noise * noise * distances[length] if f else gram
                    independent = noise * np.sqrt(1. - f)
                    yield means, signal, independent, prior, weight, geometry.mode


def components(data, latitude, mode):
    """Match shape and group order to the production screen. Evaluate every component."""
    data = data.canonical()
    require(1 <= data.censored.sum() <= 2 and data.interval.sum() <= 1, "Expected one or two supported events")
    pieces = []
    for means, signal, independent, prior, weight, effective in candidate_groups(data, latitude, mode):
        exact, lo, hi, lp, rho = conditional(data, means, signal, independent)
        old = screen(data, means, signal, independent)
        np.testing.assert_allclose(exact + lp.sum(axis=1), old, rtol=2e-11, atol=2e-9)
        pieces.append((exact + prior + np.log(weight), old + prior + np.log(weight), lo, hi, lp, rho))
    return Components(*(np.concatenate(a) for a in zip(*pieces, strict=True)), effective, len(prior))


def pair_coordinates(panel):
    """Put an interval or the more restrictive upper event first and reflect right-hand intervals."""
    left = np.isfinite(panel.lower)
    if left.any():
        require(left.sum() == len(panel.lower), "Missing interval in a two-event row")
        first = left.argmax(axis=1)
    else:
        first = panel.upper.argmin(axis=1)
    i = np.arange(len(first))
    lo, hi = panel.lower[i, first], panel.upper[i, first]
    b = panel.upper[i, 1 - first]
    reflect = lo > 0.
    return (np.where(reflect, -hi, lo), np.where(reflect, -lo, hi), b,
            np.where(reflect, -panel.correlation, panel.correlation), panel.logp[i, first])


@lru_cache(maxsize=None)
def unit_rule(order):
    x, weight = roots_legendre(order)
    angle = np.pi * (x + 1.) / 4.
    u = np.sin(angle)**2
    return np.log1p(-u), np.log(u), np.log(weight * np.sin(2. * angle) * np.pi / 4.)


def bivariate(coords, order):
    """Log joint event probability by a probability transform and conditional normal quadrature."""
    lo, hi, b, rho, lp = coords
    left, right, weight = unit_rule(order)
    out = np.empty_like(lp)
    step = max(1, 524288 // order)
    for start in range(0, len(out), step):
        s = slice(start, start + step)
        lcdf = np.logaddexp(log_ndtr(lo[s, None]) + left, log_ndtr(hi[s, None]) + right)
        r = rho[s, None]
        second = (b[s, None] - r * ndtri_exp(lcdf)) / np.sqrt((1. - r) * (1. + r))
        out[s] = lp[s] + logsumexp(weight + log_ndtr(second), axis=1)
    return out


def adaptive(coords, index, log_estimate):
    """Integrate on the standardized Gaussian coordinate, using the estimate only as a scale factor."""
    lo, hi, b, rho, _ = [x[index] for x in coords]
    sd = np.sqrt((1. - rho) * (1. + rho))

    def scaled(x):
        exponent = -.5 * (x*x + np.log(2. * np.pi)) + log_ndtr((b - rho*x) / sd)
        return np.exp(exponent - log_estimate)

    # Break wide domains around the ordinary mass and a potential tail mode.
    cuts = [lo, *sorted({cut for cut in (-8., 0., 8., rho * b) if lo < cut < hi}), hi]
    parts = [quad(scaled, x, y, epsabs=1.e-11, epsrel=1.e-11, limit=300)
             for x, y in zip(cuts[:-1], cuts[1:], strict=True)]
    total = sum(p[0] for p in parts)
    require(0. < total < np.inf, "Independent quadrature has no resolvable mass")
    return dict(component=int(index), first_low=float(lo) if np.isfinite(lo) else None,
                first_high=float(hi), second_high=float(b), rho=float(rho), log_estimate=float(log_estimate),
                log_adaptive=float(log_estimate + np.log(total)), relative_quad_error=sum(p[1] for p in parts)/total,
                absolute_log_difference=abs(float(np.log(total))))


@lru_cache(maxsize=None)
def gaussian_rule(order):
    x, w = roots_legendre(order)
    z = TAIL * x
    weights = w * TAIL * np.exp(-.5 * z**2) / np.sqrt(2. * np.pi)
    m = np.asarray(COUNTS)
    maxima = weights[:, None] * m * ndtr(z[:, None])**(m - 1)
    return z, weights, maxima


def cluster(a, rho, order):
    """Joint mass of 2, 4, 8, 16 or 32 equicorrelated upper events."""
    a, rho = np.broadcast_arrays(a, rho)
    require(a.ndim == 1 and np.all((0. <= rho) & (rho <= 1.)), "Expected one-dimensional valid correlations")
    z, weights, maxima = gaussian_rule(order)
    out = np.empty((len(a), len(COUNTS)))
    step = max(1, 524288 // order)
    for common in (True, False):
        where = np.flatnonzero((rho <= .5) == common)
        for start in range(0, len(where), step):
            rows = where[start:start + step]
            r = rho[rows, None]
            if common:
                p = ndtr((a[rows, None] - np.sqrt(r) * z) / np.sqrt(1. - r))
                for k in range(len(COUNTS)):
                    p *= p
                    out[rows, k] = p @ weights
            else:
                p = ndtr((a[rows, None] - np.sqrt(1. - r) * z) / np.sqrt(r))
                out[rows] = p @ maxima
    independent, identical = rho == 0., rho == 1.
    out[independent] = ndtr(a[independent, None])**np.asarray(COUNTS)
    out[identical] = ndtr(a[identical, None])
    return out
