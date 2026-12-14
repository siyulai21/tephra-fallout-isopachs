"""Interval width constraints from the coefficient covariance at complete readings.

The model, design and conditional laws are fixed. The values and censoring
of the readings do not enter the covariance calculation. A stored mixture
uses its own component covariances and weights in a separate comparison.
"""

from dataclasses import dataclass
from math import erfc, fsum

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import erf, ndtr, ndtri

from src.empirical_isopach.core.distributions import Marginals
from src.empirical_isopach.core.mixture_quantiles import quantiles


TOL = 1.e-8
Q = .95
NORMAL_WIDTH = 2.*ndtri((1.+Q)/2.)
INTERCEPT_SD = 4.
EDGE_STEP = 4.e-9
SIGN_GUARD = 1.e-14
MASS_SENSITIVITY = 1.e-13


def validate(a, b, tol=TOL):
    """Maximum difference after scaling by the larger of one or the reference magnitude."""
    diff = np.max(np.abs(np.asarray(a)-b)/np.maximum(1., np.abs(b)))
    if not np.isfinite(diff) or diff > tol:
        raise ArithmeticError(f"Precision check differs by {diff:.12g}")
    return float(diff)


def cholesky(matrix):
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not len(matrix)
            or not np.isfinite(matrix).all()):
        raise ValueError("Expected a finite square matrix")
    validate(matrix.T, matrix, tol=1.e-12)
    return np.linalg.cholesky(.5*(matrix+matrix.T))


def squared_norm(x):
    return np.einsum("ij,ij->i", x, x)


@dataclass
class Noise:
    covariance: np.ndarray
    lower: np.ndarray
    volume_variance: float

    @classmethod
    def from_covariance(cls, matrix):
        """Condition further on every coefficient except the global intercept."""
        lower = cholesky(matrix)
        one = solve_triangular(lower, np.ones(len(matrix)), lower=True)
        return cls(matrix, lower, 1./(INTERCEPT_SD**-2+one@one))


@dataclass
class Conditional:
    covariance: np.ndarray
    variance: np.ndarray
    volume_variance: float


def stored(covariance, rows):
    """Use a stored covariance directly, without inferring label or amplitude."""
    lower = cholesky(covariance)
    first = np.zeros(len(lower))
    first[0] = 1.
    precision = solve_triangular(lower, first, lower=True)
    volume = INTERCEPT_SD**2/(precision@precision)
    variance = squared_norm(rows@lower)
    if not np.isfinite(variance).all() or not volume > 0.:
        raise ArithmeticError("Nonfinite variance or nonpositive volume scale")
    return Conditional(covariance, variance, volume)


def condition(B, noise, rows):
    """Use a complete-reading precision factor, even for censored surveys."""
    if (B.ndim != 2 or rows.ndim != 2 or B.shape[1] != rows.shape[1]
            or not np.all(B[:, 0] == INTERCEPT_SD) or not np.isfinite(B).all()
            or not np.isfinite(rows).all()):
        raise ValueError("Expected a finite observation matrix with intercept 4 and compatible rows")
    white = solve_triangular(noise.lower, B, lower=True)
    identity = np.eye(B.shape[1])
    precision = identity+white.T@white
    lower = cholesky(precision)
    inverse = solve_triangular(lower, identity, lower=True)
    variance = squared_norm(rows@inverse.T)
    if np.any(variance > squared_norm(rows)+TOL) or not np.isfinite(variance).all():
        raise ArithmeticError("Complete readings increased a within-label variance")
    return Conditional(inverse.T@inverse, variance, noise.volume_variance)


def direct(B, noise, rows):
    """Independent prediction-error minimum in observation space."""
    covariance = B@B.T+noise.covariance
    a = np.linalg.solve(covariance, B@rows.T)
    return squared_norm(rows-a.T@B)+squared_norm(a.T@noise.lower)


def weights(raw):
    raw = np.asarray(raw, dtype=float)
    if (raw.ndim != 1 or not np.isfinite(raw).all() or (raw < 0.).any()
            or abs(fsum(raw)-1.) > 1.e-12):
        raise ValueError("Expected finite normalized probabilities")
    return raw/fsum(raw)


def concentration(w, sd, width):
    """Ceiling for interval mass, allowing zero-deviation components at a point."""
    w, sd, width = (np.asarray(x, dtype=float) for x in (w, sd, width))
    if (sd.ndim != 2 or w.shape != (len(sd),) or width.shape != (sd.shape[1],)
            or not np.isfinite(sd).all() or (sd < 0.).any() or (width < 0.).any()
            or not np.isfinite(width).all()):
        raise ValueError("Expected nonnegative finite deviations and interval lengths")
    arg = np.divide(width, np.sqrt(8.)*sd, out=np.full_like(sd, np.inf), where=sd > 0.)
    return w@erf(arg)


@dataclass
class Width:
    lower: np.ndarray
    upper: np.ndarray
    mass: np.ndarray
    largest_sd: np.ndarray
    radius: np.ndarray


def concentration_radius(q, mass, largest_sd, *, margin=MASS_SENSITIVITY):
    """Sensitivity of the width to an error in the reported interval mass.

    The hazard of each centred two-sided survival at w>=0 is at least
    1/(sqrt(2*pi)*s_max). This survives mixing because the hazard of a
    mixture is a survival-weighted average. Integrate between this candidate
    and the root and bound the log-survival difference by the mass error
    divided by the smaller survival. A zero root may have H(0)>q, which
    can only reduce the required change in mass. The assumed extra margin
    is a sensitivity diagnostic, not a proof of floating-point accuracy.
    """
    mass, largest_sd = (np.asarray(x, dtype=float) for x in (mass, largest_sd))
    if (not 0. < q < 1. or not 0. <= margin < 1. or mass.shape != largest_sd.shape
            or not np.isfinite(mass).all() or not np.isfinite(largest_sd).all()
            or np.any(largest_sd < 0.)):
        raise ValueError("Invalid inputs for mixture width sensitivity")
    delta = np.abs(mass-q)+margin
    if np.any(delta >= 1.-q):
        raise ArithmeticError("Unresolved survival probability")
    return np.sqrt(2.*np.pi)*largest_sd*delta/(1.-q-delta)


def floor(raw, sd, q=Q):
    """Left endpoint of a bisection bracket for the required interval width."""
    w = weights(raw)
    sd = np.asarray(sd, dtype=float)
    if (not 0. < q < 1. or sd.ndim != 2 or len(sd) != len(w)
            or not sd.shape[1] or not np.isfinite(sd).all() or (sd < 0.).any()):
        raise ValueError("Invalid deviations or desired interval probability")
    lo = np.zeros(sd.shape[1])
    largest_sd = sd[w > 0.].max(axis=0)
    hi = -2.01*ndtri((1.-q)*.5)*largest_sd
    fixed = concentration(w, sd, lo) >= q
    hi[fixed] = 0.
    for _ in range(52):
        mid = (lo+hi)*.5
        small = concentration(w, sd, mid) < q
        lo = np.where(small, mid, lo)
        hi = np.where(small, hi, mid)
    mass = concentration(w, sd, lo)
    if ((mass[~fixed] > q).any() or np.any(np.abs(mass[~fixed]-q) > TOL)
            or (concentration(w, sd, hi) < q-TOL).any()):
        raise ArithmeticError("Mixture concentration root unresolved")
    validate(lo, hi)
    # At w=0 only a shortfall can require movement. Overshooting the
    # target due to an atom is always compatible with zero width.
    radius = concentration_radius(q, np.where(fixed, q, mass), largest_sd)
    if not np.isfinite(radius).all() or np.any(radius > TOL*np.maximum(1., lo)):
        raise ArithmeticError("Mixture concentration width is too sensitive to mass error")
    return Width(lo, hi, mass, largest_sd, radius)


@dataclass
class Interval:
    low: np.ndarray
    high: np.ndarray
    cdf_low: np.ndarray
    cdf_high: np.ndarray
    low_clearance: np.ndarray
    high_clearance: np.ndarray
    width_radius: np.ndarray


def location(weights, mean, sd, endpoint, q):
    """Separate the CDF from q on each side of a proposed quantile.

    A tiny forward residual can coexist with a large horizontal error on a
    flat mixture. Re-evaluate independently by scalar erfc with compensated
    summation. Fail if either sign is too small to resolve in binary64.
    """
    left, right = endpoint-EDGE_STEP, endpoint+EDGE_STEP
    radius = np.maximum(endpoint-left, right-endpoint)
    if np.any(left >= endpoint) or np.any(right <= endpoint) or np.any(2.*radius > TOL):
        raise ArithmeticError("Mixture quantile has insufficient horizontal resolution")
    direction = 1. if q <= .5 else -1.
    probability = q if direction > 0. else 1.-q
    total = fsum(weights)

    def residual(x):
        u = direction*(mean-x)/(np.sqrt(2.)*sd)
        return direction/total*np.array([
            fsum(a*(.5*erfc(z)-probability) for a, z in zip(weights, col, strict=True)) for col in u.T])

    gap = np.minimum(-residual(left), residual(right))
    if not np.isfinite(gap).all() or np.any(gap <= SIGN_GUARD):
        raise ArithmeticError("CDF signs do not resolve the proposed mixture quantile")
    return gap, radius


def central(raw, mean, variance):
    """Direct central interval from all component means and deviations."""
    w = weights(raw)
    active = w > 0.
    if (mean.ndim != 2 or len(mean) != len(w) or variance.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(variance).all()
            or np.any(variance[active] < 1.e-16)):
        raise ValueError("Require compatible Gaussian locations and resolved positive variances")
    law = Marginals(w[active], mean[active], variance[active])
    low, high = quantiles(law, [.025, .975])
    # Direct CDF with the original component order, using the shorter tail.
    sd = np.sqrt(law.variances)
    left = law.weights@ndtr((low-law.means)/sd)
    right = 1.-law.weights@ndtr((law.means-high)/sd)
    validate(left, .025)
    validate(right, .975)
    if np.any(high <= low):
        raise ArithmeticError("Degenerate central interval")
    clearance_lo, r_lo = location(law.weights, law.means, sd, low, .025)
    clearance_hi, r_hi = location(law.weights, law.means, sd, high, .975)
    return Interval(low, high, left, right, clearance_lo, clearance_hi, r_lo+r_hi)
