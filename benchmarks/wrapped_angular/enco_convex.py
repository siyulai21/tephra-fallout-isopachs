"""Convex order after a two-reading Gaussian event, separately within labels.

The comparison Gaussian has the conditional centre and *pre-event* covariance.
The event changes both label evidence and the mean. Its covariance is not used
in place of the pre-event Gaussian covariance. See enco-convex-events/design.md.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import logsumexp

from src.empirical_isopach.models.wrapped_angular import geometry as geo
from .enco_censored import marginal_log_mass
from .enco_interpolation import weights
from .enco_moments import ORDERS
from .enco_rearrangement import crossing


TOL = 1.e-8
LOG_TOL = 1.e-7


@dataclass
class Shift:
    """Intervals for the mean of Z, where Y = mu + H Z, conditional on the event."""
    lower: np.ndarray
    upper: np.ndarray
    fallback: np.ndarray
    capped: np.ndarray
    radius: np.ndarray


def boundary_log_density(mu, H, lo, hi, j, y):
    """Log of the boundary density times the other conditional interval mass."""
    if not np.isfinite(y):
        return np.full(len(mu), -np.inf)
    k = 1-j
    sd = np.linalg.norm(H[j])
    # The conditional variance is det(H Hᵀ) / Var(Y_j).
    rest = H[0, 0]*H[1, 1]/sd
    z = (y-mu[:, j])/sd
    at = mu[:, k]+z*((H[j]@H[k])/sd)
    try:
        lp = marginal_log_mass(at, rest, lo[k], hi[k])
    except ArithmeticError:
        # Isolate unresolved narrow intervals so a single row cannot replace
        # the derivative enclosure of every other shape in the group.
        lp = np.full(len(at), np.nan)
        for index, centre in enumerate(at):
            try:
                lp[index] = marginal_log_mass(centre, rest, lo[k], hi[k])
            except ArithmeticError:
                continue
    return -.5*z*z-.5*np.log(2.*np.pi)-np.log(sd)+lp


def signed_quotient(a, b, log_low, log_high):
    """Enclose (exp(a)−exp(b))/p. Unresolved differences are flagged for replacement."""
    a, b, log_low, log_high = [np.asarray(x, dtype=float) for x in (a, b, log_low, log_high)]
    both = np.isneginf(a) & np.isneginf(b)
    top, bottom = np.maximum(a, b), np.minimum(a, b)
    delta = np.subtract(bottom, top, out=np.full_like(a, -np.inf), where=~both)
    unstable = (~both & (delta >= -LOG_TOL)) | ~(np.isfinite(top) | both)
    with np.errstate(divide="ignore", invalid="ignore"):
        value = top+np.log(-np.expm1(delta))
    lower, upper = value-log_high, value-log_low
    unstable |= (~both & ~np.isfinite(lower)) | (upper > 700.)
    # Ratios below exp(−700) are enclosed by [0, exp(−700)].
    left = np.where(lower < -700., 0., np.exp(np.minimum(lower, 700.)))
    right = np.where(both, 0., np.exp(np.clip(upper, -700., 700.)))
    return np.where(a > b, left, -right), np.where(a > b, right, -left), unstable


def innovation_mean(mu, H, lo, hi, mass):
    """Enclose E[Z|A] using boundary derivatives and the independent entropy ball.

    The two residual readings have a common lower triangular Cholesky factor.
    mass contains the low and high endpoints of a log probability bracket.
    Components with no finite lower endpoint are handled outside this function.
    """
    mu, H, lo, hi, mass = [np.asarray(x, dtype=float) for x in (mu, H, lo, hi, mass)]
    if (mu.ndim != 2 or mu.shape[1] != 2 or H.shape != (2, 2) or lo.shape != (2,) or hi.shape != (2,)
            or mass.shape != mu.shape or not np.isfinite(mu).all() or not np.isfinite(H).all()
            or H[0, 1] != 0. or np.any(np.diag(H) <= 0.) or not (lo < hi).all()
            or not np.isfinite(mass).all() or np.any(mass[:, 1] < mass[:, 0]) or np.any(mass > 1.e-12)):
        raise ValueError("Require two ordered positive-probability readings and a nonsingular Gaussian")
    log_low, log_high = np.minimum(mass, 0.).T
    # A nontrivial Gaussian reading event has p<1. Log sums can nevertheless
    # return 0 for both endpoints, spuriously forcing the conditional mean to
    # zero by the entropy cap. Loosen only this derivative calculation near 1.
    if np.isfinite(lo).any() or np.isfinite(hi).any():
        log_low = np.minimum(log_low, -4.e-15)
    radius = np.sqrt(-2.*log_low)
    below, above = np.empty_like(mu), np.empty_like(mu)
    fallback = np.zeros(len(mu), bool)
    for j in range(2):
        a = boundary_log_density(mu, H, lo, hi, j, lo[j])
        b = boundary_log_density(mu, H, lo, hi, j, hi[j])
        left, right, uncertain = signed_quotient(a, b, log_low, log_high)
        below[:, j], above[:, j] = left, right
        fallback |= (uncertain | (np.isfinite(lo[j]) & ~np.isfinite(a))
                     | (np.isfinite(hi[j]) & ~np.isfinite(b)))
    # Hᵀ grad_mu log p in row-vector form. Propagate signs before centring,
    # since a very wide positive interval can have a tiny lower endpoint.
    positive, negative = np.maximum(H, 0.), np.minimum(H, 0.)
    with np.errstate(over="ignore", invalid="ignore"):
        a = below@positive+above@negative
        b = above@positive+below@negative
    fallback |= ~np.isfinite(a).all(axis=1) | ~np.isfinite(b).all(axis=1)
    cap = radius[:, None]
    capped = (~fallback) & np.any((a < -cap) | (b > cap), axis=1)
    near = (np.abs(np.minimum(b, cap)-np.maximum(a, -cap)) <= LOG_TOL)
    cross = np.maximum(a, -cap) > np.minimum(b, cap)
    if ((cross & ~near).any(axis=1) & ~fallback).any():
        raise ArithmeticError("Entropy and derivative enclosures are disjoint")
    fallback |= cross.any(axis=1)
    lower = np.where(fallback[:, None], -cap, np.maximum(a, -cap))
    upper = np.where(fallback[:, None], cap, np.minimum(b, cap))
    if not np.isfinite(lower+upper).all() or (upper < lower).any():
        raise ArithmeticError("Unresolved conditional mean")
    return Shift(lower, upper, fallback, capped & ~fallback, radius)


def coefficient_box(b, D, shift):
    """Mean interval in coefficient coordinates, with Cov(Y, beta) = H D."""
    b, D = np.asarray(b, dtype=float), np.asarray(D, dtype=float)
    if (b.ndim != 2 or D.shape != (2, b.shape[1]) or shift.lower.shape != (len(b), 2)
            or shift.upper.shape != shift.lower.shape or not np.isfinite(b).all()
            or not np.isfinite(D).all() or np.any(shift.upper < shift.lower)):
        raise ValueError("Incompatible coefficient and innovation dimensions")
    centre = b+(.5*(shift.lower+shift.upper))@D
    half = (.5*(shift.upper-shift.lower))@np.abs(D)
    return centre, half


def original_weights(grid, scale, law, steps=4):
    """Remove planar normalization algebraically at every transport vertex."""
    if law.mode != geo.CROSSWIND_POLAR:
        raise ValueError("Only the registered original crosswind law is covered")
    candidate = replace(law, mode=geo.NORMALIZED_TRANSPORT)
    log_mass, _, error, _ = weights(grid, scale, candidate, steps)
    reach, e, _ = np.asarray(geo.SHAPES).T
    offset = geo.log_planar_amplification(scale, reach, e)
    return log_mass+np.tile(offset, 3), error


def distribution(base, c, d, b, radius, C):
    """Upper log first moments and pre-event deviations for each weighted row."""
    base, c, d, b, radius, C = [np.asarray(x, dtype=float) for x in (base, c, d, b, radius, C)]
    if (base.shape != (len(c), len(b)) or c.ndim != 2 or d.shape != c.shape or b.ndim != 2
            or radius.shape != b.shape or C.shape != (c.shape[1], c.shape[1])
            or b.shape[1] != c.shape[1] or (d < 0.).any() or (radius < 0.).any()
            or not np.isfinite(C).all() or np.max(np.abs(C-C.T)) > 1.e-12):
        raise ValueError("Incompatible basis, mean and covariance boxes")
    eig = np.linalg.eigvalsh(C)
    if eig[0] < -1.e-12 or eig[-1] > 1.+1.e-12:
        raise ValueError("Require a positive semidefinite contraction before the event")
    projected = c@C
    variance = np.sum(c*projected+2.*d*np.abs(projected)+d*d, axis=1)
    mean = base+c@b.T+d@np.abs(b).T+(np.abs(c)+d)@radius.T
    if (variance < 0.).any() or not np.isfinite(mean).all():
        raise ArithmeticError("Invalid shifted Gaussian upper")
    return mean+.5*variance[:, None], np.sqrt(variance)


def component_bounds(log_moment, sd, levels):
    """First moment, selected orders and rearrangement, prior to any mixing."""
    log_moment, sd = np.asarray(log_moment, dtype=float), np.asarray(sd, dtype=float)
    t = np.asarray(levels, dtype=float)
    bracket = crossing(log_moment, sd, t)
    moments = []
    for order in ORDERS:
        # Minkowski gives an upper on the L^order norm of volume itself.
        norm = logsumexp(log_moment+.5*(order-1.)*(sd*sd)[:, None], axis=0)
        moments.append(np.minimum(0., order*(norm[:, None]-np.log(t))))
    best = np.minimum.reduce(moments)
    if (bracket.secant > best+TOL).any() or (bracket.tangent > moments[0]+TOL).any():
        raise ArithmeticError("Ordering of moment and rearrangement controls failed")
    return dict(first=moments[0], orders=best, chord50=bracket.secant[0], chord25=bracket.secant[1],
                tangent50=bracket.tangent[0], tangent25=bracket.tangent[1],
                combined50=np.minimum(best, bracket.tangent[0]),
                combined25=np.minimum(best, bracket.tangent[1]))


@dataclass
class Maximum:
    log_upper: float
    log_simple: float
    prefix: int


def maximum(log_low, log_high, log_value):
    """Maximize a ratio of nonnegative weighted sums with log interval weights."""
    log_low, log_high, log_value = [np.asarray(x, dtype=float) for x in (log_low, log_high, log_value)]
    if (log_low.ndim != 1 or log_high.shape != log_low.shape or log_value.shape != log_low.shape
            or any(np.isnan(x).any() or np.isposinf(x).any() for x in (log_low, log_high, log_value))
            or (log_low > log_high).any() or not np.isfinite(log_high).any() or (log_value > 1.e-12).any()):
        raise ValueError("Invalid log probability or mass interval")
    order = np.argsort(-log_value, kind="stable")
    scale = log_high.max()
    a, b, u = log_low[order]-scale, log_high[order]-scale, log_value[order]

    def sums(before, after):
        left = np.r_[-np.inf, np.logaddexp.accumulate(before)]
        right = np.r_[np.logaddexp.accumulate(after[::-1])[::-1], -np.inf]
        return np.logaddexp(left, right)

    top, bottom = sums(b+u, a+u), sums(b, a)
    ratio = np.subtract(top, bottom, out=np.full_like(top, -np.inf), where=np.isfinite(bottom))
    valid = np.flatnonzero(np.isfinite(bottom))
    k = int(valid[np.argmax(ratio[valid])])
    simple = min(0., top[-1]-bottom[0]) if np.isfinite(bottom[0]) else 0.
    if ratio[k] > simple+TOL:
        raise ArithmeticError("Optimized probability exceeds the simple ceiling")
    return Maximum(float(min(0., ratio[k])), float(simple), k)
