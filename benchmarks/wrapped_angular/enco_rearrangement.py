"""Upper-tail rearrangement for cellwise Gaussian log thickness.

The secant lower bracket is on the implicit *ceiling*, never on probability.
All logarithms are natural. A row indexes a disk cell and a column a shape.
The row deviations are common to the shapes in one covariance group.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, log_ndtr, logsumexp

from .enco_envelope import basis_ranges, mesh, posterior_bounds, transport_ceiling
from .enco_moments import ORDERS, log_norms, thresholds
from .enco_tilt import grouped
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation


SCORES = np.arange(-32., 6.125, .25)
STEPS = (.5, .25)


def coefficients(deviation, scores=SCORES):
    """Tangents and values of G_s(r), with a separate exact row for r=1.

    For near-cancellation use a conservative bound on (G-rB)/G. The tangent
    line of log Phi at z gives log G - log(rB) <= s*(z+lambda(z)+s/2).
    Here lambda=phi/Phi, and lambda*(z+lambda)<1 by positivity of the
    variance under upper truncation. The positive quadratic root implies
    z+lambda < (z+hypot(z,2))/2. This is safe even at very small s>0.
    """
    sigma = np.asarray(deviation, dtype=float)
    z = np.asarray(scores, dtype=float)
    if (sigma.ndim != 1 or sigma.size == 0 or not (np.isfinite(sigma) & (sigma >= 0.)).all()
            or z.ndim != 1 or z.size == 0 or not np.isfinite(z).all()
            or not (np.diff(z) > 0.).all() or z[0] < -32. or z[-1] > 6.):
        raise ValueError("Require finite deviations and ordered scores in [-32, 6]")
    z, s = z[:, None], sigma[None, :]
    log_r = log_ndtr(z)
    log_g = log_ndtr(z+s)
    log_b = -s*(z+.5*s)
    delta = log_r + log_b - log_g
    if (delta > 1.e-10).any() or (log_b > 512.).any():
        raise ArithmeticError("Unexpected Gaussian tail derivative")
    near = (delta > -1.e-6) & (s > 0.)
    if near.any():
        conservative = -.5*s*(z+np.hypot(z, 2.)+s)
        delta[near] = conservative[near]
    g = np.exp(log_g)
    a = g * -np.expm1(delta)
    b = np.exp(log_b)
    constant = sigma == 0.
    a[:, constant] = 0.
    b[:, constant] = 1.
    g[:, constant] = np.exp(log_r)
    a = np.vstack((a, (~constant).astype(float)))
    b = np.vstack((b, constant.astype(float)))
    g = np.vstack((g, np.ones(sigma.size)))
    return np.r_[np.exp(log_r.ravel()), 1.], a, b, g


def secant(r, log_g_over_r, log_t):
    """Log of the chord crossing from below using all positive grid points.

    A chord from zero to a negative first residual crosses only at zero.
    A nonnegative residual at 1 makes the implicit ceiling 1. The purely
    deterministic case is evaluated before this function is called.
    """
    residual = log_g_over_r-log_t
    if (np.diff(residual, axis=0) > 2.e-10).any():
        raise ArithmeticError("Nonmonotone H(r)/r on the score grid")
    endpoints = (residual < 0.).argmax(axis=0)
    hit = residual[-1] < 0.
    result = np.zeros(len(log_t))
    result[hit & (endpoints == 0)] = -np.inf
    column = np.flatnonzero(hit & (endpoints > 0))
    k = endpoints[column]
    lo, hi = r[k-1], r[k]
    u, v = residual[k-1, column], residual[k, column]
    if (u < 0.).any() or (v >= 0.).any():
        raise ArithmeticError("Unbracketed zero")
    # Positive residual lo*T*expm1(u) and negative residual hi*T*expm1(v).
    # Cancel T and form the fraction in log space to prevent overflow.
    with np.errstate(divide="ignore"):
        ratio = np.log(lo/hi) + u + np.log(-np.expm1(-u)) - np.log(-np.expm1(v))
    result[column] = np.log(lo + (hi-lo)*expit(ratio))
    return result


def tangents(log_a, log_b, log_t, log_total):
    """Smallest log probability implied by the grid, Markov and one."""
    difference = log_b - log_t
    valid = difference < -1.e-11
    # Invalid or nearly vanishing denominators cannot improve another bound.
    gap = np.where(valid, difference, -1.)
    log_denom = log_t + np.log(-np.expm1(gap))
    best = np.where(valid, log_a-log_denom, np.inf).min(axis=0)
    return np.minimum(best, np.minimum(0., log_total-log_t))


@dataclass
class Bracket:
    # Rows are the two nested score grids, then component and threshold.
    secant: np.ndarray
    tangent: np.ndarray


def crossing(log_m, deviation, levels):
    """Bracket the implicit ceiling at four or more levels, or any subset.

    Cell log moments include the geographic weights. Rounding tiny relative
    moments upwards for tangents and downwards for secants avoids subnormal
    exponentiation and preserves the direction of each inequality.
    """
    table = np.asarray(log_m, dtype=float)
    t = np.asarray(levels, dtype=float)
    s = np.asarray(deviation, dtype=float)
    if (table.ndim != 2 or table.size == 0 or not np.isfinite(table).all()
            or s.shape != (len(table),) or not (np.isfinite(s) & (s >= 0.)).all()
            or t.ndim != 1 or t.size == 0 or not (np.isfinite(t) & (t > 0.)).all()):
        raise ValueError("Expected finite log moments, matching deviations and positive thresholds")
    shape = (len(STEPS), table.shape[1], len(t))
    if not s.any():
        # The event is strict, including equality at a deterministic threshold.
        mass = logsumexp(table, axis=0)
        exact = np.where(mass[:, None] > np.log(t), 0., -np.inf)
        return Bracket(np.broadcast_to(exact, shape), np.broadcast_to(exact, shape))
    center = table.max(axis=0)
    relative = table-center
    down = relative < -700.
    np.maximum(relative, -700., out=relative)
    np.exp(relative, out=relative)
    log_total = np.log(relative.sum(axis=0))
    r, a, b, g = coefficients(s)
    # A sum of products below the smallest normal can be rounded upwards
    # by adding n*tiny to each nonnegative coefficient sum. Omitting this
    # on the exact zero endpoint for B avoids an artificial denominator.
    allowance = len(table)*np.finfo(float).tiny
    log_a = np.log(a @ relative + allowance)
    beta = b @ relative
    beta += allowance
    if np.all(s > 0.):
        beta[-1] = 0.
    with np.errstate(divide="ignore"):
        log_b = np.log(beta)
    relative[down] = 0.
    log_g_over_r = np.log(g @ relative) - np.log(r)[:, None]
    low, upper = np.empty(shape), np.empty(shape)
    for grid, stride in enumerate((2, 1)):
        rows = np.r_[np.arange(0, len(r)-1, stride), len(r)-1]
        rr, aa, bb, gg = r[rows], log_a[rows], log_b[rows], log_g_over_r[rows]
        for j, value in enumerate(t):
            log_t = np.log(value)-center
            low[grid, :, j] = secant(rr, gg, log_t)
            upper[grid, :, j] = tangents(aa, bb, log_t, log_total)
    if (not np.isfinite(upper).all() or np.isnan(low).any() or (low > upper+1.e-9).any()
            or (upper[1] > upper[0]+1.e-9).any() or (low[0] > low[1]+1.e-9).any()):
        raise ArithmeticError("Invalid bracket or nested grid comparison")
    return Bracket(low, upper)


def cell_distribution(log_base, center, allowance, posterior):
    """Same upper mean and deviation as the point-only seven-order calculation."""
    p = posterior
    if len(p.influence) or np.any(p.lower != 0.) or np.any(p.upper != 0.):
        raise ValueError("This calculation requires point data")
    c, d = center, allowance
    projected = c @ p.covariance
    variance = np.sum(projected*c + d*d, axis=1) + 2.*np.sum(d*np.abs(projected), axis=1)
    if (variance < 0.).any():
        raise ArithmeticError("Negative variance bound")
    m = c @ p.beta.T
    m += d @ np.abs(p.beta).T
    m += log_base
    m += .5*variance[:, None]
    return m, np.sqrt(variance)


def envelope(data, domain, mode, level, **settings):
    """Reconstruct prior moments and bracket the implicit limit before combining."""
    if data.censored.any():
        raise ValueError("Point-only study")
    continuation = Continuation.from_training(mode, data.xy, domain.axis_scale)
    grid = mesh(domain, continuation.inner_radius_km, level)
    t = thresholds(domain)

    def stream():
        previous = None
        for group in grouped(data, domain, continuation, **settings):
            if previous is None or previous[0] != group.design[0]:
                log_base = transport_ceiling(grid, group.design[0], continuation)
                log_base += np.log(1.e-5*grid.area)[:, None]
            if previous != group.design:
                c, d = basis_ranges(grid, group.design, continuation)
                previous = group.design
            yield group, log_base, c, d

    return aggregate(stream(), t, len(grid.area))


def aggregate(stream, t, cells):
    """Combine one log-mass table and one basis box per covariance group."""
    order = np.asarray(ORDERS)[:, None, None]
    logs, raw, clipped, best, mixed, chords, lines = [], [], [], [], [], [], []
    shape = (len(STEPS), len(t))
    unresolved, improved = np.zeros(shape, int), np.zeros(shape, int)
    unresolved_logs = []
    for group, log_base, c, d in stream:
        p = posterior_bounds(group)
        norms = log_norms(log_base, c, d, p)
        ratios = order*(norms[:, :, None]-np.log(t))
        optimized = np.minimum(0., ratios.min(axis=0))
        m, s = cell_distribution(log_base, c, d, p)
        np.testing.assert_allclose(logsumexp(m, axis=0), norms[0], rtol=0., atol=1.e-10)
        bracket = crossing(m, s, t)
        if np.any(bracket.secant > optimized+1.e-9):
            raise ArithmeticError("Implicit lower bracket exceeds the moment ceiling")
        upper = np.minimum(bracket.tangent, optimized)
        loga = group.loga[:, None]
        raw.append(logsumexp(ratios+loga, axis=1))
        clipped.append(logsumexp(np.minimum(ratios, 0.)+loga, axis=1))
        best.append(logsumexp(optimized+loga, axis=0))
        mixed.append(logsumexp(upper+loga, axis=1))
        chords.append(logsumexp(bracket.secant+loga, axis=1))
        lines.append(logsumexp(bracket.tangent+loga, axis=1))
        missing = np.isneginf(bracket.secant)
        unresolved += missing.sum(axis=1)
        improved += (bracket.tangent > optimized+1.e-10).sum(axis=1)
        unresolved_logs.append(logsumexp(np.where(missing, bracket.tangent+loga, -np.inf), axis=1))
        logs.append(group.loga)
    log_weight = np.concatenate(logs)
    log_denom = logsumexp(log_weight)
    keys = ("raw", "clipped", "best", "mixed", "chords", "lines", "unresolved_log_upper")
    groups = (raw, clipped, best, mixed, chords, lines, unresolved_logs)
    out = {k: logsumexp(np.stack(v), axis=0)-log_denom for k, v in zip(keys, groups, strict=True)}
    for k in ("clipped", "best", "mixed", "chords", "lines"):
        out[k] = np.minimum(0., out[k])
    if ((out["mixed"] > out["best"]+1.e-9).any() or (out["chords"] > out["mixed"]+1.e-9).any()
            or (out["mixed"] > out["lines"]+1.e-9).any() or not np.isfinite(out["mixed"]).all()):
        raise ArithmeticError("Inconsistent aggregate bounds")
    return dict(components=len(log_weight), cells=cells, levels=t,
                unresolved_count=unresolved, moment_improves_count=improved, **out)
