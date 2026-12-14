"""Candidate exact Gaussian mixture quantile inversion for large map blocks.

Weighted quantiles of the component means propose starting values only. Every
accepted value is checked against the complete weighted CDF. Separated mixtures
receive a signed tail calculation when nearly flat on the CDF scale.
"""

from math import fsum, log

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri

INV_SQRT_2PI = 1./np.sqrt(2.*np.pi)
TOLERANCE = 1.e-12
LOG_ATOL = 1.e-9
CDF_GUARD = 8.e-14
COMPENSATED_GUARD = 4.e-15


def initial_guesses(weights, means, variances, levels):
    """Start near the right probability mass even in a widely separated mixture."""
    order = np.argsort(means.T, axis=1)
    cumulative = np.cumsum(weights[order], axis=1)
    points = np.arange(means.shape[1])

    def location(p):
        rank = np.argmax(cumulative >= p*cumulative[:, -1:], axis=1)
        return means[order[points, rank], points]

    # For overlapping components, allow for spread within each normal. This
    # shift would be exact for normally distributed means with equal noise.
    between = (location(.75)-location(.25))/(2.*ndtri(.75))
    within = np.sqrt(np.maximum(weights @ variances, 1.e-16))
    shift = np.hypot(between, within)-between
    return np.array([location(p) + ndtri(p)*shift for p in levels])


def exact_weights(weights):
    """Put binary weights on a common integer grid, only for scalar fallbacks."""
    ratios = [w.as_integer_ratio() for w in weights]
    denominator = max(b for _, b in ratios)  # each denominator is a power of two
    counts = np.array([a*(denominator//b) for a, b in ratios], dtype=object)
    return counts, sum(counts), denominator


def signed_root(weights, mu, sigma, p, left, right, exact):
    """Resolve a nearly flat CDF by balancing Gaussian tail masses in log space.

    For standardized coordinates u >= 0 subtract the upper tail from one.
    Subtract p times the total weight using exact integer arithmetic for the
    constant mass. Rounding an almost balanced sum can move a root across a gap.
    The log ratio of all positive and negative terms has the sign of F(x)-p
    even when the two tail sums are both too small to represent as probabilities.
    """
    if left == right:
        return left
    logw = np.log(weights)
    counts, total, scale = exact
    numerator, denominator = p.as_integer_ratio()
    log_scale = log(scale*denominator)

    def sign(x):
        u = (x-mu)/sigma
        above = u >= 0.
        base = denominator*sum(counts[above]) - numerator*total
        tails = logw + log_ndtr(-np.abs(u))
        a = logsumexp(tails[~above])
        b = logsumexp(tails[above])
        if base > 0.:
            a = np.logaddexp(a, log(base)-log_scale)
        elif base < 0.:
            b = np.logaddexp(b, log(-base)-log_scale)
        return a-b

    # Rounding of a component quantile can put the root just outside a bound.
    if sign(left) >= 0.:
        return left
    if sign(right) <= 0.:
        return right
    return brentq(sign, left, right, xtol=1.e-13, maxiter=160)


def probability_budget(slope, distance, sigma_min):
    """Minimum CDF change across LOG_ATOL given a nearby evaluation of its derivative.

    A prior step and a further move by LOG_ATOL change each z-score by at
    most h. A density contribution with |z| <= 12 keeps at least a fraction
    exp(-12h-h²/2) of its value. All farther terms together contribute less
    than 3e-24 at the derivative evaluation because sigma >= 1e-8.
    """
    h = (distance + LOG_ATOL)/sigma_min
    floor = np.exp(-12.*h-.5*h*h)*np.maximum(0., slope-3.e-24)
    return floor*LOG_ATOL


def quantiles(law, probabilities):
    """Invert the complete mixture after normalizing by its actual total weight."""
    levels = np.asarray(probabilities, dtype=float)
    if levels.ndim != 1 or not np.all((levels > 0.) & (levels < 1.)):
        raise ValueError("Expected interior probabilities")
    raw, mean = np.asarray(law.weights, dtype=float), law.means
    if not np.isfinite(raw).all() or (raw < 0.).any() or not (raw > 0.).any():
        raise ValueError("Expected nonnegative weights with positive total mass")
    variances = law.variances
    if (raw == 0.).any():
        keep = raw > 0.
        raw, mean, variances = raw[keep], mean[keep], variances[keep]
    weights = raw/fsum(raw)
    sd = np.sqrt(np.maximum(variances, 1.e-16))
    output = np.empty((len(levels), mean.shape[1]))
    if not output.size:
        return output
    if len(weights) == 1:
        return mean + ndtri(levels[:, None])*sd
    starts = initial_guesses(weights, mean, variances, levels)
    inv_sd = 1./sd
    sigma_min = sd.min()
    exact = None
    for row, p, start in zip(output, levels, starts, strict=True):
        z = ndtri(p)
        single = mean + z*sd if z else mean
        lower, upper = single.min(0), single.max(0)
        x = np.clip(start, lower, upper)
        xlo, xhi = lower, upper
        columns = np.arange(len(x))
        mu, inv = mean, inv_sd
        budget = 0.
        for iteration in range(16):
            u = (x-mu)*inv
            work = ndtr(u)
            y = weights @ work - p
            small = np.abs(y) < TOLERANCE
            guarded = np.abs(y)+CDF_GUARD
            if small.all() and (guarded <= budget).all():
                row[columns] = x
                break
            np.multiply(u, u, out=work)
            work *= -.5
            np.exp(work, out=work)
            work *= inv
            work *= weights[:, None]
            slope = INV_SQRT_2PI*work.sum(axis=0)
            # Even a tiny residual can be misleading on a mixture plateau.
            budget = probability_budget(slope, 0., sigma_min)
            refine = (small & (guarded > budget) & (budget <= 2.*CDF_GUARD)
                      & (budget > 2.*COMPENSATED_GUARD))
            if refine.any():
                # For less extreme gaps recover a few more digits by summing
                # the signed terms before deciding whether a scalar root is needed.
                terms = weights[:, None]*(ndtr(u[:, refine])-p)
                y[refine] = [fsum(col) for col in terms.T]
                guarded[refine] = np.abs(y[refine])+COMPENSATED_GUARD
                small[refine] = np.abs(y[refine]) < TOLERANCE
            done = small & (guarded <= budget)
            fallback = ~done & ((small & (budget <= 2.*COMPENSATED_GUARD)) | (iteration == 15))
            if fallback.any() and exact is None:
                exact = exact_weights(raw)
            for k in columns[fallback]:
                row[k] = signed_root(raw, mean[:, k], sd[:, k], p, lower[k], upper[k], exact)
            row[columns[done]] = x[done]
            done |= fallback
            if done.all():
                break
            xlo = np.where(y < 0., x, xlo)
            xhi = np.where(y > 0., x, xhi)
            # Halley's cubic update near the root. Fall back to Newton when its
            # curvature correction is too large, then bisect outside the bracket.
            curve = -INV_SQRT_2PI*np.einsum("ij,ij,ij->j", work, u, inv)
            correction = .5*y*curve/np.maximum(slope*slope, 1.e-30)
            divisor = slope*(1.-np.where(np.abs(correction) < .5, correction, 0.))
            step = x-y/np.maximum(divisor, 1.e-15)
            proposal = np.where((xlo < step) & (step < xhi), step, (xlo+xhi)/2.)
            budget = probability_budget(slope, np.where(done, 0., np.abs(proposal-x)), sigma_min)
            x = np.where(done, x, proposal)
            # Copying a wide array can cost more than a few redundant columns.
            if fallback.any() or np.count_nonzero(done) > .4*len(done):
                active = ~done
                columns = columns[active]
                budget = budget[active]
                x, xlo, xhi = x[active], xlo[active], xhi[active]
                mu, inv = mu[:, active], inv[:, active]
    return output
