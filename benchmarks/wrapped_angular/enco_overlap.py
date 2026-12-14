"""Probability transfer under a common-coordinate Gaussian intercept tilt.

For points the per-label comparison curve is exact. For a convex event on
additional readings it is an upper bound. Posterior label weights always
enter separately. See comparisons/wrapped-angular-covariance/enco-overlap.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import erf, log_ndtr, logsumexp, ndtr

TOL = 1.e-8
LOG_TOL = 1.e-7
MIN_LOG = -700.


def logarithms(*terms):
    values = tuple(np.asarray(x, dtype=float) for x in terms)
    if (values[0].ndim != 1 or not len(values[0])
            or any(x.shape != values[0].shape or np.isnan(x).any() or np.isposinf(x).any() for x in values)):
        raise ValueError("Need aligned nonempty log vectors, allowing negative infinity")
    return values


def arguments(log_a, log_b, d):
    a, b, d = logarithms(log_a, log_b, d)
    if (d < 0.).any() or (b > 1.e-12).any():
        raise ValueError("Expected nonnegative displacements and second masses at most one")
    return a, b, d


@dataclass(frozen=True)
class Weights:
    """Outer log intervals on normalized masses and on unnormalized evidence."""

    low: np.ndarray
    high: np.ndarray
    log_evidence_low: float
    log_evidence_high: float

    @classmethod
    def from_logs(cls, low, high):
        low, high = logarithms(low, high)
        if (low > high).any() or not np.isfinite(low).any():
            raise ValueError("Inverted mass intervals or no positive evidence floor")
        z, w = logsumexp(low), logsumexp(high)
        return cls(low-w, np.minimum(0., high-z), float(z), float(w))


@dataclass(frozen=True)
class Extremum:
    """Limits on sum R(a,b,d), across the supplied labels and direction."""

    low: float
    high: float
    width: float
    tiny: int
    fallback: int


def excess(a, b):
    """Positive part of exp(b) minus exp(a), allowing both masses zero."""
    base = np.zeros_like(a)
    positive = b > a
    base[positive] = np.exp(b[positive])*(-np.expm1(a[positive]-b[positive]))
    return base


def extremum(log_a, log_b, d):
    """Maximize b*Phi(Phi^-1(x)+d)-a*x separately at every label.

    Reduce to the smaller of a,b as second weight, adding (b−a)_+.
    The remaining increment is nonnegative and at most the smaller
    weight times erf(d/sqrt(8)). Guard tiny probabilities by an explicit
    upper allowance. No part of this function certifies directed rounding.
    """
    a, b, d = arguments(log_a, log_b, d)
    tiny = (b < MIN_LOG) & np.isfinite(b)
    base = excess(a, b)
    base[tiny] = 0.
    live = (d > 0.) & np.isfinite(a) & np.isfinite(b) & ~tiny
    # Only the increment may be tiny when the second weight is large.
    small = live & (a < MIN_LOG)
    live &= ~small
    tiny_count = int(tiny.sum()+small.sum())
    a, b, d = a[live], b[live], d[live]
    m = np.minimum(a, b)
    gap = np.abs(a-b)
    inc = np.exp(m)*erf(d/np.sqrt(8.))
    # At equal weights the increment attains this cap, even as d tends to zero.
    use = gap > 0.
    s, dist, size = gap[use], d[use], m[use]
    with np.errstate(over="ignore"):
        t = -s/dist
    upper, lower = t+.5*dist, t-.5*dist
    # If Phi(upper) < exp(-700), the increment is also that small.
    remote = upper < -38.
    tiny_count += int(remote.sum())
    upper, lower, s, size = (x[~remote] for x in (upper, lower, s, size))
    lp, lm = log_ndtr(upper), log_ndtr(lower)
    ratio = lm-lp+s
    error = 64.*np.finfo(float).eps*(1.+s+np.abs(lp)+np.abs(lm))
    fallback = np.isfinite(lm) & (ratio >= -np.maximum(1.e-12, error))
    high = np.exp(size+lp)
    cap = inc[use][~remote]
    exact = high[~fallback]*(-np.expm1(ratio[~fallback]))
    if not np.isfinite(exact).all() or (exact < 0.).any() or (exact > cap[~fallback]+1.e-12).any():
        raise ArithmeticError("Unexpected weighted probability increment")
    reserve = np.minimum(high[fallback], cap[fallback]).sum()
    # Every live label has two strictly positive masses and a positive
    # displacement. A rounded zero in the increment is therefore numerical.
    tiny_count += int((inc[~use] == 0.).sum()+(exact == 0.).sum()+(high[fallback] == 0.).sum())
    amount = float(base.sum()+inc[~use].sum()+exact.sum())
    width = float(reserve+tiny_count*np.exp(MIN_LOG))
    return Extremum(amount, amount+width, width, tiny_count, int(fallback.sum()))


def derivative_bracket(log_a, log_b, d, steps, chunk=1024):
    """Independent real-arithmetic integral limits using a unimodal derivative."""
    a, b, d = arguments(log_a, log_b, d)
    if (not isinstance(steps, int) or steps < 1 or not isinstance(chunk, int) or chunk < 1
            or np.any(a > 1.e-12)):
        raise ValueError("Use positive integer sizes and probability masses")
    low = high = float(np.maximum(0., np.exp(b)-np.exp(a)).sum())
    live = np.isfinite(a) & np.isfinite(b) & (d > 0.)
    gap, size, dist = np.abs(a[live]-b[live]), .5*(a[live]+b[live]), d[live]
    t = np.linspace(0., 1., steps+1)
    for i in range(0, len(gap), chunk):
        s, w, length = (x[i:i+chunk, None] for x in (gap, size, dist))
        x = length*t
        peak = np.sqrt(2.*s)
        factor = np.exp(w)/np.sqrt(2.*np.pi)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            value = np.exp(-.5*(s/x)**2-.125*x**2)
        value[:, 0] = s[:, 0] == 0.
        left, right = value[:, :-1], value[:, 1:]
        trough = np.minimum(left, right)
        crest = np.maximum(left, right)
        inside = (x[:, :-1] < peak) & (peak < x[:, 1:])
        crest = np.where(inside, np.exp(-.5*s), crest)
        weight = factor*length/steps
        low += float((weight*trough).sum())
        high += float((weight*crest).sum())
    if not 0. <= low <= high or low > 1.+TOL:
        raise ArithmeticError("Invalid integrated probability limits")
    return low, min(high, 1.)


def variation(p, q, d, *, point):
    """Bounds on the labelled state. Only the upper passes to arbitrary observables."""
    x, y, d = arguments(p.low, q.low, d)
    if point and (not np.array_equal(x, p.high) or not np.array_equal(y, q.high)):
        raise ValueError("Exact point control requires exact weights")
    a = extremum(x, q.high, d)
    b = extremum(y, p.high, d)
    lower = max(excess(p.high, y).sum(), excess(q.high, x).sum())
    upper = min(1., excess(x, q.high).sum(), excess(y, p.high).sum())
    # K'' ≤ 1 after conditioning on the event gives this affinity floor.
    log_affinity = min(0., logsumexp(.5*(x+y)-d**2/8.))
    # Preserve a numerical allowance near equal laws where subtracting an
    # affinity close to one loses information. This is a comparison control.
    affinity_bound = np.sqrt(-np.expm1(2.*(log_affinity-1.e-13)))
    if point:
        if a.low > b.high+TOL or b.low > a.high+TOL:
            raise ArithmeticError("Forward and reversed exact controls disagree")
        state_low, state_high = min(a.low, b.low), max(a.high, b.high)
    else:
        state_low, state_high = lower, min(a.high, b.high)
    if (not 0. <= lower <= upper+TOL or lower > state_low+TOL
            or not 0. <= state_low <= state_high+TOL or state_low > affinity_bound+TOL):
        raise ArithmeticError("Inconsistent variation controls")
    return dict(label_low=min(lower, upper), label_high=upper, state_low=min(state_low, state_high),
                state_high=min(1., state_high), forward=a.high, reverse=b.high, affinity_floor=np.exp(log_affinity),
                affinity_tv_upper=affinity_bound, arithmetic_width=max(a.width, b.width),
                tiny_forward=a.tiny, tiny_reverse=b.tiny, fallback_forward=a.fallback, fallback_reverse=b.fallback)


def transfer(p, q, d, limit, tv):
    """Bound Q(B) from P(B) ≤ limit under equivalent laws, keeping the dual candidates."""
    a, b, d = arguments(p.low, q.high, d)
    if not 0. <= limit <= 1. or not 0. <= tv <= 1.:
        raise ValueError("Need bounds on a probability and a variation distance")
    if not np.array_equal(np.isfinite(p.high), np.isfinite(q.high)):
        raise ValueError("The two posteriors must have common label support")
    simple = min(1., limit+tv)
    if limit in (0., 1.):
        return dict(limit=limit, additive=simple, best=limit, rule="endpoint", bracketed=False), []
    # Search only proposes multipliers. Reevaluate the objective at every
    # candidate, including any jump from a zero-displacement atom.
    keep = np.isfinite(a) & np.isfinite(b)
    gap = b[keep]-a[keep]
    w, s = np.exp(a[keep]), d[keep]
    atom = s == 0.
    mass, loc = w[~atom], gap[~atom]
    scale = s[~atom]
    flat_mass, flat_loc = w[atom], gap[atom]

    def implied(log_lam):
        with np.errstate(over="ignore"):
            x = ndtr((loc-log_lam)/scale-.5*scale)
        return float(mass@x+flat_mass[flat_loc > log_lam].sum())

    left, right = -32., 32.
    bracketed = implied(left) >= limit >= implied(right)
    for _ in range(28):
        middle = .5*(left+right)
        if implied(middle) > limit:
            left = middle
        else:
            right = middle
    best, rule = simple, "additive"
    details = []
    for name, z in (("unit", 0.), ("left", left), ("right", right)):
        value = extremum(a+z, b, d)
        result = np.exp(z)*limit+value.high
        details.append(dict(proposal=name, log_lambda=z, source_mass=implied(z),
                            excess=value.high, arithmetic_width=value.width,
                            tiny=value.tiny, fallback=value.fallback, objective=result))
        if result < best:
            best, rule = result, name
    return dict(limit=limit, additive=simple, best=best, rule=rule, bracketed=bracketed), details
