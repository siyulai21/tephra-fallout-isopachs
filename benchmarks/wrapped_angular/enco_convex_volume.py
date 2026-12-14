"""Ehrhard support-plane bounds on the volume of a Gaussian log field.

Condition on exact readings and one label. Never normalize the Gaussian
section by the bounded-reading event before the probit transformation.
See comparisons/wrapped-angular-covariance/enco-convex-volume/design.md.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import erfcx, log_ndtr, ndtri_exp

from .enco_overlap import LOG_TOL, MIN_LOG, TOL

LEFT = 1.e-6
RIGHT = 64.
STEPS = 40
GUARD = 1.e-7
SKIP = -40.
END = 8.
PDF = .5*np.log(2.*np.pi)


def mills(y):
    """Left-tail inverse Mills ratio, including its zero limit at +∞."""
    y = np.asarray(y, float)
    if np.isnan(y).any() or np.isneginf(y).any():
        raise ValueError("Need a finite or positive infinite endpoint")
    negative = y < 0.
    value = np.empty_like(y)
    value[negative] = np.sqrt(2./np.pi)/erfcx(-y[negative]/np.sqrt(2.))
    v = y[~negative]
    value[~negative] = np.exp(-.5*v*v-PDF-log_ndtr(v))
    return value


@dataclass
class Plane:
    """Tangent coordinates and their implied lower bounds on the target probit."""

    value: np.ndarray
    slope: np.ndarray
    score: np.ndarray
    lower: np.ndarray


def plane(t, a, sigma, projection, other, log_budget):
    """Evaluate S(t), S'(t) and N=tS'-S+log_budget with stable endpoint branches."""
    t, a, s, c, b, x = np.broadcast_arrays(*[np.asarray(v, float) for v in
                                            (t, a, sigma, projection, other, log_budget)])
    if not ((s > 0.).all() and (t >= s).all() and ((b == 0.) | (t > s)).all()):
        raise ValueError("Invalid slope or singular endpoint")
    radial = np.sqrt((t-s)*(t+s))
    tail = log_ndtr(a-t)
    ratio = mills(a-t)
    inv = np.divide(b, radial, out=np.zeros_like(t), where=radial > 0.)
    value = .5*t*t+tail-s*c-b*radial
    slope = t-ratio-inv*t
    # Combine the terms from the square root analytically before evaluation.
    score = .5*t*t-t*ratio-tail+s*c-inv*s*s+x
    lower = slope-np.maximum(0., score)/s
    if not all(np.isfinite(v).all() for v in (slope, score, value, lower)):
        raise ArithmeticError("Nonfinite supporting plane")
    discrepancy = np.max(np.abs(t*slope-value+x-score), initial=0.)
    if discrepancy > LOG_TOL:
        raise ArithmeticError("Inconsistent tangent score")
    return Plane(value, slope, score, lower)


def proposed_slopes(a, sigma, projection, other, log_budget):
    """Bisection proposes tangents. Any evaluated tangent gives a lower bound."""
    s = np.asarray(sigma, float)
    first = s+LEFT
    last = np.full_like(first, RIGHT)
    lo, hi = first, last
    # N increases. Expand it without a nearly singular derivative at t=s.
    for _ in range(STEPS):
        t = .5*(lo+hi)
        end = a-t
        score = (.5*t*t-t*mills(end)-log_ndtr(end)+s*projection
                 -other*s*s/np.sqrt((t-s)*(t+s))+log_budget)
        lo, hi = np.where(score > 0., lo, t), np.where(score > 0., t, hi)
    return first, last, lo, hi, np.where(other == 0., s, first)


def support(log_budget, sigma, a, projection, other):
    """Return an unguarded lower probit, plus solver and validity diagnostics."""
    x, s, a, c, b = np.broadcast_arrays(*[np.asarray(v, float) for v in
                                         (log_budget, sigma, a, projection, other)])
    if not (all(np.isfinite(v).all() for v in (x, s, c, b)) and
            np.all((s > 0.) & (s <= 4.+TOL) & (b >= 0.) & (c >= 0.))
            and np.all((a >= SKIP) & ((a <= END) | np.isposinf(a)))):
        raise ValueError("Outside the supported event, loading or shift range")
    proposals = proposed_slopes(a, s, c, b, x)
    attempts = [plane(t, a, s, c, b, x) for t in proposals]
    lifted = np.stack([w.lower for w in attempts])
    if np.any(attempts[2].score > attempts[3].score+LOG_TOL):
        raise ArithmeticError("Reversed bracket monotonicity")
    selected = np.argmax(lifted, axis=0)
    count = np.bincount(selected.ravel(), minlength=len(proposals))
    low = attempts[0].score > 0.
    high = attempts[1].score < 0.
    audit = dict(near_boundary=int(low.sum()), beyond_search=int(high.sum()),
                 final_width=float(np.max(proposals[3]-proposals[2], initial=0.)))
    for n, size in zip(("first", "last", "left", "right", "endpoint"), count, strict=True):
        audit["used_"+n] = int(size)
    result = np.max(lifted, axis=0)
    # Independent solution of the unshifted, unrestricted-event problem.
    exact = (c == 0.) & (b == 0.) & np.isposinf(a)
    minimizer = np.maximum(s, np.sqrt(np.maximum(0., -2.*x)))
    closed = .5*minimizer-x/minimizer
    if np.any(exact & (result > closed+LOG_TOL)):
        raise ArithmeticError("Tangent lower probit exceeds the analytic optimum")
    audit["closed_error"] = float(np.max(np.abs(result[exact]-closed[exact]), initial=0.))
    discrepancy = np.abs(np.exp(log_ndtr(-result[exact]))-np.exp(log_ndtr(-closed[exact])))
    audit["closed_probability_error"] = float(np.max(discrepancy, initial=0.))
    return result, audit


def conditional_cap(z, log_upper, *, points):
    """Conditional ceiling after using the opposite endpoint for event probability."""
    z, upper = np.broadcast_arrays(np.asarray(z, float), np.asarray(log_upper, float))
    if not (np.isfinite(z).all() and np.isfinite(upper).all() and np.all(upper <= 0.)):
        raise ValueError("Need positive target event probabilities")
    if points:
        if np.any(upper != 0.):
            raise ValueError("Unrestricted event probability must equal one")
        return log_ndtr(-z), 0
    ratio = log_ndtr(z)-upper
    if np.any(ratio > 0.):
        raise ArithmeticError("Sublevel probability exceeds event probability")
    # Equality can represent lost resolution. Do not infer a zero upper.
    hit = ratio == 0.
    cap = np.zeros_like(ratio)
    cap[~hit] = np.log(-np.expm1(ratio[~hit]))
    return cap, int(hit.sum())


def bound(log_budget, sigma, log_source, log_target, projection, other, log_mass, *, points):
    """New probability cap only. Unresolved or skipped labels receive one."""
    x, s, src, dst, c, b, weight = np.broadcast_arrays(*[np.asarray(v, float) for v in
        (log_budget, sigma, log_source, log_target, projection, other, log_mass)])
    if not (all(np.isfinite(v).all() for v in (x, s, src, dst, c, b, weight))
            and np.all((src <= 0.) & (dst <= 0.) & (s > 0.) & (weight <= 0.) & (c >= 0.) & (b >= 0.))):
        raise ValueError("Invalid event probabilities or conditional parameters")
    if points and (np.any(src != 0.) or np.any(dst != 0.)):
        raise ValueError("Unexpected bounded readings")
    raw = ndtri_exp(src)
    a = raw if points else np.minimum(END, raw)
    small = weight < SKIP
    low = a < SKIP
    use = ~(small | low)
    z, diagnostics = support(x[use], s[use], a[use], c[use], b[use])
    cap = np.zeros_like(x)
    cap[use], equality = conditional_cap(z-GUARD, dst[use], points=points)
    if not (np.isfinite(cap).all() and np.all(cap <= 0.)):
        raise ArithmeticError("Invalid convex-section limit")
    missed = ~use & (weight < MIN_LOG)
    skipped = float(np.exp(weight[~use & ~missed]).sum())+int(missed.sum())*np.exp(MIN_LOG)
    diagnostics.update(evaluated=int(use.sum()), tiny_mass_labels=int(small.sum()),
                       very_rare_only=int((low & ~small).sum()), skipped_mass=skipped,
                       skipped_tiny=int(missed.sum()),
                       finite_upper_truncated=int(((raw > END) & use).sum()) if not points else 0,
                       equal_fallback=equality, unit_caps=int((cap[use] == 0.).sum()),
                       underflow_caps=int((np.exp(cap[use]) == 0.).sum()))
    return cap, diagnostics
