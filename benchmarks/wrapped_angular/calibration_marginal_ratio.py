"""Simultaneous paired inversion for importance-weighted probabilities in equal-measure bins."""

import numpy as np

from .calibration_receipts import require

SLOPES = (.02, .04, .08, .12, .16, .20, .26, .32)
PENALTY = float(np.log(2.*22*5*7*len(SLOPES)/.05))
PAIRS = 32768
BLOCKS = 128
SEED = 2482997


def correction(slope):
    """Choose d so that exp(-2λ)(1-exp(-d)) equals the second-order upper remainder."""
    h = (np.expm1(2.*slope)-2.*slope)/4.
    d = -np.log1p(-np.exp(2.*slope)*h)
    require(np.isfinite(d).all() and (d > 0.).all() and (2.*d < slope).all(),
            "Paired bound lacks a monotone inversion")
    return d


def summarize(ratio, conditional, blocks=BLOCKS):
    """Retain additive moments on matched adjacent blocks of probability bins.

    Inputs are two replicates by bins, with probe and threshold axes in conditional.
    For a candidate t, D(t) = constant - 2*t*cross + t**2*square.
    """
    require(ratio.ndim == 2 and ratio.shape[0] == 2 and conditional.shape[:2] == ratio.shape
            and ratio.shape[1] % blocks == 0 and ratio.shape[1] > 0, "Mismatched pairs")
    for values in (ratio, conditional):
        require(np.isfinite(values).all() and values.min() >= 0. and values.max() <= 1.,
                "Invalid bounded probability")
    padded = ratio.reshape(*ratio.shape, *((1,)*(conditional.ndim-2)))
    weighted = padded*conditional
    a = weighted[0]-weighted[1]
    b = padded[0]-padded[1]

    def sums(x):
        return x.reshape(blocks, -1, *x.shape[1:]).sum(axis=1)

    return dict(denominator=sums(ratio.sum(axis=0)), numerator=sums(weighted.sum(axis=0)),
                constant=sums(a*a), cross=sums(a*b), square=sums((ratio[0]-ratio[1])**2))


def totals(parts):
    den, num, a, b, c = (np.asarray(parts[key]) for key in
                         ("denominator", "numerator", "constant", "cross", "square"))
    require(den.ndim == 1 and den.shape == c.shape and num.shape == a.shape == b.shape
            and len(den) == len(num), "Incomplete probability blocks")
    allowed = den.reshape(len(den), *((1,)*(num.ndim-1)))
    right = c.reshape(allowed.shape)
    require(den.min() >= 0. and c.min() >= 0. and np.isfinite(den).all()
            and np.all(c <= den+1.e-10) and np.all((0. <= num) & (num <= allowed+1.e-10))
            and np.all((0. <= a) & (a <= allowed+1.e-10))
            and np.all(b*b <= a*right+1.e-9*(1.+a*right))
            and np.all(np.maximum(np.abs(b), np.abs(right-b)) <= allowed+1.e-10),
            "Impossible paired moments")
    return den.sum(), num.sum(axis=0), a.sum(axis=0), b.sum(axis=0), c.sum()


def limits(parts, penalty=PENALTY):
    """Invert the two signed inequalities for every fixed slope, including end cases."""
    denominator, numerator, a, b, c = totals(parts)
    if denominator == 0.:
        return np.full_like(numerator, np.nan), np.zeros_like(numerator), np.ones_like(numerator)
    estimate = numerator/denominator
    require(np.all((-1.e-12 <= estimate) & (estimate <= 1.+1.e-12)), "Bad probability estimate")
    # The numerator and denominator have different summation orders.
    # Only the displayed centre and initial bracket are clipped for roundoff.
    estimate = np.clip(estimate, 0., 1.)
    slope = np.asarray(SLOPES).reshape(len(SLOPES), *((1,)*estimate.ndim))
    d = correction(slope)

    def excess(t, sign):
        dispersion = (c*t-2.*b)*t+a
        require(np.all(dispersion >= -1.e-9*(1.+denominator)), "Negative paired dispersion")
        return sign*slope*(numerator-denominator*t)-d*np.maximum(dispersion, 0.)-penalty

    shape = (len(SLOPES), *estimate.shape)
    lower, upper = np.zeros(shape), np.ones(shape)
    left = right = np.broadcast_to(estimate, shape)
    for _ in range(64):
        mid = (lower+left)/2.
        outside = excess(mid, 1.) > 0.
        lower = np.where(outside, mid, lower)
        left = np.where(outside, left, mid)
        mid = (upper+right)/2.
        outside = excess(mid, -1.) > 0.
        upper = np.where(outside, mid, upper)
        right = np.where(outside, right, mid)
    lo = lower.max(axis=0)
    hi = upper.min(axis=0)
    require(np.all((0. <= lo) & (lo <= estimate) & (estimate <= hi) & (hi <= 1.))
            and np.max(excess(lo, 1.)) <= 1.e-10 and np.max(excess(hi, -1.)) <= 1.e-10,
            "Inconsistent paired probability endpoints")
    return estimate, lo, hi
