"""Simultaneous bounds on log evidence and held-out bed probabilities at fixed shifts."""

from dataclasses import dataclass
from math import exp, expm1, log, log1p

import numpy as np
from scipy.optimize import brentq

from .calibration_component_interpolation import DIRECT, NODES, TOL
from .calibration_marginal_ratio import correction, summarize, totals
from .calibration_receipts import require

SLOPES = (.01, .02, .04, .06, .08, .12, .16, .20, .26, .32)
PROBES = 21
PAIRS = (2**15, 2**16)
BLOCK = 4096
FAMILY = (NODES+len(DIRECT))*(PROBES+1)
LOG_COST = log(2*FAMILY*len(SLOPES)/.05)
ETA = 5.e-10
KEYS = ("denominator", "numerator", "constant", "cross", "square")


def aggregate(ratios, values, block=BLOCK):
    """Block moments. First column estimates mean weight, remaining columns are ratios."""
    require(0 < block and ratios.ndim == 2 and ratios.shape[0] == 2 and ratios.shape[1] % block == 0
            and values.ndim == 3 and values.shape[:2] == ratios.shape, "Bad matched pairs")
    blocks = ratios.shape[1]//block
    # Use the same contiguous one-column reductions in numerator and denominator.
    # A row-major matrix sum can spuriously exceed the common weight on a unit
    # probability by more than the absolute moment tolerance in 4096-bin blocks.
    columns = [summarize(np.ones_like(ratios), ratios, blocks=blocks)]
    for j in range(values.shape[-1]):
        conditional = np.ascontiguousarray(values[:, :, j])
        columns.append(summarize(ratios, conditional, blocks=blocks))
    return np.stack([np.column_stack([c[key] for c in columns]) for key in KEYS])


def checked(parts):
    require(parts.ndim == 3 and parts.shape[0] == len(KEYS) and parts.shape[2] >= 2
            and np.isfinite(parts).all(), "Bad aggregate shape")
    # In the mixed table, column zero has constant denominator 1 per draw.
    for columns in (slice(0, 1), slice(1, None)):
        block = dict(zip(KEYS, parts[:, :, columns], strict=True))
        for key in ("denominator", "square"):
            a = block[key]
            require(np.all(a == a[:, :1]), "Changed common denominator")
            block[key] = a[:, 0]
        totals(block)
    den, num, a, b, c = parts
    require(np.all(den[:, 0] > 0.) and np.all(den[:, 0] == den[0, 0]) and np.all(c[:, 0] == 0.)
            and np.all(b[:, 0] == 0.) and np.max(np.abs(a[:, 0]-c[:, 1])) < TOL
            and np.max(np.abs(num[:, 0]-den[:, 1])) < TOL, "Missing shared-weight checks")
    return parts.sum(axis=1)


def scalar_bounds(den, num, a, b, c):
    """Use a scalar root of the maximum charged violation over the ten slopes."""
    if den == 0.:
        return 0., 1.
    centre = min(1., max(0., num/den))
    prices = [-log1p(-exp(2*x)*(expm1(2*x)-2*x)/4.) for x in SLOPES]
    ends = []
    for direction, endpoint in ((-1., 0.), (1., 1.)):
        def violation(t):
            squared = max(0., a-2.*t*b+t*t*c)
            return max(direction*x*(den*t-num)-LOG_COST-d*squared
                       for x, d in zip(SLOPES, prices, strict=True))

        if violation(endpoint) <= 0.:
            ends.append(endpoint)
        else:
            ends.append(brentq(violation, min(endpoint, centre), max(endpoint, centre), xtol=1.e-14))
    return ends


@dataclass
class Interval:
    estimate: np.ndarray
    low: np.ndarray
    high: np.ndarray
    error: float


def invert(parts):
    """The main inversion retains the two outward sides of 64 bisections."""
    den, num, a, b, c = checked(parts)
    ratio = np.divide(num, den, out=np.full_like(num, .5), where=den > 0.)
    require(np.all((-1.e-12 <= ratio) & (ratio <= 1.+1.e-12)), "Nonphysical ratio")
    ratio = np.clip(ratio, 0., 1.)
    lam = np.array(SLOPES)[:, None]
    d = correction(lam)
    ends = []
    for direction in (-1., 1.):
        inside = np.broadcast_to(ratio, (len(SLOPES), len(ratio)))
        outside = np.full_like(inside, 0. if direction < 0. else 1.)
        for _ in range(64):
            t = .5*(inside+outside)
            squared = a+t*(c*t-2.*b)
            require(np.all(squared >= -1.e-10*(1.+den)), "Negative sum of squares")
            yes = direction*lam*(t*den-num) <= LOG_COST+d*np.maximum(0., squared)
            inside, outside = np.where(yes, t, inside), np.where(yes, outside, t)
        ends.append((np.max if direction < 0. else np.min)(outside, axis=0))
    low, high = ends
    alternate = np.asarray([scalar_bounds(*v) for v in zip(den, num, a, b, c, strict=True)]).T
    error = float(np.max(np.abs(alternate-np.asarray(ends))))
    require(error <= 1.e-10 and np.all((0. <= low) & (low <= ratio) & (ratio <= high) & (high <= 1.)),
            "Simultaneous bounds disagree")
    ratio[den == 0.] = np.nan
    return Interval(ratio, low, high, error)


def adjusted(parts, log_normalizer):
    raw = invert(parts)
    require(np.isfinite(log_normalizer), "Invalid normalizing constant")
    floor = raw.low[0]-ETA
    allowance = 2.*ETA/floor if floor > 0. else 1.
    probabilities = np.column_stack([np.maximum(0., raw.low[1:]-allowance-TOL),
                                     np.minimum(1., raw.high[1:]+allowance+TOL)])
    z = np.array([log_normalizer+log(floor)-TOL if floor > 0. else -np.inf,
                  log_normalizer+log(min(1., raw.high[0]+ETA))+TOL])
    require(np.all(probabilities[:, 0] <= probabilities[:, 1]) and z[0] <= z[1],
            "Empty decision interval")
    return raw, z, probabilities, allowance
