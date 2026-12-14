"""Deterministic continuous bounds between simultaneous shifted Gaussian experiments."""

from fractions import Fraction
from math import exp, inf, isfinite, log

import numpy as np

from .calibration_receipts import require

NODES = 65
DIRECT = (0, 32, 64)
LOG_RANGE = log(4.)
NU2 = .045
BROAD = 25/NU2
CURVATURE = (25.-25.**2/(131.+NU2/16.))/NU2
TOL = 1.e-8


def node(i):
    require(isinstance(i, int) and 0 <= i < NODES, "Invalid shift node")
    return LOG_RANGE*i/(NODES-1)


def status(lo, hi):
    require(0. <= lo <= hi <= 1., "Empty predictive interval")
    if hi < .025:
        return "high"
    if lo > .975:
        return "low"
    if .025 < lo and hi < .975:
        return "covered"
    return "open"


def ordinates(evidence, probabilities, bound=CURVATURE, length=LOG_RANGE):
    """Return log-convexified evidence, exceedance and complement bounds in that order."""
    z, p = (np.asarray(x, dtype=float) for x in (evidence, probabilities))
    require(z.shape == p.shape and z.ndim == 2 and z.shape[1] == 2 and len(z) >= 3
            and np.isfinite(z).all() and np.all(z[:, 0] <= z[:, 1])
            and np.all((0. <= p) & (p <= 1.)) and np.all(p[:, 0] <= p[:, 1])
            and np.all(p[:, 1] > 0.) and np.all(p[:, 0] < 1.)
            and isfinite(bound) and bound >= 0. and isfinite(length) and length > 0.,
            "Invalid grid ordinates")
    augmented = z+.5*bound*np.linspace(0., length, len(z))[:, None]**2
    with np.errstate(divide="ignore"):
        n = augmented+np.log(p)
        m = augmented+np.log1p(-p[:, ::-1])
    return np.stack([augmented, n, m], axis=1)


def line_pair(values, i):
    """Represent an affine function by its values at the two ends of the cell."""
    require(0 <= i < len(values)-1, "Cell outside the grid")
    # Use exact rational forms of the binary64 ordinates for slopes, crossings and endpoints.
    a, b = map(Fraction, values[i:i+2, 1])
    lower = []
    if i and isfinite(values[i, 0]):
        v = Fraction(values[i, 0])
        lower.append((v, 2*v-Fraction(values[i-1, 1])))
    if i+2 < len(values) and isfinite(values[i+1, 0]):
        v = Fraction(values[i+1, 0])
        lower.append((2*v-Fraction(values[i+2, 1]), v))
    require(all(float(x-a) <= TOL and float(y-b) <= TOL for x, y in lower),
            "Convex extrapolation exceeds secant")
    return (a, b), lower


def difference(first, second):
    return (first[0]-second[0], first[1]-second[1])


def peak(lines):
    """Maximal value of the pointwise minimum of at most two affine functions."""
    if not lines:
        return inf
    require(len(lines) <= 2, "Unexpected number of lines")
    best = max(min(a for a, _ in lines), min(b for _, b in lines))
    if len(lines) == 2:
        a, b = lines[0]
        x, y = difference(lines[0], lines[1])
        if x*y < 0:
            best = max(best, a+(b-a)*x/(x-y))
    return float(best)


def cap(log_probability):
    return exp(min(0., log_probability))


def interval(n, z):
    a, below = n
    b, floor = z
    lo = -peak([difference(b, line) for line in below])
    hi = peak([difference(a, line) for line in floor])
    require(lo <= TOL and lo <= hi+TOL, "Impossible log probability")
    return cap(lo), cap(hi)


def logsum_minimum(a, b):
    """Minimum log(exp(first line)+exp(second line)) over their common cell."""
    def point(t):
        return float(np.logaddexp(float(a[0]+(a[1]-a[0])*t), float(b[0]+(b[1]-b[0])*t)))

    values = [point(0), point(1)]
    p, q = a[1]-a[0], b[1]-b[0]
    if p*q < 0:
        # Interior stationary point satisfies exp(a-b) = -q/p.
        ratio = -q/p
        log_ratio = log(ratio.numerator)-log(ratio.denominator)
        t = (Fraction(log_ratio)-(a[0]-b[0]))/(p-q)
        if 0 < t < 1:
            values.append(point(t))
    return min(values)


def cell(grid, i):
    """Check pointwise consistency and intersect cell-wide probability ranges."""
    z, n, m = [line_pair(grid[:, j], i) for j in range(3)]
    main = interval(n, z)
    other = interval(m, z)
    # The sum of the two lower probabilities before any clipping is convex.
    for j in (0, 1):
        limits = [max((float(v[j]-z[0][j]) for v in lows), default=-inf) for _, lows in (n, m)]
        require(np.logaddexp(*limits) <= TOL, "Exceedance and complement lower bounds incompatible")
    # Sum of upper probabilities, before clipping at one, minimizes over the
    # same denominator lines for both events. A clipped term alone suffices.
    for line in z[1]:
        lowest = logsum_minimum(difference(n[0], line), difference(m[0], line))
        require(lowest >= -TOL, "Exceedance and complement upper bounds incompatible")
    lo, hi = max(main[0], 1.-other[1]), min(main[1], 1.-other[0])
    require(lo <= hi, "Empty continuous interval")
    left, right = max(0., lo-TOL), min(1., hi+TOL)
    counts = len(z[1]), len(n[1]), len(m[1])
    implication = status(left, right)
    return dict(lower=left, upper=right, status=implication if min(counts) else "open",
                implication=implication, z_terms=counts[0], n_terms=counts[1], m_terms=counts[2],
                event_low=main[0], event_high=main[1], complement_low=other[0], complement_high=other[1])


def continuous(evidence, probabilities, bound=CURVATURE):
    if np.isneginf(np.asarray(evidence)[:, 0]).any():
        cells = [dict(first=i, last=i+1, lower=0., upper=1., status="open", implication="open",
                      z_terms=0, n_terms=0, m_terms=0, event_low=0., event_high=1.,
                      complement_low=0., complement_high=1.) for i in range(NODES-1)]
        return dict(lower=0., upper=1., status="open", implication="open",
                    missing=len(cells), reason="evidence"), cells
    grid = ordinates(evidence, probabilities, bound)
    require(len(grid) == NODES, "Incomplete grid")
    cells = [dict(first=i, last=i+1, **cell(grid, i)) for i in range(NODES-1)]
    lo = min(r["lower"] for r in cells)
    hi = max(r["upper"] for r in cells)
    missing = sum(not min(r["z_terms"], r["n_terms"], r["m_terms"]) for r in cells)
    implication = status(lo, hi)
    return dict(lower=lo, upper=hi, status="open" if missing else implication,
                implication=implication, missing=missing, reason="numerator" if missing else ""), cells
