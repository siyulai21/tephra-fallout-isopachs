"""Gaussian probability floors for sums of positive volumes on disjoint cells.

Each candidate uses a fixed simplex weight before the spatial field is drawn.
The projection search only suggests weights. Final floors always use the
combined Gaussian row, including cancellation and coefficient uncertainty.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, logsumexp, xlogy

from .enco_moments import log_gaussian_tail

TOL = 1.e-8


@dataclass(frozen=True)
class Cells:
    """Mean floors and whitened slope centres, plus absolute basis radii.

    A contraction on coefficient space maps each unknown row in ±radius
    to an additive perturbation of centre. The same contraction acts on
    every cell of a label. Different labels may use different contractions.
    """

    mean: np.ndarray
    centre: np.ndarray
    radius: np.ndarray

    def __post_init__(self):
        m, u, d = self.mean, self.centre, self.radius
        if (m.ndim != 2 or u.ndim != 3 or not all(u.shape) or u.shape[:2] != m.shape
                or u.shape != d.shape or not all(np.isfinite(x).all() for x in (m, u, d))
                or (d < 0.).any() or any(x.dtype != np.float64 for x in (m, u, d))):
            raise ValueError("Expected nonempty, finite double-precision cell enclosures")


@dataclass
class Floor:
    log_probability: np.ndarray
    mean: np.ndarray
    sd_low: np.ndarray
    sd_high: np.ndarray
    method: np.ndarray
    checks: np.ndarray


def simplex(score):
    """Shift before exponentiation. The resulting weights define the witness."""
    score = np.asarray(score, dtype=float)
    if score.ndim != 2 or not np.isfinite(score).all() or not all(score.shape):
        raise ValueError("Need finite scores for every cell")
    p = np.exp(score-score.max(axis=1, keepdims=True))
    return p/p.sum(axis=1, keepdims=True)


def normalized(row):
    norm = np.linalg.norm(row, axis=1, keepdims=True)
    return np.divide(row, norm, where=norm > 0., out=np.zeros_like(row))


def combine(cells, weights):
    """Use the actual entropy after any underflow, with zero times log zero = 0."""
    if (weights.shape != cells.mean.shape or not np.isfinite(weights).all()
            or (weights < 0.).any() or not np.allclose(weights.sum(axis=1), 1., atol=1.e-12, rtol=0.)):
        raise ValueError("Expected simplex weights")
    a = (weights*cells.mean-xlogy(weights, weights)).sum(axis=1)
    centre = (weights[:, None, :] @ cells.centre)[:, 0]
    width = np.linalg.norm((weights[:, None, :] @ cells.radius)[:, 0], axis=1)
    sd = np.linalg.norm(centre, axis=1)
    return a, centre, np.maximum(0., sd-width), sd+width


def search(mean, slope, log_threshold, decreasing):
    """Keep one feasible-score candidate, or the right endpoint when unbracketed.

    In the increasing-tail case, the sublevel set of logsumexp is convex
    and contains zero, even for mixed projection signs. In the other case
    every slope is nonpositive. Never use the search score as the final tail.
    """
    if (slope.shape != mean.shape or decreasing.shape != (len(mean),)
            or decreasing.dtype != np.bool_ or not np.isfinite(log_threshold)
            or (slope[decreasing] > 0.).any()
            or not np.array_equal(decreasing, logsumexp(mean, axis=1) > log_threshold)):
        raise ValueError("Incompatible score search")
    lo = np.zeros(len(mean))
    hi = np.full(len(mean), 16.)

    def slack(z):
        return logsumexp(mean+z[:, None]*slope, axis=1)-log_threshold

    bracket = (slack(hi) > 0.) != decreasing
    for _ in range(16):
        mid = .5*(lo+hi)
        advance = (slack(mid) > 0.) == decreasing
        lo, hi = np.where(advance, mid, lo), np.where(advance, hi, mid)
    z = np.where(bracket, np.where(decreasing, lo, hi), 16.)
    w = simplex(mean+z[:, None]*slope)
    return w, slack(z), log_ndtr(np.where(decreasing, z, -z))


def floors(cells, thresholds):
    """Evaluate the entire finite family at every threshold for each label."""
    t = np.asarray(thresholds, dtype=float)
    if (t.ndim != 1 or not len(t) or not np.isfinite(t).all()
            or (t <= 0.).any() or (np.diff(t) <= 0.).any()):
        raise ValueError("Use increasing positive finite volume thresholds")
    y = np.log(t)
    m = cells.mean
    n = len(m)
    index = np.arange(n)
    sd = np.linalg.norm(cells.centre, axis=-1)
    radius = np.linalg.norm(cells.radius, axis=-1)
    low, high = np.maximum(0., sd-radius), sd+radius
    best = Floor(*(np.empty((n, len(y))) for _ in range(4)),
                 np.empty((n, len(y)), dtype="U32"), np.zeros(n, dtype=int))
    singles = []
    for j, threshold in enumerate(y):
        individual = log_gaussian_tail(m-threshold, low, high)
        chosen = individual.argmax(axis=1)
        singles.append(chosen)
        ix = (index, chosen)
        best.log_probability[:, j] = individual[ix]
        best.mean[:, j] = m[ix]
        best.sd_low[:, j] = low[ix]
        best.sd_high[:, j] = high[ix]
        best.method[:, j] = np.char.add("cell-", chosen.astype(str))

    def add(name, w, j=None, slack=None, certificate=None):
        a, row, lo, hi = combine(cells, w)
        values = log_gaussian_tail(a[:, None]-y, lo[:, None], hi[:, None])
        if j is not None:
            valid = slack > TOL
            best.checks[valid] += 1
            if np.any(valid & (values[:, j]+TOL < certificate)):
                raise ArithmeticError("Combined-row floor below a feasible projection certificate")
        take = values > best.log_probability
        best.log_probability[take] = values[take]
        best.method[take] = name
        for target, src in ((best.mean, a), (best.sd_low, lo), (best.sd_high, hi)):
            np.copyto(target, src[:, None], where=take)
        return row

    initial = add("median", simplex(m))
    for j, threshold in enumerate(y):
        positive = logsumexp(m, axis=1) > threshold
        starts = [("median", initial), ("cell", cells.centre[index, singles[j]])]
        for source, row in starts:
            for step in (1, 2):
                projection = (cells.centre @ normalized(row)[:, :, None])[:, :, 0]-radius
                slope = np.where(positive[:, None], -high, projection)
                w, slack, certificate = search(m, slope, threshold, positive)
                row = add(f"t{j}-{source}-{step}", w, j, slack, certificate)
                # For the positive case the slope ignores the direction.
                # Mixed batches reuse that candidate without changing it.
                if positive.all():
                    break
            if positive.all():
                break
    values = best.log_probability
    if (np.isnan(values).any() or (values > 0.).any() or (values[:, 1:] > values[:, :-1]+TOL).any()
            or (best.sd_high < best.sd_low).any()):
        raise ArithmeticError("Invalid probability result")
    return best
