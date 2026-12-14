"""Deterministic variation lower limits on the original joint-evidence interval event."""

import numpy as np
from scipy.special import logsumexp

from .calibration_occupancy_match import SHAPE_COUNT, VARIANTS, coarse_labels
from .calibration_receipts import require

TOL = 1.e-10
LEVELS = ("transport", "transport-power")
SCALES = 4
SIZE = SCALES*SHAPE_COUNT*2


def labels(group, shape):
    """Alternating powers within each original transport index, after isotropic collapse."""
    group, shape = np.asarray(group, dtype=int), np.asarray(shape, dtype=int)
    regional, transport = coarse_labels(group, shape)
    return 2*transport+(regional//SHAPE_COUNT) % 2


def packet_law(arrays, weights):
    """Sum all occurrences using the packet's mixture weights, regardless of covariance ambiguity."""
    weights = np.asarray(weights)
    require(weights.shape == arrays["positive"].shape and np.isfinite(weights).all()
            and np.all(weights >= 0.) and abs(weights.sum()-1.) <= TOL, "Invalid packet weights")
    np.testing.assert_array_equal(weights > 0., arrays["positive"])
    design = arrays["design"][arrays["packet"]].astype(int)
    # The two coarser labels are constant across all 16 covariance alternatives.
    index = labels(design*VARIANTS, arrays["shape"])
    require(index.min() >= 0 and index.max() < SIZE, "Unexpected packet label")
    totals = np.bincount(index, weights=weights, minlength=SIZE)
    return totals/weights.sum()


def upper_totals(log_mass, strata, depth):
    """Stratum-by-label envelope sums in log units, scaled by the common total."""
    count = SCALES*4*VARIANTS*SHAPE_COUNT
    require(log_mass.shape == strata.shape == (count,) and strata.min() >= 0 and strata.max() < depth,
            "Bad variation membership")
    normalizer = logsumexp(log_mass)
    require(np.isfinite(normalizer), "No envelope mass")
    index = labels(*divmod(np.arange(count), SHAPE_COUNT))
    require(np.unique(index).size == 6960, "Unexpected label grid")
    out = np.full((depth, SIZE), -np.inf)
    np.logaddexp.at(out, (strata, index), log_mass-normalizer)
    return out


def aggregate(logs, weights, level):
    require(level in LEVELS and logs.shape[1] == len(weights), "Invalid resolution")
    if level == LEVELS[0]:
        return np.logaddexp(logs[:, ::2], logs[:, 1::2]), weights.reshape(-1, 2).sum(axis=1)
    return logs, weights


def subsets(values):
    """Log sums over all subsets of the first axis in unsigned integer mask order."""
    n = len(values)
    result = np.full((1 << n, *values.shape[1:]), -np.inf)
    for i, row in enumerate(values):
        k = 1 << i
        result[k:2*k] = np.logaddexp(result[:k], row)
    return result


def witness(lower, upper, logs, weights, mask):
    """Recheck the optimizing set directly using evidence outside it and packet mass inside."""
    subset = ((mask >> np.arange(len(lower))) & 1).astype(bool)
    a, b = logsumexp(lower[subset]), logsumexp(upper[~subset])
    t = np.logaddexp(a, b)
    if np.isneginf(t):
        return 0., 0., 0.
    projected = logsumexp(logs[subset], axis=0)
    # Labels of zero packet mass may always be included.
    positive = weights > 0.
    outside = np.zeros_like(positive)
    outside[positive] = np.log(weights[positive])+t > projected[positive]
    excluded = logsumexp(projected[outside])
    # Subtract only when the result is positive. This avoids overflow if T is tiny.
    exact_lower = float(np.exp(a-t)*(-np.expm1(excluded-a))) if excluded < a else 0.
    packet = float(weights[~outside].sum())
    return max(0., exact_lower-packet), exact_lower, packet


def optimize(lower, upper, logs, weights, *, exact=False):
    """Enumerate all stratum subsets and optimize over all label events for each."""
    n = len(lower)
    require(lower.shape == upper.shape == (n,) and n <= 10 and logs.shape == (n, len(weights))
            and np.isfinite(weights).all() and np.all(weights >= 0.) and abs(weights.sum()-1.) <= TOL,
            "Unexpected evidence array")
    for value in (lower, upper, logs):
        require(np.all(np.isfinite(value) | np.isneginf(value)), "Bad log probability")
    require(np.all(lower <= upper+TOL) and np.all(upper <= logsumexp(logs, axis=1)+TOL),
            "Invalid stratum bounds")
    lo, hi = subsets(lower), subsets(upper)[::-1]
    total = np.logaddexp(lo, hi)
    valid = np.isfinite(lo)
    scores = np.zeros(1 << n)
    scores[valid] = np.exp(lo[valid]-total[valid])
    # Unoccupied labels cost zero whatever their envelope. Chunking keeps replay small.
    occupied = np.flatnonzero(weights > 0.)
    for start in range(0, len(occupied), 256):
        ids = occupied[start:start+256]
        joined = subsets(logs[:, ids])
        clipped = np.minimum(np.log(weights[ids]), joined[valid]-total[valid, None])
        scores[valid] -= np.exp(clipped).sum(axis=1)
    np.maximum(scores, 0., out=scores)
    best = int(np.argmax(scores))
    direct, p, q = witness(lower, upper, logs, weights, best)
    require(np.isfinite(scores).all() and np.all(scores <= 1.+TOL) and abs(scores[best]-direct) <= TOL,
            "Direct label-event check failed")
    known = None
    if exact:
        np.testing.assert_allclose(lower, upper, atol=TOL, rtol=0.)
        np.testing.assert_allclose(logsumexp(logs, axis=1), upper, atol=TOL, rtol=0.)
        distribution = np.exp(logsumexp(logs, axis=0)-logsumexp(logs))
        known = float(.5*np.abs(distribution-weights).sum())
        require(abs(known-scores[best]) <= TOL and abs(known-scores[-1]) <= TOL,
                "Point label TV differs from deterministic maximum")
    return dict(occupied=len(occupied), lower=float(scores[best]), all_strata=float(scores[-1]),
                mask=best, witness_lower=p, witness_packet=q, direct=direct, exact_point_tv=known,
                vacuous_masks=int(np.isneginf(total).sum()))


def compare(lower, upper, logs, weights, support, bounded):
    """The two deterministic limits and the support limit share one uncertainty event."""
    rows = {level: optimize(lower, upper, *aggregate(logs, weights, level), exact=not bounded)
            for level in LEVELS}
    previous = support
    for result in rows.values():
        value = result["lower"]
        require(value+TOL >= previous and 0. <= value <= 1.+TOL, "Non-nested TV bound")
        for column, threshold in (("vs_20ppm", 2.e-5), ("vs_tail", .025)):
            # A simulation lower limit below a comparison level cannot decide the other direction.
            result[column] = "above" if value > threshold else ("open" if bounded else "at-or-below")
        previous = value
    return rows
