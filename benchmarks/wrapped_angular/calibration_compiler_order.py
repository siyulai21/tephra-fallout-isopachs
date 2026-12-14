"""Response-based partition audit. Reconstruct the published mathematical rule independently."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from math import asin, cos, exp, log10, radians, sin, sqrt

import numpy as np

from .calibration_compiler_source import check

TOLERANCES = (1e-12, 1e-9)
SMALL, LARGE = TOLERANCES
PERCENT = np.arange(5, 100, 5)
RADIUS = 6371.
SCALE = 75.
FLOOR = .1


def sizes(n):
    k = n * PERCENT // 100
    literal = np.array([int(p * .01 * n) for p in PERCENT])
    check(np.array_equal(k, literal) and len(set(k)) == 19 and 0 < min(k) and max(k) < n,
          "Unexpected training cutoffs")
    return k


def cartesian(lat, lon):
    """Central angle via the norm of the cross product and the scalar product."""
    theta, phi = np.radians(lat), np.radians(lon)
    points = np.column_stack((np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), np.sin(theta)))
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    y = np.linalg.norm(np.cross(points[:, None, :], points[None, :, :]), axis=2)
    x = (points[:, None, :] * points[None, :, :]).sum(axis=-1)
    return RADIUS * np.arctan2(y, x)


def haversine(lat, lon):
    """Independent scalar formula in kilometres."""
    n = len(lat)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            a = sin(radians(lat[j] - lat[i])/2)**2
            a += cos(radians(lat[i])) * cos(radians(lat[j])) * sin(radians(lon[j]-lon[i])/2)**2
            out[i, j] = out[j, i] = 2 * RADIUS * asin(sqrt(a))
    return out


def affinity(d, y=None):
    """Cartesian method. Do not write to the input readings."""
    square = (d / SCALE)**2
    if y is not None:
        logs = np.log10(np.maximum(FLOOR, y))
        square += (logs[:, None] - logs[None, :])**2
    return np.exp(-.5 * square)


def replace_row(base, d, readings, i, value):
    """Only pairs touching the perturbed station change."""
    a = base.copy()
    y = readings.copy()
    y[i] = value
    diff = np.log10(np.maximum(FLOOR, y)) - np.log10(max(FLOOR, value))
    edge = np.exp(-.5 * ((d[i] / SCALE)**2 + diff**2))
    a[i, :] = edge
    a[:, i] = edge
    return a


def verify_edge(d, y, a, only=None):
    """Check scalar Haversine and direct positive log ratios in both orientations."""
    n = len(d)
    gap = 0.
    pairs = (product(range(n), repeat=2) if only is None else
             (edge for j in range(n) for edge in ((only, j), (j, only))))
    for i, j in pairs:
        term = 0. if y is None else log10(max(FLOOR, y[i]) / max(FLOOR, y[j]))
        gap = max(gap, abs(a[i, j] - exp(-.5 * ((d[i, j] / SCALE)**2 + term**2))))
    check(0 <= gap <= SMALL, "Scalar affinity disagreement")
    return gap


def scores(a):
    """Initial row maxima. The sentinel must exceed every valid off-diagonal entry."""
    n = len(a)
    check(a.shape == (n, n) and n >= 2 and np.isfinite(a).all() and (a >= 0).all() and
          np.array_equal(a, a.T) and np.all(np.diag(a) == 1.), "Symmetric affinity")
    m = np.max(a, axis=1, where=~np.eye(n, dtype=bool), initial=-1.)
    check(m.max() < 1. - LARGE, "Unit sentinel can tie")
    return m


@dataclass(frozen=True)
class Bands:
    lo: np.ndarray
    hi: np.ndarray

    def state(self, k):
        """1 indicates forced training, -1 forced validation, 0 unresolved."""
        cuts = np.atleast_1d(k)[:, None]
        train, hold = self.hi <= cuts, self.lo > cuts
        check(np.all(train.sum(1) <= cuts[:, 0]) and np.all(hold.sum(1) <= len(self.lo) - cuts[:, 0])
              and not np.any(train & hold), "Cutoff counts")
        return train.astype(np.int8) - hold.astype(np.int8)


def bands(m, epsilon):
    ordered = np.sort(m)
    # Widen the subtracted and added endpoints by one representable value.
    lo = 1 + np.searchsorted(ordered, np.nextafter(m - 2*epsilon, -np.inf), side="left")
    hi = np.searchsorted(ordered, np.nextafter(m + 2*epsilon, np.inf), side="right")
    check(np.all((1 <= lo) & (lo <= hi) & (hi <= len(m))), "Invalid ranks")
    return Bands(lo, hi)


def ranges(m):
    narrow, wide = (bands(m, e) for e in TOLERANCES)
    check(np.all((narrow.lo >= wide.lo) & (narrow.hi <= wide.hi)), "Bands not nested")
    return narrow, wide


def distance_bounds(x, y, cuts):
    """Return directed changes and a protected interval for symmetric difference size."""
    n = x.shape[1]
    out = ((x == 1) & (y == -1)).sum(1)
    add = ((x == -1) & (y == 1)).sum(1)
    common_train = ((x == 1) & (y == 1)).sum(1)
    common_test = ((x == -1) & (y == -1)).sum(1)
    lower = 2 * np.maximum(out, add)
    upper = 2 * np.minimum(cuts - common_train, n - cuts - common_test)
    check(np.all((0 <= lower) & (lower <= upper) & (upper <= n)), "Empty difference bounds")
    return np.column_stack((out, add, lower, upper))


def greedy(a, order, *, sentinel):
    """Literal unit sentinel or strict deletion of assigned indices until n−1 removals."""
    n = len(order)
    matrix = a[np.ix_(order, order)]
    live = ~np.eye(n, dtype=bool)
    removed = []
    values = []
    for _ in range(n - 1):
        best = np.amax(matrix, axis=1, where=live, initial=-1.)
        best[best < 0.] = 1. if sentinel else np.inf
        j = int(np.argmin(best))
        removed.append(order[j])
        values.append(best[j])
        live[j, :] = False
        live[:, j] = False
    return np.asarray(removed), np.asarray(values)


def certify(a, order, ranks):
    direct, x = greedy(a, order, sentinel=True)
    explicit, y = greedy(a, order, sentinel=False)
    check(np.array_equal(direct, explicit) and np.array_equal(x, y) and
          len(set(direct)) == len(a) - 1, "Sentinel compared with active set")
    rank = np.full(len(a), len(a))
    rank[direct] = np.arange(1, len(a))
    for span in ranks:
        check(np.all((rank >= span.lo) & (rank <= span.hi)), "Greedy order outside ranges")


def manufactured():
    # When a mutual nearest pair ties, the next maximum can fall, even to a value
    # smaller than both previously attained scores. The original ranks remain valid.
    a = np.full((5, 5), .1)
    np.fill_diagonal(a, 1.)
    a[0, 1] = a[1, 0] = .3
    a[2, 3] = a[3, 2] = .8
    a[3, 4] = a[4, 3] = .9
    r = ranges(scores(a))
    for perm in permutations(range(5)):
        certify(a, np.array(perm), r)
    check(greedy(a, np.arange(5), sentinel=True)[1][:2].tolist() == [.3, .1]
          and r[1].state(1).tolist() == [[0, 0, -1, -1, -1]], "Changing tie score")
    # Duplicate sites can leave a score of 1. A previously removed low index
    # then wins the unit-sentinel tie over the remaining duplicates.
    d = cartesian(np.zeros(5), np.array([4., 0., 0., 1., 1.1]))
    duplicate = affinity(d, np.ones(5))
    direct = greedy(duplicate, np.arange(5), sentinel=True)[0]
    explicit = greedy(duplicate, np.arange(5), sentinel=False)[0]
    check(len(set(direct)) < 4 and len(set(explicit)) == 4, "Duplicate demonstration")
    try:
        scores(duplicate)
    except ValueError as exc:
        check(str(exc) == "Unit sentinel can tie", "Unexpected duplicate rejection")
    else:
        raise ArithmeticError("Accepted unit tie")

    # The first station stays in validation. Doubling its value moves a different
    # station from training to validation under every order of ties.
    km = np.array([0., .5, 1., 5.])
    dist = cartesian(np.zeros(4), np.degrees(km/RADIUS))
    y = np.array([1., 1., 2., 1.])
    changed = np.array([2., 1., 2., 1.])
    orig = affinity(dist, y)
    trial = replace_row(orig, dist, y, 0, 2.)
    check(np.array_equal(trial, affinity(dist, changed)), "Replacement edge mismatch")
    check(np.array_equal(affinity(dist, np.zeros(4)), affinity(dist, np.full(4, FLOOR))),
          "Floor discrepancy")
    masks = [ranges(scores(b))[1].state(2)[0].tolist() for b in (orig, trial)]
    check(masks == [[-1, -1, 1, 1], [-1, 1, -1, 1]], "Response selection witness")

    def errors(values):
        mixed = values[[0, 1, 3]]
        center = mixed.mean()
        sd = mixed.std(ddof=1)
        absolute = max(.03, sd if sd > 0 else .3 * center)
        return [center, absolute, absolute / center]

    pair = [errors(values) for values in (y, changed)]
    check(np.allclose(pair, [[1., .3, .3], [4/3, 1/sqrt(3), sqrt(3)/4]],
                      atol=1.e-14, rtol=0.), "Mixed-cluster error example")
    return dict(permutations=120, duplicate_sentinel=direct.tolist(),
                duplicate_active=explicit.tolist(), states=masks, moments=pair)
