"""Can the distances in Kandlbauer et al. (2013), Table 1, share an origin?"""

from itertools import product
from math import ceil, floor, sqrt

import numpy as np
from pyproj import Geod

from .tambora_archive import GEOD, VENT
from .tambora_marine import SITES

# East longitude, signed latitude, whole km. Two pairs share site cells.
LAND = {
    "TB141/142": (117.67, -8.42, 43),
    "TB-080": (117.67, -8.19, 44),
    "TB-093": (117.58, -8.15, 47),
    "TB-108": (117.42, -8.13, 65),
    "TB-144/145": (117.16, -8.37, 93),  # space in 117. 16
}
SEA = {"G6.5": 120, "T84-37": 190, "T84-42": 340, "T84-27": 422}
TABLE = LAND | {k: (float(SITES[k][0]), -float(SITES[k][1]), d) for k, d in SEA.items()}
SPHERE = Geod(a=6371000, f=0)
QUAD = np.array(list(product((-1, 1), repeat=2)))
PAD = 1e-6  # km, numerical guard
B = "TB-080"


def distance(geod, origins, sites):
    """All pairs, in km. Each row is longitude then latitude in degrees."""
    args = np.broadcast_arrays(*(origins.T[:, :, None]), *(sites.T[:, None, :]))
    return geod.inv(*(a.copy() for a in args))[2] * 0.001


def constraints(keys, mode):
    """Return a conservative excess function and a test on the actual rectangles."""
    lon, lat, d = np.array([TABLE[k] for k in keys]).T
    geod = SPHERE if mode == "sphere" else GEOD
    mid = np.column_stack((lon, lat))
    # Tile a tenth-degree longitude bin with ten hundredth-degree squares.
    n = np.array([10 if k in ("T84-42", "T84-27") else 1 for k in keys])
    h = {"fixed": 0., "double": 0.01}.get(mode, 0.005)
    widths = h * np.column_stack((n, np.ones_like(n)))
    if mode == "trunc":
        mid += widths * (1, -1)
    centres = np.repeat(mid, n, axis=0)
    centres[:, 0] += h * np.concatenate([2 * np.arange(m) + 1 - m for m in n])
    radius = 112 * sqrt(2) * h
    delta = np.full(len(keys), 1. if mode in ("wide", "double") else 0.5)
    if mode in ("short", "long"):
        lo, hi = (0, 34) if mode == "short" else (38.5, 96)
        i = list(keys).index(B)
        d[i], delta[i] = (lo + hi) / 2, (hi - lo) / 2
    targets = np.repeat(d, n)
    first = np.cumsum(n) - n

    def excess(points):
        err = np.abs(distance(geod, points, centres) - targets)
        return np.max(np.minimum.reduceat(err, first, axis=1) - delta - radius, axis=1)

    def witness(point):
        # A line segment inside each rectangle. The image under distance is
        # continuous, so bracketing the allowed interval suffices.
        corners = mid[:, None, :] + 0.99 * widths[:, None, :] * QUAD
        values = distance(geod, point[None, :], corners.reshape(-1, 2)).reshape(-1, 4)
        return np.min(delta - np.maximum(d - values.max(axis=1), values.min(axis=1) - d))

    return geod, excess, witness


def bound(geod, excess, local):
    """Bracket the minimum relaxed excess by subdividing closed squares."""
    vent = np.array([VENT])
    points = vent
    half = 0.05 if local else 4.
    best = excess(vent)[0]
    origin = vent[0]
    for _ in range(25):
        radius = 112 * sqrt(2) * half
        if local:
            r = distance(geod, points, vent)[:, 0]
            keep = r <= 5 + radius + PAD
            points, r = points[keep], r[keep]
        scores = excess(points)
        upper = np.where(r <= 5 - PAD, scores, np.inf) if local else scores
        i = upper.argmin()
        if upper[i] < best:
            best, origin = upper[i], points[i]
        lower = min(best, scores.min() - radius)
        if best - lower < 0.001:
            return floor((lower - PAD) * 1000) / 1000, ceil((best + PAD) * 1000) / 1000, origin
        half /= 2
        live = points[scores - radius <= best + 2 * PAD]
        points = (live[:, None, :] + half * QUAD).reshape(-1, 2)
    raise ValueError("Origin bound unresolved")


def land_limit():
    """Bound the actual five-rectangle minimum, globally and within 5 km."""
    sites = np.array(list(LAND.values()))
    h = .005 / 16
    ticks = np.arange(-15, 16, 2) * h
    centres = sites[:, None, :2] + np.array(list(product(ticks, repeat=2)))

    def excess(points):
        distances = distance(GEOD, points, centres.reshape(-1, 2))
        errors = np.abs(distances.reshape(len(points), len(sites), -1) - sites[:, 2, None])
        return errors.min(axis=2).max(axis=1) - .5 - 112 * sqrt(2) * h

    lo, _, _ = bound(GEOD, excess, False)
    # Test a fixed local example on the true corners. Each site independently
    # takes the corner closest to its stated radius. No disk margin here.
    point = np.array([[118.03007, -8.24958]])
    corners = sites[:, None, :2] + .005 * QUAD
    values = distance(GEOD, point, corners.reshape(-1, 2)).reshape(len(sites), 4)
    hi = np.abs(values - sites[:, 2, None]).min(axis=1).max() - .5
    if distance(GEOD, point, np.array([VENT]))[0, 0] >= 5 - PAD:
        raise ValueError("Local example out of range")
    return lo, ceil((hi + PAD) * 1000) / 1000


def scenarios():
    for mode in ("round", "sphere", "trunc", "wide", "fixed", "double"):
        for omit in ("", *LAND):
            yield mode, "land", omit, [k for k in LAND if k != omit]
        if mode not in ("fixed", "double"):
            yield mode, "sea", "", list(SEA)
            for omit in ("", B):
                yield mode, "all", omit, [k for k in TABLE if k != omit]
    for mode in ("short", "long"):
        yield mode, "land", "", list(LAND)


def results():
    for mode, group, omit, keys in scenarios():
        geod, excess, witness = constraints(keys, mode)
        lo, hi, _ = bound(geod, excess, False)
        near_lo, near_hi, point = bound(geod, excess, True)
        row = dict(mode=mode, group=group, omit=omit, global_lo_km=lo, global_hi_km=hi,
                   local_lo_km=near_lo, local_hi_km=near_hi,
                   example_east="", example_lat="", margin_km="")
        if lo <= 0:
            # A negative relaxed minimum cannot establish compatibility.
            p = point.round(4)
            margin = witness(p)
            if margin <= PAD or distance(geod, p[None, :], np.array([VENT]))[0, 0] >= 5 - PAD:
                raise ValueError(f"Need a separate witness for {mode} {group} {omit}")
            row.update(example_east=p[0], example_lat=p[1],
                       margin_km=floor((margin - PAD) * 1000) / 1000)
        yield row
