"""Global feasibility and connected components of closed annulus intersections.

All geometry is planar. An optional fixed vertical offset per site converts
straight slant intervals to horizontal annuli before applying the same test.
Coordinates are translated locally to avoid cancellation at UTM magnitudes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    """Bounding rectangle in the plane, inclusive. A point is a valid region."""
    xmin: float
    ymin: float
    xmax: float
    ymax: float


@dataclass(frozen=True)
class Bound:
    """A lower and upper bracket in metres, with a feasible point at upper."""
    lower: float
    upper: float
    witness: tuple[float, float]


def vertices(centres, radii):
    """Circle extrema and pairwise contacts, including external and internal tangencies."""
    i, j = np.triu_indices(len(radii), k=1)
    delta = centres[j]-centres[i]
    d = np.hypot(delta[:, 0], delta[:, 1])
    ri, rj = radii[i], radii[j]
    # A zero-radius circle contributes its centre in the extrema below.
    valid = ((d > 0) & (d <= ri+rj+1e-9) & (d >= np.abs(ri-rj)-1e-9) &
             (ri > 0) & (rj > 0))
    i, d, ri, rj = i[valid], d[valid], ri[valid], rj[valid]
    unit = delta[valid]/d[:, None]
    along = ((ri-rj)*(ri+rj)+d*d)/(2*d)
    base = centres[i]+along[:, None]*unit
    extent = (ri+rj-d)*(ri+rj+d)*(d-np.abs(ri-rj))*(d+np.abs(ri-rj))
    height = np.sqrt(np.maximum(0., extent))/(2*d)
    shift = height[:, None]*np.column_stack((-unit[:, 1], unit[:, 0]))
    axes = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    extremes = (centres[:, None, :]+radii[:, None, None]*axes).reshape((-1, 2))
    return np.vstack((extremes, base+shift, base-shift))


class Ranges:
    def __init__(self, centres, target, vertical=None):
        points = np.asarray(centres, float)
        self.target = np.asarray(target, float)
        self.dz = np.zeros_like(self.target) if vertical is None else np.abs(np.asarray(vertical, float))
        if (self.target.ndim != 1 or not self.target.size or
                points.shape != (self.target.size, 2) or self.dz.shape != self.target.shape):
            raise ValueError("Need one reference point and height per range")
        if not all(np.isfinite(v).all() for v in (points, self.target, self.dz)) or (self.target < 0).any():
            raise ValueError("Invalid range data")
        self.origin = points.mean(axis=0)
        self.local = points-self.origin

    def residuals(self, xy):
        return self._differences(np.asarray(xy)-self.origin)

    def _differences(self, local_xy):
        z = np.asarray(local_xy)[..., None, :]-self.local
        return np.hypot(np.hypot(z[..., 0], z[..., 1]), self.dz)-self.target

    def circles(self, width):
        if not np.isfinite(width) or width < 0:
            raise ValueError("Invalid half-width")
        upper = self.target+width
        if np.any(upper < self.dz):
            return None
        lower = np.maximum(self.dz, self.target-width)
        radii = [np.sqrt((r-self.dz)*(r+self.dz)) for r in (upper, lower)]
        return np.vstack([self.local, self.local]), np.concatenate(radii)

    def witness(self, width):
        """Rightmost feasible point is a circle extremum or boundary intersection.

        Closed, bounded and nonempty implies the maximum easting exists. If the
        maximum lies on just one nondegenerate boundary, a free arc through
        that point is feasible, so the point is a horizontal extremum. Distinct
        active boundaries instead give a pairwise contact. Coincident circles
        give the same local arc.
        """
        family = self.circles(width)
        if family is None:
            return None
        candidates = vertices(*family)
        ok = np.max(np.abs(self._differences(candidates)), axis=1) <= width+1e-7
        if not ok.any():
            return None
        choices = candidates[ok]
        selected = np.lexsort((choices[:, 1], -choices[:, 0]))[0]
        return tuple(float(x) for x in choices[selected]+self.origin)

    def minimum(self, tolerance=1/256):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Positive finite tolerance required")
        where = self.witness(0.)
        if where is not None:
            return Bound(0., 0., where)
        low, high = 0., 1.
        while (where := self.witness(high)) is None:
            high *= 2
            if not np.isfinite(high):
                raise ValueError("Unbounded numerical search")
        while high-low > tolerance:
            mid = (high+low)/2
            if mid in (low, high):
                raise ValueError("Tolerance below machine resolution")
            trial = self.witness(mid)
            if trial is None:
                low = mid
            else:
                high, where = mid, trial
        return Bound(low, high, where)

    def regions(self, width, *, transpose=False, epsilon=1e-8):
        family = self.circles(width)
        if family is None:
            return []
        centres, radii = family
        if transpose:
            centres = centres[:, ::-1]
        local = _sweep(centres, radii, epsilon)
        ox, oy = self.origin
        regions = []
        for a, b, c, d in local:
            x0, y0, x1, y1 = (b, a, d, c) if transpose else (a, b, c, d)
            regions.append(Region(float(x0+ox), float(y0+oy), float(x1+ox), float(y1+oy)))
        return sorted(regions, key=lambda v: (v.xmin, v.ymin, v.xmax, v.ymax))


def _sweep(centres, radii, epsilon):
    """Trace all connected components under a vertical line sweep.

    Split at every circle intersection, tangency and extremum. Between these
    cuts the boundary arcs retain their vertical order. A nonempty interval
    at the midpoint therefore extends through the entire open slab. Its
    endpoint arcs determine exactly which intervals on the bounding cuts
    its closure meets. Including the horizontal coordinates of the top and
    bottom of each circle gives each component's full vertical extent too.
    """
    count = len(centres)//2
    x, y = centres.T
    left = max(x[:count]-radii[:count])
    right = min(x[:count]+radii[:count])
    if right < left-epsilon:
        return []
    coords = vertices(centres, radii)[:, 0]
    inner = np.sort(coords[(coords > left+epsilon) & (coords < right-epsilon)])
    cuts = [left]
    for c in inner:
        if c > cuts[-1]+epsilon:
            cuts.append(c)
    if right > left+epsilon:
        cuts.append(right)

    def heights(u):
        delta = np.abs(x-u)
        gap = radii-delta
        return np.sqrt(np.where(gap > epsilon/4, gap*(radii+delta), 0.))

    def intervals(h):
        # Endpoints carry index and sign of their active circular branch.
        lo, hi = y-h, y+h
        a, b = int(lo[:count].argmax()), int(hi[:count].argmin())
        if lo[a] > hi[b]+epsilon:
            return []
        result = [((lo[a], a, -1), (hi[b], b, 1))]
        # Subtract OPEN interiors to retain shared endpoints and singleton intersections.
        holes = np.flatnonzero(h[count:] > 0.)+count
        for i in holes:
            if lo[i] >= hi[b] or hi[i] <= lo[a]:
                continue
            remaining = []
            for p, q in result:
                if hi[i] <= p[0] or lo[i] >= q[0]:
                    remaining.append((p, q))
                    continue
                if p[0] <= lo[i]+epsilon:
                    remaining.append((p, (lo[i], i, -1)))
                if hi[i] <= q[0]+epsilon:
                    remaining.append(((hi[i], i, 1), q))
            result = remaining
            if not result:
                break
        return result

    def limit(endpoint, h):
        _, i, sign = endpoint
        return y[i]+sign*h[i]

    nodes = []
    parents = []

    def root(j):
        while j != parents[j]:
            parents[j] = parents[parents[j]]
            j = parents[j]
        return j

    previous = []
    prior_heights = None
    for k, cut in enumerate(cuts):
        current = []
        levels = heights(cut)
        for p, q in intervals(levels):
            j = len(nodes)
            parents.append(j)
            nodes.append((cut, p[0], cut, q[0]))
            current.append(j)
        if k:
            mid = (cuts[k-1]+cut)/2
            for p, q in intervals(heights(mid)):
                adjacent = []
                for ids, h in ((previous, prior_heights), (current, levels)):
                    bottom, top = limit(p, h), limit(q, h)
                    linked = [j for j in ids if nodes[j][1] <= top+epsilon and
                              bottom <= nodes[j][3]+epsilon]
                    if not linked:
                        raise ArithmeticError(f"Disconnected arc limit at cut {cut} in [{bottom}, {top}]")
                    adjacent.extend(linked)
                first = root(adjacent[0])
                for j in adjacent[1:]:
                    parents[root(j)] = first
        previous, prior_heights = current, levels

    groups = {}
    for j, extent in enumerate(nodes):
        groups.setdefault(root(j), []).append(extent)
    rectangles = []
    for members in groups.values():
        a, b, c, d = zip(*members)
        rectangles.append((min(a), min(b), max(c), max(d)))
    return rectangles
