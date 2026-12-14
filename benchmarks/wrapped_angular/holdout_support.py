"""Reconstruct the fold challenge using fixed locations and training support.

The production implementation mutates the input record, restores canonical
order and reruns the survey design. Here labels use sets of coordinate pairs,
Python sorting, a separate pairwise distance table and original row numbers.
No report value is needed. Only the geodetic distance library and the list
of source links are shared with the production geometry.
"""

import csv
from math import fsum, hypot, isclose
from statistics import median

import numpy as np
from pyproj import Geod

from . import holdout_response as h

require = h.require
FRACTIONS = (1.0, 0.5, 0.25, 0.0)


def divide(sites, count):
    """Map a distinct coordinate pair to its recursive partition."""
    if len(sites) < count:
        raise ValueError("Too few distinct sites to partition")
    if count == 1:
        return {site: 0 for site in sites}
    spans = [max(values) - min(values) for values in zip(*sites)]
    axis = int(spans[1] > spans[0])
    pairs = sorted(sites, key=lambda p: (p[axis], p[1 - axis]))
    left = count // 2
    stop = len(pairs) * left // count
    answer = divide(pairs[:stop], left)
    answer.update((pair, v + left) for pair, v in divide(pairs[stop:], count - left).items())
    return answer


def spanning(coords):
    """Find a well separated triangle, independent of the SVD rank test.

    Exact collinearity in these coordinates is sufficient to reject support.
    Fail loudly on near degeneracy, where a floating rank test can differ.
    """
    x, y = min(coords)
    dx, dy = max(((a - x, b - y) for a, b in coords), key=lambda p: p[0] ** 2 + p[1] ** 2)
    scale = dx**2 + dy**2
    area = max(abs(dx * (b - y) - dy * (a - x)) for a, b in coords)
    if area == 0.0:
        return False
    require(area > scale * 1e-9, "Check rank near collinearity")
    return True


def supported(points):
    coords = set(points)
    return len(points) >= 6 and len(coords) >= 4 and spanning(coords)


def quadrant(a, b):
    # Clockwise from north. A positive scale on each axis preserves signs.
    if a == b == 0:
        return 0
    if a >= 0 and b > 0:
        return 0
    if a > 0 and b <= 0:
        return 1
    if a <= 0 and b < 0:
        return 2
    return 3


def average(xy, group):
    return tuple(fsum(col) / len(group) for col in zip(*(xy[i] for i in group)))


def relocate(xy, initial, links):
    """Assign each linked group to one of its original geographic folds."""
    assigned = dict(initial)
    for group in links:
        choices = {initial[i] for i in group}
        if len(choices) < 2:
            continue
        x, y = average(xy, group)
        distances = []
        for k in sorted(choices):
            outside = {i for i in initial if initial[i] == k} - group
            if outside:
                a, b = average(xy, outside)
                distances.append((hypot(a - x, b - y), k))
            else:
                distances.append((float("inf"), k))
        label = min(distances)[1]
        for i in group:
            assigned[i] = label
    return assigned


class Geometry:
    """Indices are input line numbers even when a point has several reports."""

    def __init__(self, data):
        self.order = list(map(int, data.row_ids))
        self.ids = set(self.order)
        self.xy = {i: tuple(map(float, p)) for i, p in zip(self.order, data.xy)}
        self.exact = {i for i, flag in zip(self.order, data.censored) if not flag}
        self.minimum = {i for i, flag in zip(self.order, data.reported_minimum) if flag}
        self.index = {i: n for n, i in enumerate(self.order)}
        points = set(self.xy.values())
        self.labels = self.partition(self.ids, 4)
        x, y = np.asarray([self.xy[i] for i in self.order]).T
        self.dist = np.sqrt(np.subtract.outer(x, x) ** 2 + np.subtract.outer(y, y) ** 2)
        distinct = sorted(points)
        mapping = {self.xy[i]: j for j, i in enumerate(self.order)}
        ix = [mapping[p] for p in distinct]
        subset = self.dist[np.ix_(ix, ix)]
        np.fill_diagonal(subset, np.inf)
        self.proposal = float(median(subset.min(axis=1)))

    def partition(self, group, count):
        labels = divide({self.xy[i] for i in group}, count)
        return {i: labels[self.xy[i]] for i in group}

    def train(self, pool, held, fraction):
        require(held and held <= pool, "Unexpected empty holdout")
        columns = [self.index[i] for i in held]
        near = self.dist[:, columns].min(axis=1)
        # At zero a linked group may have moved a co-located section. The final
        # public splits always remove its duplicates even with no buffer.
        return {i for i in pool if near[self.index[i]] > self.proposal * fraction}

    def nested(self, fraction):
        """Unlinked outer plus inner training sets used to select a radius."""
        masks = {}
        for k in range(4):
            outer = self.train(self.ids, {i for i in self.ids if self.labels[i] == k}, fraction)
            masks[f"{k}"] = outer
            if len({self.xy[i] for i in outer}) < 3:
                return masks
            labels = self.partition(outer, 3)
            for j in range(3):
                held = {i for i in outer if labels[i] == j}
                masks[f"{k}.{j}"] = self.train(outer, held, fraction)
        return masks

    def counts(self, masks, exact):
        return {k: len(group & exact) for k, group in masks.items()}

    def failures(self, masks, exact):
        return [k for k, group in masks.items() if not supported([self.xy[i] for i in group & exact])]

    def resolve(self, exact):
        for f in FRACTIONS:
            if not self.failures(self.nested(f), exact):
                return f
        return None

    def challenged(self):
        """All interventions at maximum spacing, one site at a time.

        At a passing buffer, adding an uncensored point never destroys
        support. Verify the triangle criterion on every removal.
        """
        masks = self.nested(1)
        require(not self.failures(masks, self.exact), "Baseline uses reduced buffer")
        groups = {i: [] for i in self.exact}
        for k, group in masks.items():
            active = group & self.exact
            for i in active:
                points = [self.xy[j] for j in active if i != j]
                if not supported(points):
                    groups[i].append(k)
        return {i: ks for i, ks in groups.items() if ks}

    def masks(self, fraction, meta, path):
        """Derive all linked public masks independently of spatial_blocks."""
        if fraction is None:
            return h.Sample(None, None, {})
        with open(path, encoding="utf-8-sig", newline="") as src:
            rows = dict(enumerate(csv.DictReader(src), 2))
        codes = {r.get("EvidenceID"): i for i, r in rows.items() if r.get("EvidenceID")}
        links = [{codes[c] for c in g} & self.ids for g in h.rules.LINKED if set(g) <= codes.keys()]
        labels = relocate(self.xy, self.labels, links)
        sectors = {i: quadrant(*v) for i, v in self.xy.items()}

        ellipsoid = Geod(ellps="WGS84")
        radius = {
            i: ellipsoid.inv(*meta["vent_lonlat"], float(rows[i]["Lon"]), float(rows[i]["Lat"]))[2]
            for i in self.ids
        }
        lower, remainder = divmod(3 * (len(radius) - 1), 4)
        ordered = sorted(radius.values())
        threshold = ordered[lower] + remainder / 4 * (ordered[lower + 1] - ordered[lower])

        test = {"geographic-" + str(k): {i for i in self.ids if labels[i] == k} for k in range(4)}
        test.update({"quadrants-" + str(k): {i for i in self.ids if sectors[i] == k} for k in range(4)})
        test["distal-0"] = {i for i in self.ids if radius[i] >= threshold}
        blocks = {}
        for key, held in test.items():
            train = self.train(self.ids, held, fraction) if held else set()
            for group in links:
                if held & group:
                    train -= group
            blocks[key] = h.Block(frozenset(train), frozenset(held))
        return h.Sample(fraction, self.proposal * fraction, blocks)


def compare(left, right, label):
    require(left.fraction == right.fraction, "Different radius choice " + label)
    if left.fraction is not None:
        require(isclose(left.buffer, right.buffer, rel_tol=1e-12, abs_tol=0), "Different radius " + label)
    require(left.blocks == right.blocks, "Different masks " + label)
