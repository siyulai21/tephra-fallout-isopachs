"""Can an error map varying gradually in space reverse the artificial 32 cm result?

All principal bounds are proved on the exact finite nodes and binary
area weights, using integer flows and directed rounding of lengths.
See the spatial study for the definition of the candidate penalties.
"""

from collections import defaultdict
from fractions import Fraction as Q
from heapq import heappop, heappush
from math import isqrt
from typing import NamedTuple

from . import lattice_distance as study

check = study.check
# Distance units per km. Squared coordinates and area capacities use
# Python integers, including where values exceed machine int64.
UNITS = 10**9
RADII = (1, 5, 10, 30, 100)


def costs(x, y, den):
    """Each Euclidean distance is in [c,c+1) integer units."""
    return [[isqrt(((a - c) ** 2 + (b - d) ** 2) * UNITS**2 // den) for c, d in y] for a, b in x]


class Bound(NamedTuple):
    lower: Q
    upper: Q


class Network:
    """Minimum cost of matching any prescribed mass on a complete bipartite graph.

    A path starts at residual supply, alternates forward (distance)
    and used reverse (negative distance) edges, and ends at residual
    demand. Potentials make every reduced edge length nonnegative.
    The matching and dual cover certify the result at each requested h.
    """

    def __init__(self, supply, demand, distances):
        self.p = list(supply)
        self.n = list(demand)
        self.d = distances
        self.m = len(self.p)
        count = len(self.n)
        check(
            self.m == len(distances) and all(len(r) == count and min(r) >= 0 for r in distances),
            "Distance table",
        )
        check(self.p and min(self.p + self.n) > 0 and sum(self.n) > sum(self.p), "Signed masses")
        self.base = sum(self.p) - sum(self.n)
        self.initial = self.base + sum(self.p)
        self.left = self.p.copy()
        self.right = self.n.copy()
        self.pi = [0] * (self.m + count)
        self.flows = [{} for excess in self.n]
        self.h = 0
        self.mass = 0
        self.work = 0
        self.heights = {}

    def next_path(self):
        """Distances from unused supply, cut at the first available demand."""
        m = self.m
        steps = [None] * len(self.pi)
        pred = [None] * len(steps)
        queue = []
        for i, v in enumerate(self.left):
            if v:
                steps[i] = 0
                heappush(queue, (0, i))
        while queue:
            du, u = heappop(queue)
            if du != steps[u]:
                continue
            if u >= m:
                j = u - m
                if self.right[j]:
                    return du, steps, pred, u
                for i in self.flows[j]:
                    check(self.d[i][j] == self.pi[u] - self.pi[i], "Reverse residual")
                    if steps[i] is None or du < steps[i]:
                        steps[i] = du
                        pred[i] = u
                        heappush(queue, (du, i))
            else:
                for v, c in enumerate(self.d[u], m):
                    dist = du + c + self.pi[u] - self.pi[v]
                    check(dist >= du, "Negative reduced cost")
                    if steps[v] is None or dist < steps[v]:
                        steps[v] = dist
                        pred[v] = u
                        heappush(queue, (dist, v))
        check(not any(self.left), "No augmenting path")
        return None, steps, pred, None

    def advance(self, delta, steps, pred, last):
        """Augment by the full capacity of a shortest path."""
        self.pi = [
            p + (min(delta, z) if z is not None else delta) for p, z in zip(self.pi, steps, strict=True)
        ]
        self.h += delta
        edges = []
        extra = self.right[last - self.m]
        u = last
        while True:
            i = pred[u]
            edges.append((u - self.m, i))
            if pred[i] is None:
                break
            u = pred[i]
            extra = min(extra, self.flows[u - self.m][i])
        extra = min(extra, self.left[i])
        check(extra > 0, "Empty augmentation")
        self.left[i] -= extra
        self.right[last - self.m] -= extra
        self.mass += extra
        self.work += extra * self.h
        for r, (j, i) in enumerate(edges):
            flow = self.flows[j]
            flow[i] = flow.get(i, 0) + extra
            if r:
                back = edges[r - 1][1]
                flow[back] -= extra
                if not flow[back]:
                    del flow[back]

    def verify(self, at, steps):
        """Primal upper penalty from a flow, lower penalty from a height field.

        On the integer lower distances both certificates must attain the
        same objective. Scale at a rational h to keep every operation exact.
        """
        k, b = at.as_integer_ratio()
        check(k > 0 and k >= self.h * b, "Position on cost curve")
        jump = k - self.h * b
        pots = [
            p * b + (min(jump, z * b) if z is not None else jump) for p, z in zip(self.pi, steps, strict=True)
        ]
        x = [k - p for p in pots[: self.m]]
        y = [k - p for p in pots[self.m :]]
        check(all(0 <= z <= k for z in x + y), "Height outside box")
        for i, row in enumerate(self.d):
            check(all(x[i] - y[j] <= c * b for j, c in enumerate(row)), "Infeasible heights")
        lower = (
            self.base * k
            + sum(u * v for u, v in zip(self.p, x, strict=True))
            - sum(u * v for u, v in zip(self.n, y, strict=True))
        )
        sent = [0] * self.m
        mass = work = 0
        for j, row in enumerate(self.flows):
            check(sum(row.values()) <= self.n[j], "Excess demand")
            for i, f in row.items():
                check(f > 0, "Flow sign")
                sent[i] += f
                mass += f
                work += f * self.d[i][j]
        check(all(a <= p for a, p in zip(sent, self.p, strict=True)), "Excess supply")
        check(mass == self.mass and work == self.work, "Matching totals")
        upper = self.initial * k + work * b - mass * k
        check(upper == lower, "Primal and dual do not agree")
        self.heights[at] = tuple(Q(v, k) for v in x)
        # Replacing every distance by (floor+1) increases the value
        # allowed by this flow by at most its mass times one distance unit / h.
        return Bound(Q(lower, k), Q(upper + mass * b, k))

    def optimize(self, targets):
        """Bound each fixed maximum and the largest h allowing a tie.

        At total sent f and integer transport cost c, each matching
        gives the upper line h*(initial-f)+c. For initial >= 0 the
        first zero after unrestricted targeting is on this envelope.
        """
        targets = sorted(set(targets))
        check(not targets or min(targets) > 0, "Expected positive distances")
        boundary = None
        pending = self.initial >= 0
        scores = {}
        while pending or targets:
            delta, steps, pred, last = self.next_path()

            def active(x):
                return delta is None or x <= self.h + delta

            while targets and active(targets[0]):
                h = targets.pop(0)
                scores[h] = self.verify(h, steps)
            if pending and self.mass > self.initial:
                excess = self.mass - self.initial
                h = Q(self.work, excess)
                if active(h):
                    if h > 0:
                        check(self.verify(h, steps).lower == 0, "No tie at claimed boundary")
                    boundary = Bound(h, h + Q(self.mass, excess))
                    pending = False
            if not (pending or targets):
                break
            check(last is not None, "Missing decision")
            self.advance(delta, steps, pred, last)
        return boundary, scores


def signed(nodes, table):
    change = defaultdict(int)
    for n in nodes:
        change[n.index] += n.mass * study.loss.dot(table[n.layout :: 3], n.signs)
    return {k: d for k, d in sorted(change.items()) if d}


def network(changes, coordinates, den):
    plus = [k for k, d in changes.items() if d > 0]
    minus = [k for k, d in changes.items() if d < 0]
    distances = costs([coordinates[i] for i in plus], [coordinates[j] for j in minus], den)
    net = Network([changes[k] for k in plus], [-changes[k] for k in minus], distances)
    return net


class Task(NamedTuple):
    label: str
    table: tuple
    unit: int
    unrestricted: int

    @property
    def cap(self):
        return Q(self.unrestricted, self.unit)


def potential(scores, by_seed, scale, tables):
    """A separate upper bound for every table before any matching."""
    groups = {}
    rows = []
    for label, seeds in study.groups_to_check(include_original=False):
        group = [node for k in seeds for node in by_seed[k]]
        groups[label] = group
        upper = study.position_cost(group, tables)
        losses = [r.change for r in study.loss.area_limits(scores, seeds)]
        base = study.loss.scores_of_tables(losses, tables)
        unit = 12 * scale * len(seeds)
        for t, b in zip(tables, base, strict=True):
            total = b * unit
            check(total.denominator == 1 and total < 0, "Baseline")
            rows.append(Task(label, t, unit, int(total) + upper[t]))
    return groups, rows


def feasible_upper(changes, coordinates, den, lengths):
    """Bound using one feasible flow. This never certifies existence of a tie."""
    neg = {j: -v for j, v in changes.items() if v < 0}
    top = sum(changes.values()) + sum(v for v in changes.values() if v > 0)
    bounds = {h: top * h for h in lengths}
    for i, mass in changes.items():
        if mass <= 0:
            continue
        keys = list(neg)
        ds = costs([coordinates[i]], [coordinates[j] for j in keys], den)[0]
        for d, j in sorted(zip(ds, keys, strict=True)):
            if d + 1 >= max(lengths):
                break
            take = min(mass, neg[j])
            for h in lengths:
                bounds[h] -= take * max(h - d - 1, 0)
            neg[j] -= take
            mass -= take
            if not neg[j]:
                del neg[j]
            if not mass:
                break
    return {h: Q(v, h) for h, v in bounds.items()}


def family(groups, tasks, coordinates, den, targets):
    """Certify the envelope over all members of one comparison family."""
    upper = {}
    lower = {}
    ties = {}
    solved = 0
    for row in sorted(tasks, key=lambda task: -task.cap):
        query = [h for h in targets if h not in lower or row.cap >= lower[h][0]]
        if row.cap < 0 and not query:
            continue
        c = signed(groups[row.label], row.table)
        check(sum(c.values()) + sum(v for v in c.values() if v > 0) == row.unrestricted, "Shared points")
        if row.cap < 0:
            quick = feasible_upper(c, coordinates, den, query)
            query = [h for h in query if quick[h] >= lower[h][0] * row.unit]
            if not query:
                continue
        boundary, values = network(c, coordinates, den).optimize(query)
        if boundary is not None:
            ties[row] = boundary
        solved += 1
        for h, bounds in values.items():
            a, b = bounds.lower / row.unit, bounds.upper / row.unit
            if h not in lower or lower[h][0] < a:
                lower[h] = (a, row)
            if h not in upper or upper[h][0] < b:
                upper[h] = (b, row)
    check(len(ties) == sum(t.cap >= 0 for t in tasks), "Missing tie")
    return ties, lower, upper, solved


def interval(x, places=7):
    """Outward decimal display, including signed losses."""
    scale = 10**places

    def fmt(a):
        return ("-" if a < 0 else "") + str(abs(a) // scale) + "." + str(abs(a) % scale).zfill(places)

    return "[" + fmt(x.lower * scale // 1) + ", " + fmt(-(-x.upper * scale // 1)) + "]"


def setup():
    scores, sites, xy, delta, _, scale, weights, ranges = study.load(study.audit.ROOT)
    _, by_seed = study.nearest(sites, xy, delta, weights, ranges)
    den, ints = study.distance_scale(xy)
    coordinates = {n.index: ints(xy[n.index]) for group in by_seed.values() for n in group}
    groups, rows = potential(scores, by_seed, scale, study.loss.designs())
    return groups, rows, coordinates, den


# Post hoc control on the first paired result. Retain the same table when
# separating the constituent shifts so only the map restriction changes.
WITNESS = (3, 0, 0, 0, 2, 1, 0, 0, 3, 1, 2, 0)


def split_curve(groups, rows, coords, den, targets):
    series = []
    shared = None
    for label in ["lattice2048_1", "389017991", "389017992"]:
        task = next(t for t in rows if t.label == label and t.table == WITNESS)
        c = signed(groups[label], task.table)
        flow = network(c, coords, den)
        _, pairs = flow.optimize(targets)
        series.append({h: Bound(b.lower / task.unit, b.upper / task.unit) for h, b in pairs.items()})
        if label == "lattice2048_1":
            shared = (c, task.unit, flow.heights)
    return series, shared


def separate(left, right):
    return Bound((left.lower + right.lower) / 2, (left.upper + right.upper) / 2)


def main():
    groups, rows, coords, den = setup()
    pairs = [t for t in rows if "_" in t.label]
    singles = [t for t in rows if t.label.isdigit()]
    selected = set(pairs + singles)
    means = [t for t in rows if t not in selected]
    equal = [t for t in rows if t.table == study.UNIFORM]
    check(
        (len(pairs), len(singles), len(means), len(equal)) == (8 * 415, 16 * 415, 3 * 415, 27),
        "Scenario counts",
    )
    for name, items in [("means and old pair", means), ("uniform", equal)]:
        bound = max(t.cap for t in items)
        check(bound < 0, "Unresolved unrestricted bound")
        print(name, "maximum unrestricted, km2", interval(Bound(bound, bound)))
    targets = [h * UNITS for h in RADII]
    for name, items in [("shift pairs", pairs), ("individual shifts", singles)]:
        ties, lower, upper, solved = family(groups, items, coords, den, targets)
        print(name, len(items), "table checks", solved, "optimized")
        for row, b in sorted(ties.items(), key=lambda r: -r[1].lower):
            print(
                "  tie km", row.label, study.key(row.table), interval(Bound(b.lower / UNITS, b.upper / UNITS))
            )
        for h in targets:
            a, t = lower[h]
            b, _ = upper[h]
            print(
                f"  h = {h // UNITS} km, max km2",
                interval(Bound(a, b)),
                "lower witness",
                t.label,
                study.key(t.table),
            )

    h = 10 * UNITS
    (pair, a, b), _ = split_curve(groups, rows, coords, den, [h])
    print(
        "Post hoc, same table at 10 km. One map",
        interval(pair[h]),
        "separate maps",
        interval(separate(a[h], b[h])),
        "from",
        interval(a[h]),
        interval(b[h]),
    )


if __name__ == "__main__":
    main()
