"""Bound local losses on the released synthetic saturation grids.

Run as python -m benchmarks.wrapped_angular.lattice_distance.
Use lattice_loss.py --spatial for conservative area-only calculations.
No model is fitted here. Distances and areas for the main decision
are exact on the stored binary coordinates and metric.
"""

import argparse
from collections import defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from io import BytesIO
import json
from math import sqrt
from typing import NamedTuple
from zipfile import ZipFile

import numpy as np

from . import lattice_loss as loss
from . import ordinal_audit as audit
from .calibration_design import EARTH, FIELDS, layout, true_log_cm
from .calibration_inputs import read
from .calibration_instrument import FROZEN, ceiling
from .calibration_runs import survey_hash


AXIS = 1.0005217984754526
DISTANCES = (10, 30, 100)
UNIFORM = (1,) * 12
CASES = tuple(tuple(12 * int(i == j) for i in range(12)) for j in range(12))
check = audit.check


def locations(root, meta):
    frozen = root.parents[1] / "synthetic/inputs.npz"
    check(sha256(frozen.read_bytes()).hexdigest() == FROZEN, "Synthetic edition")
    records = {key: obj for key, _, _, _, obj in read(frozen)[0]}
    check(len(records) == 84 and abs(EARTH.axis_scale - AXIS) < 1e-14, "Design")
    sites, angles = [], []
    for seed in audit.LAYOUTS:
        angle, xy, *_ = layout(seed)
        check(len(xy) == len(set(map(tuple, xy))) == 96, "Incomplete survey")
        angles.append(angle)
        for shape in audit.SHAPES:
            prefix = f"{shape}-{seed}"
            ref = meta["truth"][prefix]
            check(angle == ref["orientation"] and abs(max(EARTH.rho(xy)) - ref["last"]) < 1e-9, "Layout")
            point = records[prefix + "-capped"]
            complete = records[prefix + "-inspected"]
            arms = (ceiling(complete, point), point, complete)
            for arm, obs in zip(audit.ARMS, arms, strict=True):
                expect = meta["jobs"][prefix + "-" + arm]["survey_sha256"]
                check(survey_hash(obs) == expect, "Experiment identity")
                check(sorted(obs.row_ids) == list(range(1, 97)), "Station IDs")
                check(np.array_equal(obs.xy, xy[obs.row_ids - 1]), "Station coordinates")
            # Use the archive, restoring the original station order once.
            if shape == audit.SHAPES[0]:
                sites.append(point.xy[np.argsort(point.row_ids)])
    return np.array(sites), angles


def load(root):
    scores = loss.read(root, verify_archive=True)
    raw = (root / "ordinal.zip").read_bytes()
    check(sha256(raw).hexdigest() == audit.EXPECTED, "Grid archive")
    with ZipFile(BytesIO(raw)) as z:
        meta = json.loads(z.read("metadata.json"))
        check(
            meta["nodes_columns"] == ["x", "y", "radius_km", "bearing_rad", "area_km2"], "Coordinate columns"
        )
        nodes = np.frombuffer(z.read("nodes.f64"), "<f8").reshape(audit.N, 5)
        truth = np.frombuffer(z.read("truth.f64"), "<f8").reshape(4, 3, audit.N)
        predictions = np.frombuffer(z.read("bands.u8"), "u1").reshape(4, 3, 3, audit.N)
    sites, angles = locations(root, meta)
    xy = nodes[:, :2]
    east, north = (xy * np.array([1 / AXIS, AXIS])).T
    radii = np.hypot(east, north)
    theta = np.arctan2(east, north)
    np.testing.assert_allclose(radii, nodes[:, 2], atol=2e-8, rtol=2e-14)
    distal = []
    for j, angle in enumerate(angles):
        for i, shape in enumerate(audit.SHAPES):
            original = true_log_cm(shape, xy, angle)
            np.testing.assert_allclose(original, truth[i, j], atol=1e-9, rtol=0)
            check(np.array_equal(original >= np.log(32), truth[i, j] >= np.log(32)), "Threshold mismatch")
        central, secondary = [pulse.log_cm(radii, theta - angle) for pulse in FIELDS["secondary"]]
        np.testing.assert_allclose(np.logaddexp(central, secondary), truth[2, j], atol=1e-9, rtol=0)
        distal.append(secondary - central)
    miss = (predictions == 4) != (truth[:, :, None, :] >= np.log(32))
    delta = miss[:, :, 0].astype(int) - miss[:, :, 1]
    scale, weights = audit.integer_weights(nodes[:, 4].tolist())
    groups = {}
    start = 0
    for row in meta["grids"]:
        stop = start + row["size"]
        seed = row["seed"]
        groups[seed] = range(start, stop)
        for b, limits in enumerate(loss.area_limits(scores, (seed,))):
            i, j = divmod(b, 3)
            flags = delta[i, j, start:stop]
            pos = Q(sum(weights[start + k] for k in np.flatnonzero(flags > 0)), scale)
            neg = Q(sum(weights[start + k] for k in np.flatnonzero(flags < 0)), scale)
            check(pos - neg == limits.change and limits.low <= pos <= limits.high, "Marginal changes")
        start = stop
    check(start == audit.N and len(set(map(tuple, xy))) == audit.N, "Repeated spatial points")
    return scores, sites, xy, delta, np.array(distal), scale, weights, groups


class Node(NamedTuple):
    index: int
    layout: int
    squared: int
    mass: int
    signs: tuple[int, ...]


def distance_scale(points):
    """Give all exact squared distances one integer denominator."""
    scale = max(float(v).as_integer_ratio()[1] for v in points.flat)
    a, b = AXIS.as_integer_ratio()

    def integers(row):
        x, y = (float(v).as_integer_ratio() for v in row)
        # x and y in units 1/(scale*a*b) after undoing the axis scale.
        return x[0] * (scale // x[1]) * b * b, y[0] * (scale // y[1]) * a * a

    return (scale * a * b) ** 2, integers


def nearest(sites, xy, delta, weights, groups):
    """Only nodes where at least one forecast pair disagrees can change a cost."""
    use = np.any(delta != 0, axis=0)
    den, ints = distance_scale(np.vstack((sites.reshape(-1, 2), xy[use.any(axis=0)])))
    scaled = [[ints(p) for p in row] for row in sites]
    result = {}
    for seed, indices in groups.items():
        nodes = []
        for j in range(3):
            for k in indices:
                if use[j, k]:
                    x, y = ints(xy[k])
                    q = min((x - u) ** 2 + (y - v) ** 2 for u, v in scaled[j])
                    nodes.append(Node(k, j, q, weights[k], tuple(delta[:, j, k].tolist())))
        result[seed] = nodes
    return den, result


def rotate_distances(nodes, sites, xy, den):
    """Floating control. The first rotation must recover all exact partitions."""
    from scipy.spatial.distance import cdist

    projected = np.array([1 / AXIS, AXIS])
    answer = {}
    for j, layout_sites in enumerate(sites):
        here = [n for n in nodes if n.layout == j]
        pts = xy[[n.index for n in here]] * projected
        distances = []
        for angle in np.pi * np.arange(24) / 12:
            c, s = np.cos(angle), np.sin(angle)
            rotated = (layout_sites * projected) @ [[c, s], [-s, c]]
            distances.append(cdist(pts, rotated).min(axis=1))
        d = np.array(distances).T
        np.testing.assert_allclose(d[:, 0], [sqrt(n.squared / den) for n in here], atol=1e-10, rtol=0)
        for t in DISTANCES:
            check(np.array_equal(d[:, 0] >= t, [n.squared >= t * t * den for n in here]), "Fixed cut")
        answer.update({(j, n.index): row for n, row in zip(here, d, strict=True)})
    return answer


class Cost(NamedTuple):
    change: int
    free: int
    shared: int
    tail: int
    below: int | None
    above: int | None

    def limit(self, quantity="tail"):
        return loss.change_at_tie(self.change, getattr(self, quantity))


def sweep(nodes, tables):
    """Maximize the signed sum on a common upper set, exactly.

    The free penalty can vary by case, the shared penalty by layout
    and position only. The step is a single function of distance.
    """
    # Most sites have only one discordant forecast. Cache each pattern.
    keys = {(n.layout, n.signs) for n in nodes}
    cache = {}
    free = {}
    for j, signs in keys:
        across = [table[j::3] for table in tables]
        cache[j, signs] = [loss.dot(w, signs) for w in across]
        positive = tuple(max(0, z) for z in signs)
        free[j, signs] = [loss.dot(w, positive) for w in across]
    ordered = sorted(nodes, key=lambda n: n.squared, reverse=True)
    grid = [n.squared for n in ordered] + [None]
    work = [(i, cache[n.layout, n.signs], n.mass, grid[i + 1] != grid[i]) for i, n in enumerate(ordered)]
    by_key = defaultdict(int)
    for n in nodes:
        by_key[n.layout, n.signs] += n.mass
    out = {}
    for h, table in enumerate(tables):
        unrestricted = sum(free[key][h] * w for key, w in by_key.items())
        layout_only = sum(max(0, cache[key][h]) * w for key, w in by_key.items())
        best = so_far = 0
        below = above = None
        for i, vectors, w, end in work:
            so_far += vectors[h] * w
            if end and so_far > best:
                best = so_far
                above, below = grid[i : i + 2]
        check(unrestricted >= layout_only >= best >= max(so_far, 0), "Penalty ordering")
        out[table] = Cost(so_far, unrestricted, layout_only, best, below, above)
    return out


def worst(costs, tables, name="tail"):
    rows = [(costs[t].limit(name), t) for t in tables]
    return min((x for x in rows if x[0] is not None), default=(None, min(tables)))


def position_cost(nodes, tables):
    """Extra check. One arbitrary price per projected point even across layouts."""
    # The two shifts have disjoint point sets, the three layouts do not.
    mass = {}
    changes = {}
    for n in nodes:
        check(mass.setdefault(n.index, n.mass) == n.mass, "Area at a shared point")
        vec = changes.setdefault(n.index, [0] * 12)
        vec[n.layout :: 3] = n.signs
    patterns = defaultdict(int)
    for i, vec in changes.items():
        patterns[tuple(vec)] += mass[i]
    return {t: sum(max(0, loss.dot(t, v)) * w for v, w in patterns.items()) for t in tables}


def partitions(nodes, rotations, distal, radius, table=UNIFORM):
    """Signed changes before charging an additional unit beyond a fixed radius."""
    z = {"other": [0] * 25, "central": [0] * 25, "distal": [0] * 25}
    for n in nodes:
        mask = rotations[n.layout, n.index] >= radius
        side = "distal" if distal[n.layout, n.index] > 0 else "central"
        for i, s in enumerate(n.signs):
            if s:
                out = z[side if i == 2 else "other"]
                amount = n.mass * s * table[3 * i + n.layout]
                out[0] += amount
                for j, far in enumerate(mask, 1):
                    if far:
                        out[j] += amount
    z["all"] = [sum(row) for row in zip(*z.values(), strict=True)]
    return z


def groups_to_check(include_original=True):
    for name, seeds in audit.SEEDS.items():
        yield name, seeds
        if name != "sobol2048":
            for i in range(0, len(seeds), 2):
                yield f"{name}_{1 + i // 2}", seeds[i : i + 2]
    if include_original:
        for seed in audit.SEEDS["sobol2048"]:
            yield str(seed), (seed,)
    for seed in audit.SHIFTS:
        yield str(seed), (seed,)


def key(t):
    return ",".join("".join(map(str, t[k : k + 3])) for k in range(0, 12, 3))


def price(r):
    return "infinite" if r is None else f"{float(r):.9f}"


def report(label, nodes, unit, den, tables, rotations, distal, details):
    costs = sweep(nodes, tables + CASES)
    located = position_cost(nodes, tables)
    check(
        all(0 <= v <= costs[t].shared and v >= costs[t].change for t, v in located.items()), "Shared location"
    )

    def summary(tests):
        fixed = [(loss.change_at_tie(costs[t].change, located[t]), t) for t in tests]
        common = min((r for r in fixed if r[0] is not None), default=(None, min(tests)))
        fits = [worst(costs, tests, m) for m in ("free", "shared")] + [common, worst(costs, tests)]
        twice = [max((costs[t].change + getattr(costs[t], m), t) for t in tests) for m in ("free", "shared")]
        twice.append(max((costs[t].change + located[t], t) for t in tests))
        twice.append(max((costs[t].change + costs[t].tail, t) for t in tests))
        return fits, twice

    single, _ = summary((UNIFORM,))
    limits, bounds = summary(tables)
    print(f"{label:<14}", *(price(v) for v, t in single + limits), *(f"{v / unit:+.6f}" for v, t in bounds))
    if not details:
        return
    for name, (v, t), (m, b) in zip(("free", "layout", "map", "step"), limits, bounds, strict=True):
        print(
            "  ", name, price(v), key(t) if v is not None else "-", v, "at double", f"{m / unit:+.9f}", key(b)
        )
    v, t = limits[-1]
    if v is not None and v > 1:
        row = costs[t]
        check(row.below is not None and row.above > row.below, "Distance ordering")
        print(
            "   cut km (lower, upper]",
            *(f"{sqrt(d / den):.13f}" for d in (row.below, row.above)),
            "base and tail",
            f"{row.change / unit:+.9f}",
            f"{row.tail / unit:+.9f}",
        )
    for b, case in zip(audit.BLOCKS, CASES, strict=True):
        row = costs[case]
        print(
            f"   {b:<18} change {row.change / unit:+.4f}  max tail {row.tail / unit:+.4f}  first tie {price(row.limit())}"
        )
    for boundary in DISTANCES:
        split = partitions(nodes, rotations, distal, boundary)
        check(
            split["all"][0] == costs[UNIFORM].change and split["all"][1] <= costs[UNIFORM].tail, "Partition"
        )
        for k, (total, *far) in split.items():
            avg = sum(far) / (24 * unit)
            print(
                f"   {boundary} km {k:<8} near {(total - far[0]) / unit:+.5f} far {far[0] / unit:+.5f} "
                f"rotated near {total / unit - avg:+.5f} far {avg:+.5f} "
                f"rotated far range {min(far) / unit:+.5f} to {max(far) / unit:+.5f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Show individual cases, exact ratios, weights, cuts and control rotations",
    )
    args = parser.parse_args()
    _, sites, xy, delta, distal, scale, weights, groups = load(audit.ROOT)
    den, by_seed = nearest(sites, xy, delta, weights, groups)
    nodes = [n for group in by_seed.values() for n in group]
    rotations = rotate_distances(nodes, sites, xy, den)
    print(
        len(nodes), "distinct layout and node pairs,", int(np.abs(delta).sum()), "discordant classifications"
    )
    print("Farthest active distance (km)", max(sqrt(n.squared / den) for n in nodes))
    print(
        "Smallest absolute log contrast of pulses",
        min(abs(distal[n.layout, n.index]) for n in nodes if n.signs[2]),
    )
    for t in DISTANCES:
        gap = min(abs(sqrt(n.squared / den) - t) for n in nodes)
        sensitivity = np.abs(np.asarray(list(rotations.values())) - t).min()
        print(t, "km minimum gap", gap, "including rotations", sensitivity)
        check(sensitivity > 1e-9, "Near-boundary rotation")
    print("Event minus capped, 32 cm. Negative change favours the event.")
    print("Each set of four uses case, layout, location, then nondecreasing distance.")
    print("First tie for uniform cases, then fixed margins. Worst change at doubling, fixed margins (km2).")
    tables = loss.designs()
    for label, seeds in groups_to_check():
        group = [n for s in seeds for n in by_seed[s]]
        report(label, group, 12 * len(seeds) * scale, den, tables, rotations, distal, args.detail)


if __name__ == "__main__":
    main()
