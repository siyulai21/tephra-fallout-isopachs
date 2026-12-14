"""Verify synthetic paired isopach bounds by enumerating corner mixtures.

The independent calculation works on joint volumes, linear restrictions
and the sign of each difference. It does not use the analytic bounds,
a subset-sum formula or derivatives to test strict inequalities.
"""

import argparse
import sys
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
from random import Random

if __package__:
    from .paired_isopachs import bounds
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paired_isopachs import bounds


def rectangles(edges, cells):
    # Physical masses in common integer units, including the cell areas.
    return [tuple((10 * a * edges[k], 10 * a * edges[k + 1]) for k in (i, j)) for i, j, a in cells]


def corners(rect):
    return [
        tuple((x, y, abs(x - y), 1 << (4 * k + j)) for j, (x, y) in enumerate(sorted(set(product(u, v)))))
        for k, (u, v) in enumerate(rect)
    ]


def templates(rows):
    """Each positive-area row needs one corner and at most two extra overall.

    Each tuple describes a possible positive support. Remove the per-row
    simplex constraints. At most two free weights face two total equations.
    """
    choices = [[tuple(combinations(row, k)) for k in (1, 2, 3)] for row in rows]
    result = [[], [], []]
    for sizes in product(range(3), repeat=len(rows)):
        d = sum(sizes)
        if d > 2:
            continue
        for group in product(*(tab[k] for tab, k in zip(choices, sizes))):
            x, y, c = (sum(r[0][j] for r in group) for j in range(3))
            mask = sum(v[3] for r in group for v in r)
            inc = [(a - r[0][0], b - r[0][1], cost - r[0][2]) for r in group for a, b, cost, _ in r[1:]]
            if d == 0:
                result[0].append((x, y, c, mask))
            if d == 1:
                dx, dy, dc = inc[0]
                result[1].append((x, y, c, mask, dx, dy, dc))
            if d == 2:
                (ax, ay, ac), (bx, by, bc) = inc
                det = ax * by - ay * bx
                if det < 0:
                    ax, ay, ac, bx, by, bc = bx, by, bc, ax, ay, ac
                if det:
                    result[2].append((x, y, c, mask, ax, ay, ac, bx, by, bc, abs(det), 2 in sizes))
    return result


def vertices(F, G, templates):
    """A strictly positive support is counted only once, even on boundary totals."""
    out = []
    for x, y, c, mask in templates[0]:
        if x == F and y == G:
            out.append((Q(c), mask))
    for x, y, c, mask, dx, dy, dc in templates[1]:
        u, v = F - x, G - y
        if u * dy != v * dx:
            continue
        numerator, denominator = (u, dx) if dx else (v, dy)
        if denominator < 0:
            numerator, denominator = -numerator, -denominator
        if 0 < numerator < denominator:
            out.append((Q(c * denominator + dc * numerator, denominator), mask))
    for x, y, c, mask, ax, ay, ac, bx, by, bc, det, triple in templates[2]:
        u, v = F - x, G - y
        a, b = u * by - v * bx, v * ax - u * ay
        if 0 < a < det and 0 < b < det and (not triple or a + b < det):
            out.append((Q(c * det + a * ac + b * bc, det), mask))
    assert out
    return out


def support(rect, rows, edges, cells, rule):
    strict = rule == ">"
    signs, parts, gaps = [], [], []
    for box, row, (i, j, _) in zip(rect, rows, cells):
        slack = []
        for axis, index in enumerate((i, j)):
            is_open = index > 0 if strict else index < len(edges) - 2
            if is_open:
                edge = box[axis][0 if strict else 1]
                slack.append(sum(v[3] for v in row if v[axis] != edge))
        signs.append(sorted({sum(bit for x, y, c, bit in row if s * (x - y) >= 0) for s in (-1, 1)} - {0}))
        for eligible in signs[-1]:
            parts.append((eligible, tuple(eligible & need for need in slack)))
        gaps.extend(slack)
    patterns = [sum(v) for v in product(*signs)]
    return parts, patterns, gaps


def attainable(face, parts):
    """Pool all optimal vertices, pruning any sign part lacking required slack."""
    live = list(face)
    while live:
        union = 0
        for bits in live:
            union |= bits
        usable = 0
        for eligible, needs in parts:
            if all(union & need for need in needs):
                usable |= eligible
        keep = [m for m in live if m & usable == m]
        if len(keep) == len(live):
            return True
        live = keep
    return False


def oracle(F, G, points, contract):
    parts, patterns, slack = contract
    vals = min(c for c, m in points), max(c for c, m in points)
    flags = tuple(attainable([m for c, m in points if c == z], parts) for z in vals)
    area = tuple(z / (F + G) for z in vals) + flags
    pixel = []
    for pattern in patterns:
        using = [(c, b) for c, b in points if (b & pattern) == b]
        if not using:
            continue
        endpoints = min(c for c, b in using), max(c for c, b in using)
        for z in endpoints:
            bits = 0
            for c, b in using:
                if c == z:
                    bits |= b
            pixel.append((z, all(bits & need for need in slack)))
    assert pixel
    vals = min(z for z, p in pixel), max(z for z, p in pixel)
    pp = tuple(z / (F + G) for z in vals) + tuple((z, True) in pixel for z in vals)
    assert area[0] == pp[0] and area[1] >= pp[1] and area[2] == pp[2]
    return area, pp


def valid(F, G, rect, cells, edges, rule):
    if min(F, G) < 0 or F + G <= 0:
        return False
    for d, V in enumerate((F, G)):
        floor = sum(r[d][0] for r in rect)
        ceiling = sum(r[d][1] for r in rect)
        if not floor <= V <= ceiling:
            return False
        if rule == ">":
            if any(c[d] > 0 and r[d][0] == r[d][1] for c, r in zip(cells, rect)):
                return False
            if floor == V and any(c[d] > 0 for c in cells):
                return False
        if rule == ">=" and ceiling == V and any(c[d] < len(edges) - 2 for c in cells):
            return False
    return True


def encoded(edges, cells, F, G):
    # Scale all depths by 1/7 and areas by 1/11. The oracle works in
    # tenths of the original mass unit, so the totals below divide by 770.
    return ([str(Q(t, 7)) for t in edges], [(i, j, Q(a, 11)) for i, j, a in cells], Q(F, 770), str(Q(G, 770)))


def trial(edges, cells, pairs, stats):
    rect = rectangles(edges, cells)
    rows = corners(rect)
    lp = templates(rows)
    tests = {rule: support(rect, rows, edges, cells, rule) for rule in (">=", ">")}
    stats["geometries"] += 1
    for F, G in pairs:
        points = None
        for rule in (">=", ">"):
            good = valid(F, G, rect, cells, edges, rule)
            if good:
                if points is None:
                    points = vertices(F, G, lp)
                    stats["LP vertices"] += len(points)
                    stats["LP slices"] += 1
                area, pix = oracle(F, G, points, tests[rule])
                stats["feasible " + rule] += 1
                stats["unequal pairs"] += int(F != G)
                stats["one zero"] += int(min(F, G) == 0)
                stats["different pixel supremum"] += int(area[1] > pix[1])
                stats["excluded infimum"] += int(not area[2])
                stats["excluded area supremum"] += int(not area[3])
                stats["excluded pixel supremum"] += int(not pix[3])
                stats["attainment only discrepancy"] += int(area[1] == pix[1] and area[3] != pix[3])
            else:
                stats["incompatible " + rule] += 1
            for mode in ("area", "pixels"):
                args = encoded(edges, cells, F, G)
                try:
                    res = bounds(*args, mode=mode, rule=rule)
                except ValueError:
                    assert not good, (edges, cells, F, G, mode, rule)
                else:
                    assert good, ("accepted excluded case", edges, cells, F, G, mode, rule)
                    target = area if mode == "area" else pix
                    got = (res.lower, res.upper, res.lower_attained, res.upper_attained)
                    assert got == target, (edges, cells, F, G, mode, rule, got, target)
                stats["function checks"] += 1


def trials(quick=False):
    stats = Counter()
    grids = [
        ((0, 2), (1, 3)),
        ((0, 2, 2), (2, 3)),
        ((0, 1, 2), (1, 1)),
        ((0, 1, 4), (3, 1)),
        ((0, 1, 3, 4), (1, 2, 3)),
        ((0, 1, 3, 3), (5, 2, 3)),
        ((0, 1, 2, 4, 8), (1, 3)),
    ]
    if quick:
        grids = grids[:4]
    for edges, areas in grids:
        cells = list(product(range(len(edges) - 1), repeat=2))
        for labels in combinations_with_replacement(cells, len(areas)):
            model = [(i, j, a) for (i, j), a in zip(labels, areas)]
            rect = rectangles(edges, model)

            def menu(d):
                low, high = [sum(r[d][q] for r in rect) for q in (0, 1)]
                return low, low + 1, (low + high) // 2, high - 1, high

            u, v = menu(0), menu(1)
            pairs = sorted(set(product(u, v)) | {(u[0] - 1, v[2]), (u[2], v[-1] + 1)})
            trial(edges, model, pairs, stats)
    if not quick:
        special = [
            ((0, 1, 2), [(0, 0, 1), (1, 1, 1)], [(21, 16), (16, 21), (19, 24), (24, 19)]),
            ((0, 2, 4, 8), [(0, 1, 1), (1, 2, 1), (2, 2, 1)], [(120, 120), (115, 129)]),
            (
                (0, 1, 2, 4, 8),
                [(1, 1, 1), (0, 0, 2), (2, 2, 1), (3, 3, 1)],
                [(122, 116), (144, 116), (133, 151)],
            ),
            ((0, 1, 2, 4, 8), [(0, 2, 1), (1, 0, 2), (3, 3, 3), (0, 0, 5)], [(216, 214), (208, 232)]),
            ((0, 1, 2, 4, 4), [(3, 3, 1), (1, 3, 4), (2, 2, 2), (3, 1, 3)], [(260, 260), (253, 249)]),
        ]
        for args in special:
            trial(*args, stats)
    return stats


def extra():
    rng = Random(7321891)
    stats = Counter()
    for z, n in enumerate([3] * 30 + [4] * 45 + [5] * 6):
        k = rng.randint(2, 6)
        edges = [0]
        for _ in range(k):
            edges.append(edges[-1] + rng.randint(1, 13))
        edges.append(edges[-1] + (0 if z % 7 == 0 else rng.randint(1, 19)))
        model = []
        for p in range(n):
            i = rng.randint(0, k)
            j = i if p < 2 and z % 2 else rng.randint(0, k)
            model.append((i, j, rng.choice([1, 2, 3, 7, 11, 37])))
        rect = rectangles(edges, model)
        x, y = [[sum(r[d][j] for r in rect) for j in (0, 1)] for d in (0, 1)]
        pairs = {(rng.randint(*x), rng.randint(*y)) for _ in range(3)}
        pairs.update([(x[0], rng.randint(*y)), (rng.randint(*x), y[1])])
        trial(edges, model, sorted(pairs), stats)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run only small two-cell controls")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for the independent checks")
    stats = trials(args.quick)
    if not args.quick:
        stats.update(extra())
        assert (stats["geometries"], stats["function checks"], stats["LP vertices"]) == (583, 54236, 124547)
        assert (stats["different pixel supremum"], stats["attainment only discrepancy"]) == (922, 35)
    for k, v in sorted(stats.items()):
        print(k, v)
    print("Independent corner checks passed")


if __name__ == "__main__":
    main()
