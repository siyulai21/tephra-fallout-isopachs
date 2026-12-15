"""Sensitivity of artificial saturation footprints to loss and case weights.

Run with python -IS benchmarks/wrapped_angular/lattice_loss.py.
Uses only the standard library. The archived integer areas preserve the
exact values at four thresholds. This exploratory analysis does not
change the registered primary comparisons.
"""

import argparse
import csv
from fractions import Fraction as Q
from hashlib import sha256
import io
from itertools import product
from math import lcm
from pathlib import Path
import sys
from typing import NamedTuple

if not __package__:  # Also for a small handover run with -IS.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ordinal_audit as audit
else:
    from . import ordinal_audit as audit

ARMS, BLOCKS, LEVELS, SEEDS = audit.ARMS, audit.BLOCKS, audit.LEVELS, audit.SEEDS
SHAPES, LAYOUTS = audit.SHAPES, audit.LAYOUTS
Area, mean, aggregate, check, sign = audit.Area, audit.mean, audit.aggregate, audit.check, audit.sign
DIGEST = "4ee7768a2f8f4ce69b97f7bf246315add83941299a118d2976e7fff80a9d12f8"
HEADER = ["case", "seed", "cm", "power", "truth", *(a + "_" + t for a in ARMS for t in ("extra", "missed"))]


def order():
    for b in BLOCKS:
        for seeds in SEEDS.values():
            for seed in seeds:
                for level in LEVELS:
                    yield b, seed, level


def area_rows(scores):
    """Lossless summary of grid areas. No rounding of weights or overlaps."""
    dst = io.StringIO()
    write = csv.writer(dst, lineterminator="\n").writerow
    write(HEADER)
    for b, seed, level in order():
        block = scores[b, seed]
        truth = block[ARMS[0], level].hit + block[ARMS[0], level].missed
        check(
            all(block[a, level].hit + block[a, level].missed == truth for a in ARMS),
            "Inconsistent truth area",
        )
        values = [truth, *(v for a in ARMS for v in block[a, level][1:])]
        mul = max(x.denominator for x in values)
        power = mul.bit_length() - 1
        check(2**power == mul and all(mul % x.denominator == 0 for x in values), "Non-dyadic area")
        write([b, seed, f"{level:g}", power, *(int(x * mul) for x in values)])
    return dst.getvalue().encode("ascii")


def decode(raw):
    """Reconstruct the exact areas for every arm, level, grid and deposit."""
    rows = csv.reader(io.StringIO(raw.decode("ascii")), strict=True)
    check(next(rows, None) == HEADER, "Area columns")
    scores = {}
    for (b, seed, level), row in zip(order(), rows, strict=True):
        check(len(row) == len(HEADER) and row[:3] == [b, str(seed), f"{level:g}"], "Area row or order")
        power = int(row[3])
        check(0 <= power <= 128, "Area scale")
        truth, *errors = (Q(int(entry), 2**power) for entry in row[4:])
        check(truth > 0 and min(errors) >= 0 and max(errors[1::2]) <= truth, "Area bounds")
        block = scores.setdefault((b, seed), {})
        for arm, fp, fn in zip(ARMS, errors[::2], errors[1::2], strict=True):
            block[arm, level] = Area(truth - fn, fp, fn)
    check(area_rows(scores) == raw, "Noncanonical representation")
    return scores


def read(root=audit.ROOT, verify_archive=False):
    path = root / "areas.csv"
    check(
        path.stat().st_size == 162122 and sha256(raw := path.read_bytes()).hexdigest() == DIGEST,
        "Unexpected edition of areas.csv",
    )
    scores = decode(raw)
    if verify_archive:
        source = audit.read_archive(root)
        audit.verify(root, source)
        check(area_rows(source) == raw and scores == source, "Area reconstruction")
    return scores


def dot(weights, values):
    return sum(x * y for x, y in zip(weights, values, strict=True))


def tie(values):
    """Minimum total variation from equal weights to a zero mean and a witness."""
    v = tuple(map(Q, values))
    d = mean(v)
    s = sign(d)
    n = len(v)
    w = [Q(1, n)] * n
    if not d:
        return Q(0), tuple(w)
    y = [x * s for x in v]
    a = y.index(min(y))
    if y[a] > 0:
        return None
    debt = abs(d)
    for i in sorted(range(n), key=y.__getitem__, reverse=True):
        if y[i] == y[a]:
            break
        moved = min(w[i], debt / (y[i] - y[a]))
        w[i] -= moved
        w[a] += moved
        debt -= moved * (y[i] - y[a])
        if not debt:
            break
    check(not debt and sum(w) == 1 and min(w) >= 0 and dot(w, v) == 0, "Invalid tie")
    return sum(abs(x - Q(1, n)) for x in w) / 2, tuple(w)


def designs():
    """Integer tables in shape-major order, with all original margins fixed."""
    rows = [r for r in product(range(4), repeat=3) if sum(r) == 3]
    return tuple(
        sum(t, ()) for t in product(rows, repeat=4) if all(sum(col) == 4 for col in zip(*t, strict=True))
    )


def scaled(values, designs):
    """Align denominators once. Contrast ratios need not be dyadic."""
    q = tuple(map(Q, values))
    den = lcm(*(x.denominator for x in q))
    coeff = [x.numerator * (den // x.denominator) for x in q]
    return [dot(t, coeff) for t in designs], den * len(q)


def scores_of_tables(values, tables):
    nums, den = scaled(values, tables)
    return [Q(x, den) for x in nums]


def extremes(values, designs):
    out, den = scaled(values, designs)
    m = out.index(min(out))
    n = out.index(max(out))
    return Q(out[m], den), Q(out[n], den), designs[m], designs[n]


def margin_tie(values, tables):
    """Exact least TV to a tie with the four shape and three layout shares fixed.

    In each orthant about the all-ones table, TV is linear and the cell
    bounds are integers. Vertices are integral. At a fixed TV retain the
    vertex with the largest gain toward zero. One tie constraint requires
    at most two such vertices. Mixing cannot raise the interpolated TV.
    """
    values = tuple(map(Q, values))
    d = sign(mean(values))
    n = len(values)
    if not d:
        return Q(0), (Q(1, n),) * n
    best = {}
    for t, value in zip(tables, scaled(values, tables)[0], strict=True):
        k = t.count(0)
        best[k] = min(best.get(k, (d * value, t)), (d * value, t))
    candidates = []
    for i, (a, s) in best.items():
        for j, (b, t) in best.items():
            if a > 0 and b <= 0 and i < j:
                p = Q(a, a - b)
                candidates.append((Q(i, n) + p * Q(j - i, n), p, s, t))
    if not candidates:
        return None
    cost, p, s, t = min(candidates)
    w = tuple((x + p * (y - x)) / n for x, y in zip(s, t, strict=True))
    check(
        dot(w, values) == 0 and sum(w) == 1 and sum(abs(x - Q(1, n)) for x in w) == 2 * cost, "Fixed margins"
    )
    return cost, w


def paired_witness(scores, tables):
    """Certify the best worst pair for the 1 cm comparison with fixed shares.

    The active pairs and weights were discovered by an exploratory LP.
    Check the resulting lower and upper bounds using exact arithmetic only.
    """

    def matrix(level):
        return [
            scores_of_tables(
                [aggregate(scores, "capped", level, seeds[i : i + 2], [b])[0] for b in BLOCKS], tables
            )
            for seeds in list(SEEDS.values())[1:]
            for i in range(0, len(seeds), 2)
        ]

    pairs = matrix(1)
    rows = list(zip(*pairs, strict=True))
    t = (0, 2, 1, 1, 2, 0, 0, 0, 3, 3, 0, 0)
    u = (0, 3, 0, 1, 1, 1, 0, 0, 3, 3, 0, 0)
    a = rows[tables.index(t)]
    b = rows[tables.index(u)]
    # Equalize the scores on the first and fourth coarse-grid pairs.
    den = (a[3] - a[0]) + (b[0] - b[3])
    p = (a[3] - a[0]) / den
    q = (a[3] - b[3]) / den
    check(0 <= p <= 1 and 0 <= q <= 1, "Nonconvex witness")
    at = [x + p * (y - x) for x, y in zip(a, b, strict=True)]
    # The smallest of 8 values never exceeds q times score one
    # plus (1-q) times score four. Maximize this bound at a vertex.
    bound = max(q * x[0] + (1 - q) * x[3] for x in rows)
    check(min(at) == at[0] == at[3] == bound < 0, "Minimax certificate")
    both = [x for x in rows if min(mean(x[:4]), mean(x[4:])) > 0]
    outer = matrix(32)
    return dict(
        table=t,
        other=u,
        p=p,
        q=q,
        best=bound,
        values=at,
        n=len(both),
        pair_max=[max(x) for x in pairs],
        min32=min(map(min, outer)),
    )


def wins(lines):
    """Nonnegative r with fn + r fp < 0 for every line. Bounds include flags."""
    lo, closed = Q(0), True
    hi = None
    for fp, fn in lines:
        fp, fn = Q(fp), Q(fn)
        if fp > 0:
            v = -fn / fp
            if hi is None or v < hi:
                hi = v
        elif fp < 0:
            v = -fn / fp
            if v >= lo:
                lo, closed = v, False
        elif fn >= 0:
            return None
    if hi is not None and hi <= lo:
        return None
    return lo, closed, hi


def pretty(window):
    if window is None:
        return "none"
    lo, closed, hi = window
    return (
        ("[" if closed else "(") + f"{float(lo):.6f}," + ("inf" if hi is None else f"{float(hi):.6f}") + ")"
    )


def subsets():
    # Drop a complete shape or layout, or retain just a shape or layout.
    for part in (*SHAPES, *map(str, LAYOUTS)):
        inside = [b for b in BLOCKS if part in b.split("-")]
        yield "except " + part, tuple(b for b in BLOCKS if b not in inside)
        yield "only " + part, tuple(inside)


def statistics(scores, arm, level, scheme, tables):
    seeds = SEEDS[scheme]
    blocks = [aggregate(scores, arm, level, seeds, [b]) for b in BLOCKS]
    iou, pool, fp, fn = aggregate(scores, arm, level, seeds)
    improvements, _, xp, xn = zip(*blocks, strict=True)
    check((mean(improvements), mean(xp), mean(xn)) == (iou, fp, fn), "Pairing")
    pairs = [aggregate(scores, arm, level, seeds[i : i + 2]) for i in range(0, len(seeds), 2)]
    effects = {name: aggregate(scores, arm, level, seeds, sel) for name, sel in subsets()}
    conditional = list(zip(scores_of_tables(xp, tables), scores_of_tables(xn, tables), strict=True))
    return dict(
        arm=arm,
        level=level,
        scheme=scheme,
        iou=iou,
        pooled=pool,
        fp=fp,
        fn=fn,
        equal=wins([(fp, fn)]),
        pair=wins([r[2:] for r in pairs]),
        blocks=wins(zip(xp, xn, strict=True)),
        fixed=wins(conditional),
        fixed_iou=extremes(improvements, tables),
        zero=tie(improvements),
        fixed_tie=margin_tie(improvements, tables),
        pairs=pairs,
        effects=effects,
        cases=blocks,
        ranges={
            r: (min(f * r + n for f, n in conditional), max(f * r + n for f, n in conditional))
            for r in (0, 1, 10)
        },
    )


def describe(x, details=False):
    def f(a):
        return f"{float(a):+.6f}"

    def seq(vals):
        return " ".join(map(f, vals))

    label = f"{x['arm']:<10} {x['level']:4g} {x['scheme']:<11}"
    tie_at = "impossible" if x["zero"] is None else f(x["zero"][0])
    fixed = "impossible" if x["fixed_tie"] is None else f(x["fixed_tie"][0])
    low, high, m, n = x["fixed_iou"]
    print(
        label,
        seq((x["iou"], x["pooled"], low, high)),
        tie_at,
        fixed,
        f"{float(x['fp']):+.2f} {float(x['fn']):+.2f}",
        *(pretty(x[t]) for t in ("equal", "pair", "fixed", "blocks")),
    )
    if not details:
        return
    print("  minimum and maximum tables (integer units of 1/12)", m, n)
    if x["zero"] is not None:
        print("  zero witness", seq(x["zero"][1]))
    if x["fixed_tie"] is not None:
        print("  margin-preserving tie", seq(x["fixed_tie"][1]))
    for r, bounds in x["ranges"].items():
        print(f"  r={r}   mean loss {f(x['fn'] + r * x['fp'])}   margin-preserving range {seq(bounds)}")
    for i, row in enumerate(x["pairs"]):
        print("  shift pair", i + 1, seq(row), pretty(wins([row[2:]])))
    for k, row in x["effects"].items():
        print(" ", k, seq(row), pretty(wins([row[2:]])))
    for k, row in zip(BLOCKS, x["cases"], strict=True):
        print(" ", k, seq(row), pretty(wins([row[2:]])))


class Crossing(NamedTuple):
    change: Q
    by_level: Q
    event: Q
    other: Q
    fp: Q
    fn: Q

    @property
    def pooled(self):
        return self.event - self.other

    @property
    def cost(self):
        return self.fp + self.fn


COUNTS = (Q(1),) * len(LEVELS)
WIDTHS = tuple(Q(v) - Q(u) for u, v in zip((0, *LEVELS[:-1]), LEVELS, strict=True))


def crossings(scores, arm, seeds, increments=COUNTS, blocks=BLOCKS):
    """Mean overlap vs pooled overlap vs additive area costs on an ordinal scale.

    Sum level-crossing areas within a map. Then average over blocks and
    shifts. A location may cross more than one level.
    """
    widths = tuple(map(Q, increments))
    check(len(widths) == len(LEVELS) and min(widths) >= 0 and sum(widths) > 0, "Level weights")
    entries = [
        (scores[b, k], level, w)
        for b in blocks
        for k in seeds
        for level, w in zip(LEVELS, widths, strict=True)
    ]
    n = len(blocks) * len(seeds)

    def total(which):
        masses = [tuple(q * w for q in row[which, level]) for row, level, w in entries]
        return Area(*(sum(col) / n for col in zip(*masses, strict=True)))

    x = total(ARMS[0])
    y = total(arm)
    check(x.hit + x.missed == y.hit + y.missed, "Joint truth")
    change = sum(w * (row[ARMS[0], level].iou - row[arm, level].iou) for row, level, w in entries) / (
        n * sum(widths)
    )
    # Pool within each level before combining. This intermediate step
    # isolates the effect of also pooling between levels.
    by_level = sum(
        w * aggregate(scores, arm, level, seeds, blocks)[1]
        for level, w in zip(LEVELS, widths, strict=True)
        if w
    ) / sum(widths)
    out = Crossing(change, by_level, x.iou, y.iou, x.extra - y.extra, x.missed - y.missed)
    # The pooled ratio uses a particular cost for excess area.
    check(out.pooled * x.union == -out.fn - y.iou * out.fp, "Pooled identity")
    return out


def share_lines(scores, arm, level, seeds, tables):
    # Simultaneous limits on reweighting of the twelve cases.
    rows = [aggregate(scores, arm, level, seeds, (b,)) for b in BLOCKS]
    return tuple(
        zip(*(scores_of_tables(row, tables) for row in zip(*[r[2:] for r in rows], strict=True)), strict=True)
    )


def fresh_pairs():
    return tuple(seeds[i : i + 2] for seeds in list(SEEDS.values())[1:] for i in range(0, len(seeds), 2))


def robust(scores, arm, level, tables):
    lines = [r for seeds in fresh_pairs() for r in share_lines(scores, arm, level, seeds, tables)]
    return wins(lines), min(fp + fn for fp, fn in lines), max(fp + fn for fp, fn in lines)


def show_joint(comparator, label, x):
    print(
        f"{comparator:<10} {label:<18} {float(x.change):+.6f} {float(x.by_level):+.6f} "
        f"{float(x.event):.6f} {float(x.other):.6f} {float(x.pooled):+.6f} "
        f"{float(x.fp):+.2f} {float(x.fn):+.2f} {float(x.cost):+.2f} {pretty(wins([(x.fp, x.fn)]))}"
    )


def extras(scores, tables, details):
    print("All eight new shift pairs and all fixed-margin weights simultaneously")
    print("Comparator cm  r range  /  smallest and largest change at equal cost, km2")
    for arm in ARMS[1:]:
        for level in LEVELS:
            window, lo, hi = robust(scores, arm, level, tables)
            print(f"{arm:<10} {level:4g}  {pretty(window):<23} {float(lo):+.2f} {float(hi):+.2f}")
    print(
        "Four levels. Mean IoU change, after pooling within level, pooled across levels (event, other, change), "
        "then changes in extra, missed and total area cost and r range."
    )
    for name, weights in (("Crossings (km2 summed over levels)", COUNTS), ("Depth steps (cm km2)", WIDTHS)):
        print(name)
        for arm in ARMS[1:]:
            for scheme, seeds in SEEDS.items():
                show_joint(arm, scheme, crossings(scores, arm, seeds, weights))
                if details and scheme != "sobol2048":
                    for i in range(0, len(seeds), 2):
                        show_joint(
                            arm,
                            f"{scheme} pair {1 + i // 2}",
                            crossings(scores, arm, seeds[i : i + 2], weights),
                        )


class Margin(NamedTuple):
    """Area change and range of the area where only the event forecast errs."""

    change: Q
    low: Q
    high: Q


def marginal(event, capped):
    """Use only a single threshold. No information on co-location of errors.

    Outside the truth, allow an arbitrarily large domain. Inside, the
    event-only misses cannot cover more than the capped hits.
    """
    check(all(a >= 0 for a in event + capped), "Area")
    check(event.hit + event.missed == capped.hit + capped.missed, "Common truth")
    fp, fn = event.extra - capped.extra, event.missed - capped.missed
    return Margin(fp + fn, max(fp, 0) + max(fn, 0), event.extra + min(event.missed, capped.hit))


def area_limits(scores, seeds):
    out = []
    for b in BLOCKS:
        xs = [marginal(scores[b, k]["censored", 32], scores[b, k]["capped", 32]) for k in seeds]
        out.append(Margin(*map(mean, zip(*xs, strict=True))))
    return out


def change_at_tie(total, slope):
    """Smallest R >= 1 allowing a loss tie or worse. None means no finite R."""
    check(slope >= 0, "Negative penalty slope")
    if total >= 0:
        return Q(1)
    return 1 - Q(total, slope) if slope else None


def area_window(rows, tables):
    """Range for the first tie if each case can target its own mistakes."""
    d, lo, hi = [scores_of_tables(col, tables) for col in zip(*rows, strict=True)]
    check(all(0 <= x <= y for x, y in zip(lo, hi, strict=True)), "Bad area limits")

    def worst(slopes):
        pairs = [(change_at_tie(x, s), w) for w, x, s in zip(tables, d, slopes, strict=True)]
        return min((p for p in pairs if p[0] is not None), default=(None, ()))

    return worst(hi), worst(lo)


def additive_extrema(scores, seeds, increments, tables):
    costs = []
    for b in BLOCKS:
        change = sum(
            w * marginal(scores[b, k]["censored", level], scores[b, k]["capped", level]).change
            for k in seeds
            for level, w in zip(LEVELS, increments, strict=True)
        )
        costs.append(change / len(seeds))
    return extremes(costs, tables)


def sensitivities(scores, tables, details=False):
    """Exploratory stress tests with the artificial event vs capped-point comparison."""
    fresh = tuple((k,) for k in audit.SHIFTS)
    pairs = fresh_pairs()
    uniform = ((1,) * len(BLOCKS),)
    checks = [("old pair", (SEEDS["sobol2048"],)), ("individual", fresh), ("pairs", pairs)]
    checks.extend((key, (seeds,)) for key, seeds in list(SEEDS.items())[1:])

    print("First 32 cm spatial tie, lower and upper limits from areas alone")
    print("Group   equal weights   fixed margins   extra/missed price limit   worst depth error change")
    for name, group in checks:
        windows = []
        prices = []
        depth = []
        for seeds in group:
            rows = area_limits(scores, seeds)
            windows.append(tuple((*p, seeds[0]) for t in (uniform, tables) for p in area_window(rows, t)))
            for t, (p, n) in zip(tables, share_lines(scores, "capped", 32, seeds, tables), strict=True):
                check(p + n < 0, "Equal-price comparison")
                if p > 0:
                    prices.append((-n / p, t, seeds[0]))
            _, high, _, table = additive_extrema(scores, seeds, WIDTHS, tables)
            depth.append((high, table, seeds[0]))
        limits = [min(a for a in col if a[0] is not None) for col in zip(*windows, strict=True)]
        results = [*limits, min(prices), max(depth)]
        print(f"{name:<14}", *(f"{float(v):.9f}" for v, _, _ in results))
        if details:
            for label, (v, t, k) in zip(
                ("equal low", "equal high", "fixed low", "fixed high", "price", "depth"), results, strict=True
            ):
                print("  ", label, k, t, v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=audit.ROOT, help="Directory with areas.csv")
    parser.add_argument(
        "--verify-archive",
        action="store_true",
        help="Also rebuild the areas from ordinal.zip and verify the original contrasts",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="Show case and deletion results, loss bounds and weight witnesses",
    )
    parser.add_argument(
        "--spatial",
        action="store_true",
        help="Bound the effect of spatial penalties with the area table alone and test isolated shifts",
    )
    args = parser.parse_args()
    scores = read(args.root, args.verify_archive)
    if args.verify_archive:
        print("Exact areas from ordinal archive agree. Published comparisons pass tolerance and sign checks.")
    tables = designs()
    check(len(tables) == 415, "Margin design count")
    if args.spatial:
        sensitivities(scores, tables, args.detail)
        return
    print("Exploratory. Event minus comparator. Positive overlap or negative loss favours event.")
    print(
        "Comparator cm grid     mean IoU  pooled IoU  minimum  maximum  TV to tie free / fixed   false alarm km2  missed km2"
    )
    print("Then r ranges for lower loss at equal weights, all pairs, all fixed margins and all cases.")
    print("Detailed rows show mean and pooled IoU changes, extra and missed areas, then r range.")
    joint = paired_witness(scores, tables)
    print("1 cm integer tables with both resolution means positive", joint["n"])
    print(
        "1 cm maximum achievable minimum pair change",
        f"{float(joint['best']):+.10f}",
        "primal / dual mixture fractions",
        float(joint["p"]),
        float(joint["q"]),
    )
    print("1 cm changes at optimum", *(f"{float(v):+.8f}" for v in joint["values"]))
    print("32 cm minimum over pairs and admissible weights", float(joint["min32"]))
    if args.detail:
        print("1 cm minimax tables", joint["table"], joint["other"])
    for arm in ARMS[1:]:
        for level in LEVELS:
            for scheme in SEEDS:
                describe(statistics(scores, arm, level, scheme, tables), args.detail)
    extras(scores, tables, args.detail)


if __name__ == "__main__":
    main()
