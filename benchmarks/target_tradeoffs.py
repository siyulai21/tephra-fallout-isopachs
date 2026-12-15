"""Decide if a single set of held depth edits can improve two forecast comparisons.

The same station can favour increasing its target in one test and
decreasing it in the other. Solutions return squared depth multipliers.
Products, limits and witnesses are exact for rational inputs.
"""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt, prod

if __package__:
    from .target_robustness import Pair, positive
else:
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from target_robustness import Pair, positive


def _check(left, right):
    for mask in (left, right):
        if not isinstance(mask, Mapping) or not mask:
            raise ValueError("Two nonempty station maps are required")
        for label, row in mask.items():
            if not isinstance(label, str) or not label or label.strip() != label or not isinstance(row, Pair):
                raise ValueError("Map nonempty station codes to paired forecasts")
    for key in left.keys() & right.keys():
        if left[key].target != right[key].target:
            raise ValueError("The same station must have the same held depth")
    return sorted(left.keys() | right.keys())


def products(left, right, squared):
    """Rescore the two samples at rational squared scales, without extracting roots."""
    names = _check(left, right)
    if not isinstance(squared, Mapping) or set(squared).difference(names):
        raise ValueError("Unknown station or invalid witness")

    def ratio(name, row):
        yy = positive(squared.get(name, 1)) * row.target**2
        return row.before * max(row.after**2, yy) / (row.after * max(row.before**2, yy))

    return tuple(prod(ratio(k, v) for k, v in mask.items()) for mask in (left, right))


@dataclass(frozen=True)
class _Movement:
    # Squared scale at the smallest first gain, its direction, and the
    # multiplicative range of that gain on a trade. Zero direction is fixed.
    name: str
    start: F
    direction: int
    span: F


@dataclass(frozen=True)
class _Option:
    """Dominate exactly the positive requirements x<=u, y<=v, xy<=w."""

    u: F
    v: F
    w: F
    moves: tuple

    def extend(self, other):
        return _Option(self.u * other.u, self.v * other.v, self.w * other.w, self.moves + other.moves)


_ONE = _Option(F(1), F(1), F(1), ())


def _prune(options):
    """Keep a witness for each maximal triple in O(m log m) comparisons.

    Sort by decreasing u, then v, then w. A Fenwick tree indexed by
    descending v stores the largest w so far at a v at least as large.
    """
    options = list(options)
    # Equal v share an index. Unused ranks are harmless. Binary search
    # avoids relying on how well arbitrary exact fractions hash.
    values = sorted(p.v for p in options)
    best = [F(0)] * (len(values) + 1)
    result = []
    for p in sorted(options, key=lambda t: (t.u, t.v, t.w), reverse=True):
        rank = len(values) - bisect_left(values, p.v)
        i = rank
        while i and best[i] < p.w:
            i -= i & -i
        if i:
            continue
        result.append(p)
        i = rank
        while i < len(best):
            best[i] = max(best[i], p.w)
            i += i & -i
    return result


def _choices(name, a, b, factor):
    # For unbounded scales both tails are constant beyond the outer knots.
    knots = set()
    for row in (a, b):
        if row is not None:
            knots.update((row.before / row.target, row.after / row.target))
    if factor is not None:
        knots = {s for s in knots if 1 / factor <= s <= factor} | {1 / factor, factor}

    def gain(row, s):
        return F(1) if row is None else row.ratio() / row.ratio(s)

    points = [(gain(a, s), gain(b, s), s) for s in sorted(knots)]
    choices = []
    for x, y, s in points:
        # Every monotone segment without a trade is dominated by a knot.
        if max(x, y) > 1:
            choices.append(_Option(x, y, x * y, (_Movement(name, s * s, 0, F(1)),)))
    for first, last in zip(points, points[1:]):
        (x, y, s), (u, z, t) = sorted((first, last))
        if x < u and y > z:
            if x * y != u * z or u / x != max(t / s, s / t) ** 2:
                raise ArithmeticError("Unresolved change of slope")
            if max(u, y) > 1:
                move = _Movement(name, s * s, 1 if t > s else -1, u / x)
                choices.append(_Option(u, y, x * y, (move,)))
    return _prune(choices)


def _square(x):
    return isqrt(x.numerator) ** 2 == x.numerator and isqrt(x.denominator) ** 2 == x.denominator


def _interior_square(lo, hi):
    """Find a square of a rational strictly between two positive rationals."""
    # sqrt(hi) + sqrt(lo) <= 2*max(hi, 1). Make the grid finer than
    # sqrt(hi)-sqrt(lo), then take the first grid point above sqrt(lo).
    scale = 2 * max(hi, F(1)) / (hi - lo)
    d = 1 << (scale.numerator // scale.denominator).bit_length()
    n = isqrt((lo.numerator * d * d) // lo.denominator) + 1
    return F(n, d) ** 2


def _witness(option, thresholds, strict, rational_only):
    a, b = thresholds
    u, v, w = option.u, option.v, option.w
    if u < a or v < b or w < a * b:
        return None
    if strict and (u == a or v == b or w == a * b):
        return None
    lo, hi = max(a, w / v), min(u, w / b)
    if lo == hi:
        if rational_only and not _square(lo):
            return None
        goal = lo
    else:
        goal = _interior_square(lo, hi)

    # Starting at first gain w/v, move to the opposite endpoint one
    # site at a time until the desired gain is met. At most one trade
    # stops in its interior. Each factor scales a SQUARED depth.
    extra = goal * v / w
    edits = {}
    for move in option.moves:
        factor = min(extra, move.span)
        value = move.start * factor**move.direction
        if value != 1:
            edits[move.name] = value
        extra /= factor
    if extra != 1:
        raise ArithmeticError("Unattained gain")
    return edits


def _search(groups, thresholds, budget, strict, rational_only, limit):
    # Independent upper bounds are useful only for proving infeasibility.
    a, b = thresholds
    for field, need in (("u", a), ("v", b), ("w", a * b)):
        maxima = [max(getattr(p, field) for p in group) for group in groups]
        bound = prod(sorted((x for x in maxima if x > 1), reverse=True)[:budget], start=F(1))
        if bound < need or (strict and bound == need):
            return 0, None

    if all(len(g) == 1 and g[0].w == 1 and min(g[0].u, g[0].v) >= 1 for g in groups):
        # Every gain interval passes through (1,1). Their union over
        # subsets of size k is itself an interval. Only the growing end
        # on the initially failing side matters. No frontier is needed.
        ordered = sorted((g[0] for g in groups), key=lambda p: p.u if a >= 1 else p.v, reverse=True)
        u = v = F(1)
        for k, option in enumerate(ordered[:budget], 1):
            u *= option.u
            v *= option.v
            if (u > a and v > b) or (not strict and u >= a and v >= b):
                moves = tuple(step for p in ordered[:k] for step in p.moves)
                # A failed rational-only singleton here forces w=ab=1
                # at a nonsquare a for all larger subsets too.
                return k, _witness(_Option(u, v, F(1), moves), thresholds, strict, rational_only)
        return 0, None

    best = None
    states = {0: [_ONE]}
    for choices in groups:
        # Descending count prevents using the same station twice.
        for count in range(min(budget, max(states) + 1), 0, -1):
            candidates = list(states.get(count, ()))
            candidates.extend(p.extend(q) for p in states[count - 1] for q in choices)
            states[count] = _prune(candidates)
            for option in states[count]:
                witness = _witness(option, thresholds, strict, rational_only)
                if witness is not None:
                    best = witness
                    budget = count - 1
                    for key in range(count, max(states) + 1):
                        del states[key]
                    break
        if not budget:
            break
        if sum(map(len, states.values())) > limit:
            raise OverflowError("Exact comparison exceeds the state limit")

    return budget + 1, best


def minimum_edits(left, right, budget=None, *, factor=None, strict=False, rational_only=False, limit=100_000):
    """Return smallest shared replacement witness or None if impossible.

    Keys are station codes, values are exact squared multipliers of the
    held depth. An empty dict means no changes are needed. By default the
    later forecast must tie or win on BOTH masks. With strict=True it
    must win on both. Require rational depths with rational_only=True.
    This does not solve the separate problem of forcing two exact ties.

    The optional factor B bounds each multiplier in [1/B,B]. The limit
    bounds retained nonwinning states after each site. A larger search
    raises OverflowError rather than reporting an unproved result.
    """
    names = _check(left, right)
    if budget is None:
        budget = len(names)
    if type(budget) is not int or not 0 <= budget <= len(names):
        raise ValueError("Invalid change budget")
    if type(limit) is not int or limit < 1:
        raise ValueError("Invalid state limit")
    if type(strict) is not bool or type(rational_only) is not bool:
        raise ValueError("Use boolean options")
    if factor is not None:
        factor = positive(factor)
        if factor < 1:
            raise ValueError("Factor must be at least one")

    thresholds = products(left, right, {})
    if _witness(_ONE, thresholds, strict, rational_only) is not None:
        return {}
    if budget == 0 or factor == 1:
        return None

    groups = [_choices(name, left.get(name), right.get(name), factor) for name in names]
    count, best = _search([g for g in groups if g], thresholds, budget, strict, rational_only, limit)
    if best is not None:
        if len(best) != count or count > budget:
            raise ArithmeticError("Unexpected witness size")
        if factor is not None and any(not 1 / factor**2 <= s <= factor**2 for s in best.values()):
            raise ArithmeticError("Replacement exceeds cap")
        if rational_only and not all(map(_square, best.values())):
            raise ArithmeticError("Irrational witness")
        if any(score > 1 or (strict and score == 1) for score in products(left, right, best)):
            raise ArithmeticError("Witness failed rescoring")
    return best


def _grid(rows, power):
    """Independent finite oracle for powers of two. Work in quarter log units."""
    from itertools import product

    choices = []
    for left, right in rows:

        def error(pair, k):
            if pair is None:
                return 0
            return abs(4 * pair[1] - k) - abs(4 * pair[0] - k)

        choices.append(
            [
                (int(k != 0), error(left, k), error(right, k), k % 4 == 0)
                for k in range(-4 * power, 4 * power + 1)
            ]
        )
    weak = strict = integer = len(rows) + 1
    for sample in product(*choices):
        cost = sum(item[0] for item in sample)
        worse = max(sum(item[j] for item in sample) for j in (1, 2))
        if worse <= 0:
            weak = min(weak, cost)
            if all(item[3] for item in sample):
                integer = min(integer, cost)
            if worse < 0:
                strict = min(strict, cost)
    return weak, min(strict, integer), strict


def check():
    """Cross-check both objectives and rationality on a complete small grid."""
    from itertools import product

    sites = (
        ((0, 1), (1, 0)),
        ((0, 1), (0, -1)),
        ((-1, 1), (0, -2)),
        ((-2, 0), (1, -1)),
        ((0, -2), (0, -1)),
        ((-1, 0), (1, 2)),
        ((1, -2), None),
        (None, (-2, 1)),
        ((0, 0), (0, 0)),
    )
    total = 0
    for first, second, power in product(sites, sites, (0, 1, 2)):
        rows = (first, second)
        mappings = []
        for j in (0, 1):
            mappings.append(
                {
                    str(i): Pair(F(2) ** row[j][0], F(2) ** row[j][1], 1)
                    for i, row in enumerate(rows)
                    if row[j] is not None
                }
            )
        if not all(mappings):
            continue
        weak, rational, strict = _grid(rows, power)
        for both, exact, expected in (
            (False, False, weak),
            (False, True, rational),
            (True, False, strict),
            (True, True, strict),
        ):
            found = minimum_edits(*mappings, factor=2**power, strict=both, rational_only=exact)
            if (len(rows) + 1 if found is None else len(found)) != expected:
                raise AssertionError((rows, power, both, exact, expected, found))
            total += 1
    return total


def main():
    left, right = {"A": Pair(1, 2, 1)}, {"A": Pair(2, 1, 1)}
    tie = minimum_edits(left, right)
    print("Squared scale at the shared tie", tie["A"])
    print("Both strict wins possible", minimum_edits(left, right, strict=True) is not None)
    print("Tie possible with rational depths", minimum_edits(left, right, rational_only=True) is not None)
    print("Exact comparisons verified on the grid", check())


if __name__ == "__main__":
    main()
