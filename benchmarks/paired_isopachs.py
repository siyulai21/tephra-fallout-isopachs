"""Exact discrepancy ranges from paired isopachs, two totals and a finite ceiling.

No field records are read. See docs/methods/paired-isopachs.md for the
observation contract, sharpness proof and limits on interpreting a raster.
"""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q


@dataclass(frozen=True)
class Interval:
    """Range of integral absolute error divided by the sum of both volumes."""

    lower: Q
    upper: Q
    lower_attained: bool
    upper_attained: bool

    def __str__(self):
        a = "[" if self.lower_attained else "("
        b = "]" if self.upper_attained else ")"
        return f"{a}{self.lower}, {self.upper}{b}"


@dataclass(frozen=True, order=True)
class _Line:
    """Value and right derivative of a continuous piecewise affine function at 0.

    Lexicographic order compares the functions throughout a sufficiently
    small interval to the right of zero. Only finite sums, differences and
    extrema are needed. All quantities represent integrated volumes.
    """

    value: Q
    slope: Q = Q(0)

    def __add__(self, other):
        return _Line(self.value + other.value, self.slope + other.slope)

    def __sub__(self, other):
        return _Line(self.value - other.value, self.slope - other.slope)


_ZERO = _Line(Q(0))


def _positive(x):
    return max(_ZERO, x)


def _rational(x):
    if type(x) not in (int, Q, str):
        raise TypeError("Use integers, Fraction or rational strings, including decimal strings")
    try:
        return Q(x)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"Invalid rational number {x!r}") from exc


def _spans(edges, rule):
    """Floor and width per unit area after tightening open edges."""
    t = tuple(map(_rational, edges))
    if len(t) < 2 or t[0] != 0 or t[-1] <= 0 or t[-1] < t[-2] or any(a >= b for a, b in zip(t[:-2], t[1:-1])):
        raise ValueError(
            "Start at zero, use increasing positive levels and a finite positive cap at least as high as the last level"
        )
    last = len(t) - 2
    spans = []
    for i, (a, b) in enumerate(zip(t, t[1:])):
        w = b - a
        open_left = rule == ">" and i > 0
        open_right = rule == ">=" and i < last
        spans.append((_Line(a, w if open_left else Q(0)), _Line(w, -w if open_left or open_right else Q(0))))
    return spans


def _weighted(span, area):
    return tuple(_Line(z.value * area, z.slope * area) for z in span)


def overlay(edges, f_masks, g_masks, areas):
    """Convert two stacks of nested binary footprints to paired labels.

    Supply each stack as one row per observed level in increasing
    thickness order. Each column is the same spatial unit in both
    stacks and in areas. Use bit strings like "001" or sequences of
    Python bools or integers 0 or 1. Missing and ambiguous entries
    are errors. Geometry and completeness must be checked upstream.
    """
    weights = tuple(map(_rational, areas))
    levels = len(_spans(edges, ">=")) - 1
    if not weights or min(weights) <= 0:
        raise ValueError("Need at least one spatial unit, each of positive area")

    def labels(stack, name):
        rows = tuple(stack)
        if len(rows) != levels:
            raise ValueError(f"{name} needs one footprint per measured level")
        counts = [0] * len(weights)
        for k, row in enumerate(rows):
            bits = tuple(row)
            if len(bits) != len(weights):
                raise ValueError(f"{name} footprint {k + 1} does not match the number of areas")
            for c, bit in enumerate(bits):
                if type(bit) is str and bit in ("0", "1"):
                    bit = int(bit)
                if type(bit) not in (bool, int) or bit not in (0, 1):
                    raise ValueError(f"{name} footprint {k + 1} needs binary entries")
                if bit:
                    if counts[c] != k:
                        raise ValueError(f"{name} footprint {k + 1} breaks nesting in column {c + 1}")
                    counts[c] += 1
        return counts

    return tuple(zip(labels(f_masks, "F"), labels(g_masks, "G"), weights, strict=True))


def _subset_sums(matched, max_states):
    # Switching one matched pixel to the other side transfers its entire
    # capacity. Equal values with distinct slopes must remain distinct.
    # Batch n identical units into doubles plus a final remainder. Every
    # count up to n is still reachable since each block adds at most the
    # preceding total plus one.
    sums = {_ZERO}
    for capacity, n in Counter(matched).items():
        block = 1
        while n:
            m = min(block, n)
            shift = _Line(m * capacity.value, m * capacity.slope)
            sums |= {s + shift for s in sums}
            if len(sums) > max_states:
                raise ValueError(
                    "Too many pixel subset sums. Use a larger max_states or an explicit area relaxation"
                )
            n -= m
            block *= 2
    return sums


def _subset_cost(x, y, c, matched, max_states):
    sums = _subset_sums(matched, max_states)
    return min(_positive(x - s) + _positive(y - (c - s)) for s in sums)


def bounds(edges, cells, total_f, total_g=None, *, mode="area", rule=">=", max_states=100_000):
    """Return the sharp normalized discrepancy range in a finite overlay.

    Edges are zero, all measured levels, then the finite ceiling. For
    rule ">=" the bins include their floors and only the top bin includes
    its ceiling. For ">" they include their ceilings and only the bottom
    bin includes its floor. Labels count the levels passed, starting at 0.

    Supply every positive area as (F label, G label, area), including
    (0, 0, area) where applicable. Area times thickness must use the
    units of total_f and total_g. Omit total_g only for equal volumes.
    Use rational strings, integers or fractions. No floating point.

    In "area" mode each area may split. In "pixels" mode each row is
    one indivisible cell on the same grid in both maps. The exact pixel
    calculation can take exponential space. max_states bounds the count
    of distinct subset sums kept after each update.
    """
    if mode not in ("area", "pixels") or rule not in (">=", ">"):
        raise ValueError("Use mode 'area' or 'pixels' and rule '>=' or '>'")
    if type(max_states) is not int or max_states < 1:
        raise ValueError("max_states must be a positive integer")
    spans = _spans(edges, rule)
    f = _rational(total_f)
    g = f if total_g is None else _rational(total_g)
    if min(f, g) < 0 or f + g <= 0:
        raise ValueError("Use nonnegative volumes with positive sum")

    # P and Q are capacities where this map's label is higher and lower,
    # respectively. C is the capacity in the cells with equal labels.
    e = [_Line(f), _Line(g)]
    p = [_ZERO, _ZERO]
    q = [_ZERO, _ZERO]
    b = c = _ZERO
    matched = []
    count = 0
    for i, j, raw_area in cells:
        count += 1
        area = _rational(raw_area)
        if area <= 0 or not all(type(k) is int and 0 <= k < len(spans) for k in (i, j)):
            raise ValueError("Need positive areas and valid integer band labels")
        if rule == ">" and any(k > 0 and spans[k][1] == _ZERO for k in (i, j)):
            raise ValueError("An occupied band strictly above the cap is impossible")
        (lf, wf), (lg, wg) = (_weighted(spans[k], area) for k in (i, j))
        e[0] -= lf
        e[1] -= lg
        b += min(lf, lg)
        if i > j:
            p[0] += wf
            q[1] += wg
        elif i < j:
            q[0] += wf
            p[1] += wg
        else:
            c += wf
            if mode == "pixels" and wf != _ZERO:
                matched.append(wf)
    if not count:
        raise ValueError("Missing overlay")
    for k in (0, 1):
        if not _ZERO <= e[k] <= p[k] + q[k] + c:
            raise ValueError("An input volume is incompatible with the observed labels and threshold rule")

    shared_max = (
        b + min(e[0], q[0]) + min(e[1], q[1]) + min(c, _positive(e[0] - q[0]), _positive(e[1] - q[1]))
    )
    x, y = (_positive(e[k] - p[k]) for k in (0, 1))
    cost = _positive(x + y - c) if mode == "area" else _subset_cost(x, y, c, matched, max_states)
    shared_min = b + cost
    if not (
        _ZERO <= shared_min <= shared_max <= _Line(min(f, g)) and shared_min.slope >= 0 >= shared_max.slope
    ):
        raise ArithmeticError("Inconsistent common volume bounds")
    return Interval(
        1 - 2 * shared_max.value / (f + g),
        1 - 2 * shared_min.value / (f + g),
        shared_max.slope == 0,
        shared_min.slope == 0,
    )


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions for the examples")
    for name, g, answer in [
        ("I", (1, 2, 2), "(0, 1/3]"),
        ("II", (2, 1, 2), "(1/6, 1/2)"),
    ]:
        cells = [(i, j, 1) for i, j in enumerate(g)]
        assert cells == list(
            overlay((0, 2, 4, 8), ("011", "001"), ("111", "011" if name == "I" else "101"), [1] * 3)
        )
        scores = [
            Q(sum(min(i, j) >= k for i, j, a in cells), sum(max(i, j) >= k for i, j, a in cells))
            for k in (1, 2)
        ]
        assert scores == [Q(2, 3), Q(1, 2)]
        value = bounds((0, 2, 4, 8), cells, 12)
        assert value == bounds((0, 2, 4, 8), cells, 12, mode="pixels")
        assert str(value) == answer
        print("Overlay", name, "at overlaps", *scores, "has range", value)
    single = [(1, 1, 1)]
    for mode in ("area", "pixels"):
        value = bounds((0, 1, 3), single, 2, mode=mode)
        assert str(value) == ("[0, 1/2]" if mode == "area" else "[0, 0]")
        print("One cell in", mode, "mode", value)
    cells = [(2, 0, 1), (2, 2, 1)]
    value = bounds((0, 1, 3, 8), cells, 6, 7)
    assert value.lower == Q(5, 13) and not value.lower_attained
    print("Unequal totals of 6 and 7", value)


if __name__ == "__main__":
    main()
