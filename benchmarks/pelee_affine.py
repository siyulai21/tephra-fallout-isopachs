"""Origin-independent lower bounds on the Pelée P5 distance errors, including free elevation.

Read two public CSVs and prove the discrepancies by integer arithmetic. This is a
retrospective check of disjoint sets of stations. See data/audits/pelee-p5-a/AFFINE.md.
"""

import csv
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "data/sources/pelee-p5-a/table-s1.csv"
MARKS = ROOT / "data/audits/pelee-p5-a/range-positions.csv"
PAIRS = {
    "horizontal": ((6, 197, 229, 234), (118, 194, 237, 241)),
    "space": ((6, 197, 229, 234, 241), (118, 183, 194, 232, 237)),
}


def determinant(rows):
    if len(rows) == 1:
        return rows[0][0]
    return sum(
        (-1) ** j * element * determinant([r[:j] + r[j + 1 :] for r in rows[1:]])
        for j, element in enumerate(rows[0])
    )


def certificate(points, distances):
    """Return signed circuit coefficients and a rational lower bound on max absolute error.

    All coordinate entries and distances must be integers in the same unit.
    The bound is valid for arbitrary origin in the ambient Euclidean space.
    """
    n = len(points)
    if (
        n < 3
        or any(len(p) != n - 2 or any(type(x) is not int for x in p) for p in points)
        or len(distances) != n
        or any(type(r) is not int or r <= 0 for r in distances)
    ):
        raise ValueError("Need dimension + 2 integer points and positive integer distances")
    matrix = [(1, *p) for p in points]
    a = tuple((-1) ** j * determinant(matrix[:j] + matrix[j + 1 :]) for j in range(n))
    if not any(a):
        raise ValueError("Stations do not span their space")
    if any(sum(u * x for u, x in zip(a, column)) for column in zip(*matrix)):
        raise ArithmeticError("Invalid affine dependence")
    delta = sum(u * (sum(x * x for x in p) - r * r) for u, p, r in zip(a, points, distances))
    scale = 2 * sum(abs(u) * r for u, r in zip(a, distances))
    # The two-sided square bound only applies for error no larger than the shortest range.
    return a, min(Fraction(abs(delta), scale), Fraction(min(distances)))


def integer(value, scale):
    x = Fraction(value) * scale
    if x.denominator != 1:
        raise ValueError("Inexact conversion to integer units")
    return int(x)


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def records():
    survey = read(TABLE)
    marks = read(MARKS)
    samples = {int(r["site"]): r for r in survey}
    if len(samples) != len(survey) or len(samples) != 12:
        raise ValueError("Expected 12 distinct sites")
    for plate, reading in product(("F2", "S1"), ("anchor", "fill")):
        sites = {}
        for r in marks:
            if (r["plate"], r["reading"], r["scope"]) != (plate, reading, "range"):
                continue
            site = int(r["site"])
            if site in sites:
                raise ValueError("Duplicate map reading")
            sites[site] = tuple(integer(r[key], 1000) for key in ("e_32620", "n_32620"))
        if sites.keys() != samples.keys():
            raise ValueError("Different plotted sites")
        for geometry, (first, second) in PAIRS.items():
            if set(first) & set(second):
                raise ValueError("Station sets overlap")
            for group in (first, second):
                if geometry == "horizontal" and any(samples[k]["unit"] != "A" for k in group):
                    raise ValueError("The horizontal check is restricted to Unit A")
                p = [sites[k] for k in group]
                if geometry == "space":
                    p = [(*x, integer(samples[k]["altitude_m"], 1000)) for k, x in zip(group, p)]
                r = [integer(samples[k]["distance_km"], 1_000_000) for k in group]
                coeff, bound = certificate(p, r)
                yield plate, reading, geometry, group, coeff, bound


if __name__ == "__main__":
    print("Four combinations of map and marker reading, metres rounded down to 0.001")
    for plate, reading, model, group, _, width in records():
        mm = int(width)
        print(plate, reading, model, group, f"{mm // 1000}.{mm % 1000:03d}")
        # Allow 1 mm for numerical rounding of the two horizontal coordinates.
        if width - 1 <= 50000:
            raise ArithmeticError("Bound no longer rejects nearest-tenth rounding")
