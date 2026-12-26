"""Recheck the signed T1 packet and independently solve all ten graticule regressions."""

import csv
from fractions import Fraction as Q
import re
from io import StringIO

from benchmarks import aniakchak_1931 as field
from benchmarks import aniakchak_1931_study as study

PREFIT = "f23e466339a5e1bda1bc8ee58cb2fa39ee093bdbe12def20872dcfd0c6a96d0c"


def coefficients(rows):
    """Rational least squares on the printed half-pixels and integer arcminutes."""
    points = [(Q(r["x_pixel"]), Q(r["y_pixel"]), Q(r["signed_arcmin"]) / 60) for r in rows]
    n = len(points)
    x, y, t = (sum(c) / n for c in zip(*points))
    xx = sum((u - x) ** 2 for u, _, _ in points)
    yy = sum((v - y) ** 2 for _, v, _ in points)
    xy = sum((u - x) * (v - y) for u, v, _ in points)
    xt = sum((u - x) * (w - t) for u, _, w in points)
    yt = sum((v - y) * (w - t) for _, v, w in points)
    determinant = xx * yy - xy * xy
    if n < 4 or determinant <= 0:
        raise ValueError("Insufficient tick geometry")
    a = (yy * xt - xy * yt) / determinant
    b = (xx * yt - xy * xt) / determinant
    return a, b, t - a * x - b * y


def references():
    with (field.SOURCE / "ticks.csv").open(encoding="utf-8", newline="") as f:
        ticks = list(csv.DictReader(f))
    return {
        (panel, axis): coefficients([r for r in ticks if r["axis"] == axis and r["figure"] == panel])
        for panel in ("10", "11", "12", "A1", "A2")
        for axis in ("lon", "lat")
    }


def check_coefficients(raw, ref):
    """Bound absolute errors from decimal output precision and double-precision centering."""
    rows = list(csv.DictReader(StringIO(raw.decode("ascii"))))
    if [r["panel"] for r in rows] != ["10", "11", "12", "A1", "A2"]:
        raise ValueError("Changed panel list")
    errors = []
    for row in rows:
        for axis in ("lon", "lat"):
            for term, exact in zip(("x", "y", "offset"), ref[row["panel"], axis]):
                err = abs(Q(row[axis + "_" + term]) - exact)
                if err > (Q(4, 10**14) if term == "offset" else Q(1, 2 * 10**14)):
                    raise ValueError(f"Coefficient outside tolerance in {row['panel']} {axis}_{term}")
                errors.append(err)
    return max(errors)


def compare(generated):
    """Require the original prefit bytes. Permit last-place variation only on regenerated offsets."""
    if study.verify_prefit() != PREFIT:
        raise ValueError("Wrong signed prefit edition")
    path = field.AUDIT / "registration.csv"
    if len(generated) != 27 or path not in generated:
        raise ValueError("Missing replay outputs")
    for p, data in generated.items():
        if p != path and p.read_bytes() != data:
            raise ValueError(f"Review changed bytes at {p}")
    ref = references()
    base = path.read_bytes()
    repeat = generated[path]
    error = max(check_coefficients(data, ref) for data in (base, repeat))
    left = base.split(b",")
    right = repeat.split(b",")
    if len(left) != len(right):
        raise ValueError("Changed CSV structure")
    # Compare *bytes*, including newlines. Only offset columns in the five data
    # rows may vary. Read by row to keep the signed header and delimiters.
    changes = []
    original = base.splitlines(keepends=True)
    candidate = repeat.splitlines(keepends=True)
    if len(original) != 6 or len(candidate) != 6 or original[0] != candidate[0]:
        raise ValueError("Changed table layout")
    for a, b in zip(original[1:], candidate[1:]):
        before = a.split(b",")
        after = b.split(b",")
        if len(before) != len(after):
            raise ValueError("Changed row")
        for i, (x, y) in enumerate(zip(before, after)):
            if x == y:
                continue
            if i not in (3, 6) or len(y) != len(x) or not re.fullmatch(rb"-?[1-9][0-9]*\.[0-9]{14}", y):
                raise ValueError("Unexpected change outside rounded offsets")
            if abs(Q(x.decode()) - Q(y.decode())) > Q(3, 10**14):
                raise ValueError("Excess shift between reported offsets")
            changes.append((before[0].decode(), i, x.decode(), y.decode()))
    return changes, error


if __name__ == "__main__":
    changed, error = compare(field.build())
    print(f"Verified 27 replay outputs with {len(changed)} rounded offsets differing")
    for row in changed:
        print(*row)
    print(f"Maximum coefficient error against exact least squares {float(error):.5g}")
