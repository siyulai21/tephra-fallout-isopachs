"""Conditional volume in the R1 illustrations. No site or eruption fit.

Run with --exact for the original map check without external packages.
The original pixel coordinates, not the printed rounded areas, control both paths.
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction as Q
from itertools import combinations, pairwise
import io
from math import fsum, isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "data/sources/reclus-r1"
AREA = ROOT / "data/audits/reclus-r1/area"
OUT = AREA.parent / "volume-check"
LEVELS = (5, 15, 40)
# 1 cm spread over 1 km² is 10^-5 km³.
DIVISOR = 100_000


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def table(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def rational_rings(reader):
    if reader not in ("a", "b"):
        raise ValueError(reader)
    filename = "S11-F7.csv" if reader == "a" else "S11-F7-b.csv"
    rings = {h: [] for h in LEVELS}
    for row in read(INPUTS / filename):
        ring = rings[int(row["label_cm"])]
        if len(ring) + 1 != int(row["vertex"]):
            raise ValueError("Vertex order changed")
        if reader == "a":
            point = Q(row["x_px"]), Q(row["y_px"])
        else:
            # Centres of 4x pixels in a crop beginning at (80, 43).
            point = tuple(Q(row["crop4_" + k]) / 4 + start - Q(3, 8) for k, start in (("x", 80), ("y", 43)))
        ring.append(point)
    if any(len(ring) < 3 for ring in rings.values()):
        raise ValueError("Incomplete map")
    return rings


def sweep(rings):
    """Integrate the highest layer exactly, with linear edges in the native image.

    Between consecutive event abscissae the order of all edges is fixed. The
    length assigned to each label is affine there, so one midpoint is exact.
    Vertical edges, isolated touching vertices and ties have zero area.
    """
    edges = []
    cuts = set()
    for h, ring in rings.items():
        if h <= 0 or len(ring) < 3:
            raise ValueError("A ring and a positive height are required")
        points = [(Q(a), Q(b)) for a, b in ring]
        for (x, y), (s, t) in pairwise([*points, points[0]]):
            cuts.add(Q(x))
            if s != x:
                gradient = Q(t - y) / Q(s - x)
                edges.append((min(x, s), max(x, s), gradient, Q(y) - x * gradient, h))
    for (l1, r1, m1, c1, _), (l2, r2, m2, c2, _) in combinations(edges, 2):
        if m1 == m2 or max(l1, l2) >= min(r1, r2):
            continue
        cross = (c2 - c1) / (m1 - m2)
        if max(l1, l2) < cross < min(r1, r2):
            cuts.add(cross)
    area = {h: Q() for h in rings}
    for left, right in pairwise(sorted(cuts)):
        x = (left + right) / 2
        events = sorted((m * x + c, h) for l, r, m, c, h in edges if l < x < r)
        active = set()
        previous = None
        for y, h in events:
            if active:
                area[max(active)] += (y - previous) * (right - left)
            active.symmetric_difference_update((h,))
            previous = y
        if active:
            raise ArithmeticError("Unpaired crossings")
    return area


def exact():
    rows = []
    for reader, span in (("a", Q("139.2") - Q("16.8")), ("b", Q(123))):
        parts = sweep(rational_rings(reader))
        for h in LEVELS:
            km2 = parts[h] * (200 / span) ** 2
            volume = km2 * h / DIVISOR
            rows.append(
                dict(
                    reader=reader,
                    highest_cm=h,
                    exclusive_area_px2=str(parts[h]),
                    area_km2=f"{float(km2):.7f}",
                    contribution_km3=f"{float(volume):.10f}",
                    fraction_km3=str(volume),
                )
            )
    return rows


def rectangular(areas):
    """Each area is in km², sorted from the lowest to the highest level."""
    if set(areas) != set(LEVELS):
        raise ValueError("Need just the three accepted levels")
    if any(not isfinite(v) or v <= 0 for v in areas.values()):
        raise ValueError("Bad area")
    if any(areas[small] < areas[large] for small, large in pairwise(LEVELS)):
        raise ValueError("Area cannot increase with thickness")
    return fsum((h - k) * areas[h] for k, h in pairwise((0, *LEVELS))) / DIVISOR


def footprint(rings, scale):
    """Ground patches, superlevel union and naive ranking on one geometry."""
    from shapely import Polygon

    if set(rings) != set(LEVELS) or not isfinite(scale) or scale <= 0:
        raise ValueError("Need all three polygons and a valid map scale")
    if any(p.is_empty or not p.is_valid or p.area <= 0 for p in rings.values()):
        raise ValueError("Invalid interior")
    occupied = Polygon()
    covered, own, raw, protruding = {}, {}, {}, {}
    for h in reversed(LEVELS):
        polygon = rings[h]
        raw[h] = polygon.area * scale**2
        own[h] = polygon.difference(occupied).area * scale**2
        occupied = occupied.union(polygon)
        covered[h] = occupied.area * scale**2
    for low, high in pairwise(LEVELS):
        protruding[high] = rings[high].difference(rings[low]).area * scale**2
    by_level = rectangular(covered)
    by_patch = fsum(h * own[h] for h in LEVELS) / DIVISOR
    if abs(by_level - by_patch) > 1e-6:
        raise ArithmeticError("Disjoint and cumulative integrals disagree")
    return by_level, rectangular(raw), own, raw, protruding


def chart_rows():
    rows = []
    graph = read(AREA / "graph.csv")
    for reader in ("a", "b"):
        points = {int(r["label_cm"]): r for r in graph if r["reader"] == reader}
        if set(points) != {*LEVELS, 3} or any(points[h]["label_in_height_range"] != "True" for h in LEVELS):
            raise ValueError("Reassess the plotted levels")
        for key, scenario in (("graph_lo_km", "low"), ("graph_km", "nominal"), ("graph_hi_km", "high")):
            chart = {h: float(points[h][key]) ** 2 for h in LEVELS}
            rows.append(
                dict(
                    reader=reader,
                    scenario=scenario,
                    **{f"area_{h}_km2": f"{chart[h]:.5f}" for h in LEVELS},
                    floor_km3=f"{rectangular(chart):.8f}",
                    fourth_root_km=points[3][key],
                )
            )
    return rows


def map_rows(fixed):
    from benchmarks import andes_reclus_area as study

    pairs, fits = study.geography()
    scales = [p["km_per_px"] for p in pairs]
    original = {
        (r["reader"], int(r["label_cm"])): r for r in read(AREA / "map.csv") if r["formula"] == "polygon"
    }
    verified = {(r["reader"], r["highest_cm"]): Q(r["fraction_km3"]) for r in fixed}
    rows = []
    for reader in ("a", "b"):
        trace = dict(study.traces(reader))
        span = study.SCALES[reader]
        cases = [
            ("eroded", -2, 32, 200 / (span + 4), "root_lo_km"),
            ("nominal", 0, 0, 200 / span, "root_km"),
            ("dilated", 2, 32, 200 / (span - 4), "root_hi_km"),
            ("eroded_fine", -2, 64, 200 / (span + 4), None),
            ("dilated_fine", 2, 64, 200 / (span - 4), None),
            ("pair_low", 0, 0, min(scales), "shortest_pair_root_km"),
            ("pair_high", 0, 0, max(scales), "longest_pair_root_km"),
            ("affine", 0, 0, fits["all"]["area_root_km_px"], "all_affine_root_km"),
        ]
        for name, distance, order, scale, reference in cases:
            regions = {h: (p.buffer(distance, quad_segs=order) if distance else p) for h, p in trace.items()}
            amount, naive, own, raw, excess = footprint(regions, scale)
            if reference and any(
                abs(raw[h] ** 0.5 - float(original[reader, h][reference])) > 1e-6 for h in LEVELS
            ):
                raise ArithmeticError("The polygon areas have changed")
            if name == "nominal":
                if any(abs(own[h] * h / DIVISOR - float(verified[reader, h])) > 1e-6 for h in LEVELS):
                    raise ArithmeticError("Disagreement with the exact sweep")
                if abs(amount - float(sum(verified[reader, h] for h in LEVELS))) > 1e-6:
                    raise ArithmeticError("Disagreement on the integral")
            rows.append(
                dict(
                    reader=reader,
                    scenario=name,
                    buffer_px=distance,
                    quarter_segments=order,
                    km_per_px=f"{scale:.8f}",
                    outer_root_km=f"{raw[5] ** 0.5:.7f}",
                    union_root_km=f"{fsum(own.values()) ** 0.5:.7f}",
                    **{f"outside_{h}_km2": f"{excess[h]:.7f}" for h in (15, 40)},
                    **{f"highest_{h}_km3": f"{own[h] * h / DIVISOR:.8f}" for h in LEVELS},
                    nested_only_km3=f"{naive:.8f}",
                    floor_km3=f"{amount:.8f}",
                    above_five=amount > 5,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exact", action="store_true", help="Check only the nominal sweep with the standard library"
    )
    parser.add_argument(
        "--output", type=Path, help="Write to a new directory instead of checking the published tables"
    )
    args = parser.parse_args()
    rows = exact()
    tables = {"exact.csv": rows}
    if not args.exact:
        tables.update({"figure7.csv": map_rows(rows), "figure8.csv": chart_rows()})
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    for name, data in tables.items():
        if args.output:
            (args.output / name).write_bytes(table(data))
        elif table(data) != (OUT / name).read_bytes():
            raise ValueError(f"{name} differs from the archived result")
        print(f"{name}  {len(data)} rows")


if __name__ == "__main__":
    main()
