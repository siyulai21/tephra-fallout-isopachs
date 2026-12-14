"""Holdout geographic check in commit 73e24c16a427f9f8ce0ecb82010a136d8c6e4054."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import shapely as shp

from benchmarks import martinique_ign as ign
from benchmarks.pelee_may_map import GRID, axes, fit
from benchmarks.pelee_may_sources import AUDIT, SHA, checked_file, raster, encoded_csv

PROTOCOL = "9a18c479b38ad3fefdf7ea043914131903a04e0c18b1090dbd95948874366216"
TRACE = AUDIT / "shore-profiles.csv.gz"
REPORT = AUDIT / "shore-checks.json"
OFFSETS = np.arange(-592, 593, 16)
INLAND = OFFSETS > 0
SEA = OFFSETS < 0
# Capturing the end of a white run makes subsequent grey runs disjoint.
TRANSITION = re.compile(r"W{5,}(X?)G{5,}")


def normals():
    """Normal to a centred 80 m chord, arclength sampling fixed in the projected CRS."""
    island = max(ign.land().geoms, key=lambda p: p.area)
    shell = shp.normalize(island).exterior
    xy = shp.get_coordinates(shell)
    dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    stations = np.arange(125.0, dist[-1], 250.0)

    def interpolate(values):
        return np.stack([np.interp(values % dist[-1], dist, a) for a in xy.T], axis=1)

    points = interpolate(stations)
    chord = interpolate(stations + 40) - interpolate(stations - 40)
    if not np.all(np.linalg.norm(chord, axis=1) > 0):
        raise ValueError("Degenerate shoreline chord")
    unit = chord / np.linalg.norm(chord, axis=1)[:, None]
    perpendicular = unit[:, ::-1] * ([-1, 1] if shell.is_ccw else [1, -1])
    return stations, points, perpendicular


def design():
    stations, points, perpendicular = normals()
    lines = points[:, None, :] + perpendicular[:, None, :] * OFFSETS[None, :, None]
    x, y = lines[:, :, 0], lines[:, :, 1]
    high, low = ign.land(), ign.land(ign.LOW)
    shp.prepare(high)
    shp.prepare(low)
    hi_land = shp.intersects_xy(high, x, y)
    lo_land = shp.intersects_xy(low, x, y)
    # Require an unambiguous signed transect at high water, not an exact hit at pixel 0.
    eligible = hi_land[:, INLAND].all(axis=1) & ~hi_land[:, SEA].any(axis=1)
    e, n = GRID.transform(*ign.TO_LL.transform(x, y))
    east, north = map(fit, axes())
    u = np.rint((e - east.intercept) / east.slope).astype(int)
    v = np.rint((n - north.intercept) / north.slope).astype(int)
    # Only the inner area of the printed neatline.
    inside = ((u >= 142) & (u <= 3932) & (v >= 45) & (v <= 4205)).all(axis=1)
    return stations, points, perpendicular, eligible, lo_land, inside, u, v


def classify(rgb):
    minimum, maximum = rgb.min(axis=-1), rgb.max(axis=-1)
    result = np.full(minimum.shape, "X", dtype="U1")
    result[minimum >= 254] = "W"
    result[(minimum >= 60) & (maximum <= 247) & (maximum - minimum <= 12)] = "G"
    return "".join(result)


def transitions(trace):
    if len(trace) != len(OFFSETS) or set(trace) - set("WXG"):
        raise ValueError("Expected exactly 75 white, unclassified or grey samples")
    return [(int(OFFSETS[m.start(1) - 1]) + int(OFFSETS[m.end(1)])) // 2
            for m in TRANSITION.finditer(trace)]


def low_edge(flags):
    if not flags.any():
        return "all_water", ""
    if flags.all():
        return "all_land", ""
    start = int(np.argmax(flags))
    if not flags[start:].all():
        return "multiple_or_reversed", ""
    return "single", int(OFFSETS[start]) - 8


def load_traces():
    with gzip.open(TRACE, "rt", encoding="utf-8", newline="") as f:
        return [r["trace"] for r in csv.DictReader(f)]


def profiles(rgb=None):
    stations, points, normal, eligible, lo_land, inside, u, v = design()
    saved = load_traces() if rgb is None else None
    if saved is not None and len(saved) != len(stations):
        raise ValueError("Changed shoreline profile count")
    rows = []
    for i, s in enumerate(stations):
        x, y = points[i]
        trace = ""
        if inside[i]:
            trace = classify(rgb[v[i], u[i]]) if saved is None else saved[i]
        options = transitions(trace) if trace else []
        if not eligible[i]:
            status = "high_geometry"
        elif not inside[i]:
            status = "outside_frame"
        elif not options:
            status = "no_transition"
        elif len(options) > 1:
            status = "multiple_transitions"
        else:
            status = "single"
        delta = options[0] if status == "single" else ""
        low_status, tide = low_edge(lo_land[i])
        other = (delta - tide if delta != "" and tide != "" else "")
        rows.append(dict(
            profile=f"P{i+1:04d}", arclength_m=int(s),
            e_5490=f"{x:.4f}", n_5490=f"{y:.4f}", unit_e=f"{normal[i,0]:.9f}",
            unit_n=f"{normal[i,1]:.9f}", quadrant=("N" if y >= 1620000 else "S")
            + ("E" if x >= 713000 else "W"), nw_vent=int(x < 700000 and y > 1629000),
            geometry_ok=int(eligible[i]), in_frame=int(inside[i]), status=status,
            transitions_m=" ".join(map(str, options)), map_minus_high_m=delta,
            low=low_status, low_minus_high_m=tide, map_minus_low_m=other, trace=trace,
        ))
    return rows


def stats(rows):
    def table(field):
        results = [(r["profile"], r[field]) for r in rows if r[field] != ""]
        if not results:
            return dict(n=0)
        offsets = np.array([v for key, v in results])
        absolute = np.abs(offsets)
        largest = int(absolute.max())
        return dict(n=len(offsets), signed_median_m=float(np.median(offsets)),
                    abs_median_m=float(np.median(absolute)),
                    abs_p95_m=round(float(np.percentile(absolute, 95)), 3),
                    abs_max_m=largest, worst=[key for key, v in results if abs(v) == largest])

    return dict(total=len(rows), status=dict(sorted(Counter(r["status"] for r in rows).items())),
                low_water_bracket=dict(sorted(Counter(r["low"] for r in rows).items())),
                high=table("map_minus_high_m"), low=table("map_minus_low_m"))


def outputs(rgb=None):
    checked_file(AUDIT / "SHORE-PROTOCOL.md", PROTOCOL)
    ign.verify_input()
    rows = profiles(rgb)
    payload = encoded_csv(rows)
    summaries = {
        "protocol_sha256": PROTOCOL,
        "source_pdf_sha256": SHA,
        "ign_lines_sha256": ign.INPUT_DIGESTS[ign.LINES],
        "uncompressed_profiles_sha256": sha256(payload).hexdigest(),
        "all": stats(rows),
        "quadrants": {quadrant: stats([r for r in rows if r["quadrant"] == quadrant])
                      for quadrant in ("NW", "NE", "SW", "SE")},
        "volcano_northwest": stats([r for r in rows if r["nw_vent"]]),
    }
    report = (json.dumps(summaries, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    return payload, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not (args.pdf or args.verify):
        parser.error("Use --pdf for source extraction or --verify for offline replay")
    traces, report = outputs(raster(args.pdf) if args.pdf else None)
    if args.verify:
        if gzip.decompress(TRACE.read_bytes()) != traces or REPORT.read_bytes() != report:
            raise ValueError("Changed predeclared shoreline test")
    else:
        TRACE.write_bytes(ign.packed(traces))
        REPORT.write_bytes(report)
    print("S3 shoreline diagnostic", json.loads(report)["all"])


if __name__ == "__main__":
    main()
