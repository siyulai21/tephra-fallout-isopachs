"""Register Fig. S3 and report positional and angular support on Martinique."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import hypot

import numpy as np
from pyproj import Geod, Transformer
import shapely as shp

from benchmarks import martinique_ign as ign
from benchmarks.pelee_may_sources import (
    AUDIT, CITIES, CONTROLS, MARKS, READINGS, SECOND, SHA, SRC, centre, checked_file, crosscheck,
    encoded_csv, read,
)
from src.empirical_isopach.visualization import shorelines

GEOD = Geod(ellps="WGS84")
LL = Transformer.from_crs(32620, 4326, always_xy=True)
GRID = Transformer.from_crs(4326, 32620, always_xy=True)
BOX = (-61.45, 14.20, -60.65, 15.05)
OUTER_RADIUS = 22  # pixels, representative outer stroke, not a reported location error
POSITIONS = AUDIT / "positions.csv"
MAIRIES = SRC / "mairies.geojson"
MAIRIE_SHA256 = "524ee94585bbb14563140c0f21f0e32002e078ae6149a80cbd88aa51787bdb62"


@dataclass(frozen=True)
class Linear:
    slope: float
    intercept: float

    def __call__(self, position):
        return self.slope * position + self.intercept


def fit(points):
    """Least squares in the stated projected axes, with no rotation or shear."""
    n = len(points)
    xm = sum(p for p, m in points) / n
    ym = sum(m for p, m in points) / n
    scale = sum((p - xm) * (m - ym) for p, m in points) / sum((p - xm)**2 for p, m in points)
    return Linear(scale, ym - scale * xm)


def line_position(row):
    first = int(row["first_px"])
    weights = [255 - int(v) for v in row["profile"].split()]
    return first + sum(i * w for i, w in enumerate(weights)) / sum(weights)


def axes(*, border=False):
    controls = read(CONTROLS)
    return tuple([(float(r["edge_px"]) if border else line_position(r), int(r["metres"]))
                  for r in controls if r["axis"] == axis] for axis in ("x", "y"))


def leave_out(line):
    return [fit(line[:i] + line[i + 1:]) for i in range(len(line))]


def axis_diagnostics(line, edges):
    all_in, omit = fit(line), leave_out(line)
    return dict(m_per_px=round(all_in.slope, 10), intercept_m=round(all_in.intercept, 8),
                printed_m=[v for p, v in line], interior_px=[round(p, 6) for p, v in line],
                residual_m=[round(all_in(p) - v, 4) for p, v in line],
                omit_one_residual_m=[round(fn(p) - v, 4)
                                     for fn, (p, v) in zip(omit, line, strict=True)],
                border_residual_m=[round(all_in(p) - v, 4) for p, v in edges])


@lru_cache(maxsize=3)
def gshhg(tier):
    """All level-1 polygons in open water box. The box fits tile 11/10."""
    box = shp.box(*BOX)
    geo = shorelines.geometry(f"{tier}/11/10/1")
    parts = [p for p in geo.geoms if box.intersects(p)]
    if not parts or not all(box.contains_properly(p) for p in parts):
        raise ValueError("GSHHG clip cuts an island")
    return shp.transform(shp.union_all(parts), ign.REF.transform, interleaved=False)


def signed_distance(shape, x, y):
    return np.where(shp.intersects_xy(shape, x, y), 1, -1) * shp.distance(
        shp.points(x, y), shape.boundary)


def shore_checks(longitudes, latitudes):
    ref_e, ref_n = ign.REF.transform(longitudes, latitudes)
    distances = {f"gshhg_{k}_m": signed_distance(gshhg(k), ref_e, ref_n) for k in "fhi"}
    return dict(high_m=ign.shore_distance(ref_e, ref_n),
                low_m=ign.shore_distance(ref_e, ref_n, ign.LOW), **distances)


def geometry(role):
    return {"H": "historical estimate", "B": "later outcrop", "V": "summit",
            "D": "town", "F": "capital", "A": "airport"}[role]


def rows():
    marks, readings = crosscheck()
    independent = {r["id"]: (int(r["e_m"]), int(r["n_m"])) for r in read(SECOND)}
    xctrl, yctrl = axes()
    east, north = fit(xctrl), fit(yctrl)
    edge_e, edge_n = map(fit, axes(border=True))
    omissions = list(product(leave_out(xctrl), leave_out(yctrl)))
    utm = {key: (east(centre(m)[0]), north(centre(m)[1])) for key, m in marks.items()}
    lon, lat = LL.transform(*np.asarray(list(utm.values())).T)
    distances = shore_checks(lon, lat)
    summit = LL.transform(*utm["V01"])
    xy_refs = ign.names()
    places = json.loads(checked_file(MAIRIES, MAIRIE_SHA256))["features"]
    town_halls = {f["properties"]["nom"].upper().replace(" ", "-"): f for f in places}
    out = []
    for k, (key, m) in enumerate(marks.items()):
        x, y = centre(m)
        e, n = utm[key]
        lng, phi = float(lon[k]), float(lat[k])
        r = readings.get(key, {})
        # Small-projection alternatives express graphical registration only.
        xa, ya = (int(m["xmin"]) + int(m["xmax"])) / 2, (int(m["ymin"]) + int(m["ymax"])) / 2
        marker = hypot(east(xa) - e, north(ya) - n)
        border = hypot(edge_e(x) - e, edge_n(y) - n)
        omit = max(hypot(fx(x) - e, fy(y) - n) for fx, fy in omissions)
        extrap = not (xctrl[0][0] <= x <= xctrl[-1][0] and yctrl[0][0] <= y <= yctrl[-1][0])
        bearing, _, distance = GEOD.inv(*summit, lng, phi)
        second = ""
        modern_label, modern_row = "", ""
        code, town_offset = "", ""
        if r:
            ex, ny = independent[r["review_id"]]
            second = round(hypot(ex - e, ny - n), 3)
        if key == "V01":
            modern_row = ("DETAIL_OROGRAPHIQUE", 49)
        if key in CITIES and CITIES[key][-1]:
            modern_row = ("TOPONYMIE", CITIES[key][-1])
            hall = town_halls[CITIES[key][0].upper().replace(" ", "-")]
            code = hall["properties"]["code"]
            town_offset = round(GEOD.inv(lng, phi, *hall["geometry"]["coordinates"])[2], 1)
        if modern_row:
            label = xy_refs[modern_row]
            ref = ign.TO_LL.transform(float(label["e_5490"]), float(label["n_5490"]))
            modern_label = round(GEOD.inv(lng, phi, *ref)[2], 1)
            modern_row = "/".join(map(str, modern_row))
        out.append(dict(mark=key, role=geometry(key[0]), legend=CITIES[key][0] if key in CITIES else "",
                        cm=r.get("native_cm", ""), x_px=f"{x:.5f}", y_px=f"{y:.5f}",
                        e_32620=f"{e:.3f}", n_32620=f"{n:.3f}", lon=f"{lng:.8f}", lat=f"{phi:.8f}",
                        summit_km=f"{distance/1000:.4f}", azimuth_deg=(
                            f"{bearing % 360:.3f}" if distance != 0 else ""),
                        outside_tick_box=int(extrap), omit_max_m=round(omit, 3),
                        edge_solution_m=round(border, 3), bbox_solution_m=round(marker, 3),
                        second_m=second, ref_name=modern_row, name_offset_m=modern_label,
                        insee=code, mairie_offset_m=town_offset,
                        **{column: round(float(values[k]), 1) for column, values in distances.items()}))
    return out


def angular(values):
    points = sorted((float(r["azimuth_deg"]), r["mark"]) for r in values)
    if not points:
        return dict(n=0, largest_gap_deg=360, starts_at=None, ends_at=None)
    gaps = [(b - a, ka, kb) for (a, ka), (b, kb) in zip(
        points, points[1:] + [(points[0][0] + 360, points[0][1])], strict=True)]
    gap, start, end = max(gaps)
    return dict(n=len(points), largest_gap_deg=round(gap, 3), starts_at=start, ends_at=end)


def neighbours(values):
    pairs = []
    for a in values:
        if a["mark"][0] not in "HB":
            continue
        for group in "HB":
            nearby = []
            for b in values:
                if not b["mark"].startswith(group) or a == b:
                    continue
                az, _, d = GEOD.inv(float(a["lon"]), float(a["lat"]),
                                    float(b["lon"]), float(b["lat"]))
                nearby.append((d, b["mark"], az % 360, b["cm"]))
            distance, other, bearing, other_cm = min(nearby)
            pairs.append(dict(mark=a["mark"], cm=a["cm"], group=group, nearest=other,
                              other_cm=other_cm, distance_m=round(distance, 2),
                              bearing_deg=round(bearing, 2)))
    return pairs


def summary(values):
    x, y = axes()
    xb, yb = axes(border=True)
    east, north = fit(x), fit(y)
    hist = [r for r in values if r["mark"].startswith("H")]
    groups = {"all": angular(hist)}
    for start, stop in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 60)):
        groups[f"{start}_to_{stop}_km"] = angular(
            [r for r in hist if start <= float(r["summit_km"]) < stop])
    return dict(
        source_sha256=SHA,
        inventories={p.name: sha256(p.read_bytes()).hexdigest()
                     for p in (MARKS, CONTROLS, READINGS, SECOND)},
        x=axis_diagnostics(x, xb), y=axis_diagnostics(y, yb),
        scale_bar=dict(row=4045, edges_px=[244.5, 566.5, 877.5, 883.5], end_stroke_px=6,
                       printed_m=10000, centreline_pixels=633,
                       implied_m=round(633 * east.slope, 2)),
        half_pixel_diagonal_m=round(hypot(east.slope, north.slope) / 2, 3),
        representative_ring_radius_m=round(OUTER_RADIUS * abs(east.slope), 2),
        beyond_ticks=[r["mark"] for r in values if r["outside_tick_box"]],
        high_water_sha256=ign.INPUT_DIGESTS[ign.LINES],
        mairie_sha256=MAIRIE_SHA256,
        gshhg_source=shorelines.index()["source_sha256"],
        box_lonlat=list(BOX), gshhg_components={k: len(gshhg(k).geoms) for k in "fhi"},
        historical=groups,
    )


def outputs():
    ign.verify_input()
    values = rows()
    return {POSITIONS: encoded_csv(values),
            AUDIT / "neighbours.csv": encoded_csv(neighbours(values)),
            AUDIT / "registration.json": (json.dumps(
                summary(values), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for path, b in outputs().items():
        if args.verify:
            if path.read_bytes() != b:
                raise ValueError(f"Changed positional diagnostic {path.name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b)
    print("S3 • 23 estimates, 3 outcrops, summit and 9 cartographic references")


if __name__ == "__main__":
    main()
