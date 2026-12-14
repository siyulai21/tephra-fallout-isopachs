"""Evaluate the preregistered Pelée P5 range check, including all single omissions."""
from __future__ import annotations

import argparse
from dataclasses import astuple
from hashlib import sha256
import json
from math import dist, hypot

import numpy as np
from pyproj import Geod, Transformer

from benchmarks import martinique_ign as ign
from benchmarks.pelee_may_sources import encoded_csv, read
from benchmarks.pelee_outcrop_source import Grid, centroid
from benchmarks.pelee_p5_source import (
    AUDIT, CONTROLS, FILLS, FROZEN, LOCK, PLATES, REFERENCE, primary,
)
from benchmarks.pelee_range_geometry import Ranges

POINTS = AUDIT / "range-positions.csv"
MATCHES = AUDIT / "range-matches.csv"
PROBES = AUDIT / "range-probes.csv"
MINIMA = AUDIT / "range-minima.csv"
SHAPES = AUDIT / "range-feasibility.csv"
SUMMARY = AUDIT / "range-checks.json"
WIDTHS = (50, 75, 100, 150, 200, 250, 300)
SCENARIOS = (("anchor", "horizontal"), ("fill", "horizontal"), ("anchor", "slant"))
WGS = Geod(ellps="WGS84")
LL = Transformer.from_crs(32620, 4326, always_xy=True)
TO_IGN = Transformer.from_crs(32620, 5490, always_xy=True)
FROM_IGN = Transformer.from_crs(5490, 32620, always_xy=True)


def grids():
    rows = read(CONTROLS)
    return {e: Grid.from_controls([r for r in rows if r["edition"] == e]) for e in PLATES}


def references(g):
    sources, markers = {}, {}
    for r in read(REFERENCE):
        name = r["edition"]
        grid = g[name]
        span = [int(r[z+"max"])-int(r[z+"min"])+1 for z in ("x", "y")]
        mid = [(int(r[z+"max"])+int(r[z+"min"]))/2 for z in ("x", "y")]
        scale = (int(r["black2_x0"])+int(r["black2_x1"])-int(r["black1_x0"])-int(r["black1_x1"]))/4
        sources[name+"-fill"] = grid.project(*centroid(r))
        sources[name+"-box"] = grid.project(*mid)
        markers[name] = dict(
            easting_metres_per_pixel=round(grid.ex, 7),
            northing_metres_per_pixel=round(grid.ny, 7),
            one_km_bar_m=round(scale*grid.ex, 2),
            drawn_summit_fill_width_m=round(span[0]*grid.ex, 1),
            drawn_summit_fill_height_m=round(span[1]*abs(grid.ny), 1),
            approximate_station_ink_radius_m=round((16.5 if name == "F2" else 14)*grid.ex, 1),
        )
    sources["modern-IGN"] = FROM_IGN.transform(*ign.reference_xy("DETAIL_OROGRAPHIQUE", 49))
    return sources, markers


def shore(positions):
    x, y = TO_IGN.transform(*np.array(positions).T)
    return np.column_stack((ign.shore_distance(x, y, level=ign.HIGH),
                            ign.shore_distance(x, y, level=ign.LOW)))


def vertices_by_plate(g, survey):
    out = {}
    for row in read(FILLS):
        plate, site = row["plate"], row["site"]
        manual = (int(row["anchor_x"]), int(row["anchor_y"]))
        if site in survey:
            control = survey[site]
            if manual != tuple(int(control[plate.lower()+"_"+k]) for k in ("x", "y")):
                raise ValueError(f"Unexpected input for {plate} at {site}")
        out[plate, site] = dict(anchor=g[plate].project(*manual), fill=g[plate].project(*centroid(row)))
    return out


def positions(points, survey):
    keys = [(name, site, reading) for name, site in points for reading in ("anchor", "fill")]
    en = [points[n, s][r] for n, s, r in keys]
    coast = shore(en)
    for (name, site, reading), point, (high, low) in zip(keys, en, coast, strict=True):
        lon, lat = LL.transform(*point)
        yield dict(plate=name, site=site, reading=reading, scope="range" if site in survey else "context",
                   e_32620=f"{point[0]:.3f}", n_32620=f"{point[1]:.3f}",
                   lon=f"{lon:.8f}", lat=f"{lat:.8f}",
                   to_anchor_m=f"{dist(point, points[name, site]['anchor']):.2f}",
                   high_m=f"{high:.2f}", low_m=f"{low:.2f}")


def matches(points, survey):
    compared = [(s, s, "range") for s in survey]
    compared.extend([("84", "84", "context"), ("251", "251", "numbering conflict"),
                     ("e", "245", "triangle vs circle")])
    for a, b, scope in compared:
        for reading in ("anchor", "fill"):
            v, w = points["F2", a][reading], points["S1", b][reading]
            yield dict(f2_id=a, s1_id=b, reading=reading, scope=scope, f2_minus_s1_e_m=f"{v[0]-w[0]:.2f}",
                       f2_minus_s1_n_m=f"{v[1]-w[1]:.2f}", offset_m=f"{dist(v, w):.2f}")


def probes(points, survey, sources):
    rows, alternate, indices = [], [], []
    for plate in PLATES:
        for reading in ("anchor", "fill"):
            for name, origin in sources.items():
                for code, r in survey.items():
                    point = points[plate, code][reading]
                    printed = 1000*float(r["distance_km"])
                    grid = dist(origin, point)
                    slant = hypot(grid, 1400-float(r["altitude_m"]))
                    geodesic = WGS.inv(*LL.transform(*origin), *LL.transform(*point))[2]
                    if code == "229":
                        indices.append(len(rows))
                        alternate.append(tuple(a+(b-a)*printed/grid for a, b in zip(origin, point)))
                    rows.append(dict(plate=plate, reading=reading, origin=name, site=code,
                                     printed_m=f"{printed:.0f}", grid_m=f"{grid:.2f}",
                                     geodesic_m=f"{geodesic:.2f}", slant_m=f"{slant:.2f}",
                                     grid_error_m=f"{grid-printed:.2f}",
                                     geodesic_error_m=f"{geodesic-printed:.2f}",
                                     slant_error_m=f"{slant-printed:.2f}",
                                     ray_e_m="", ray_n_m="", ray_high_m="", ray_low_m=""))
    for index, (e, n), (high, low) in zip(indices, alternate, shore(alternate), strict=True):
        rows[index].update(ray_e_m=f"{e:.2f}", ray_n_m=f"{n:.2f}",
                           ray_high_m=f"{high:.2f}", ray_low_m=f"{low:.2f}")
    return rows


def study(points, survey, plate, reading, geometry):
    locations = np.array([points[plate, code][reading] for code in survey])
    target = np.array([1000*float(r["distance_km"]) for r in survey.values()])
    z = np.zeros(len(survey))
    if geometry == "slant":
        z = np.array([1400-float(r["altitude_m"]) for r in survey.values()])
    return locations, target, z


def regions(family, width):
    """Certify existence and topology separately. Retain disagreements for inspection."""
    witness = family.witness(width)
    runs = {}
    notes = []
    for tol in (1e-8, 1e-7):
        for direction in ("east", "north"):
            key = f"{direction}-{tol:g}"
            try:
                found = family.regions(width, transpose=direction == "north", epsilon=tol)
            except ArithmeticError as exc:
                notes.append(f"{key} {exc}")
                continue
            boxes = sorted(tuple(round(v, 4) for v in astuple(item)) for item in found)
            runs[key] = boxes
            if bool(witness) != bool(found):
                notes.append(f"{key} existence conflict")
    primary_boxes = runs.get("east-1e-08", [])
    for k, boxes in runs.items():
        if len(boxes) != len(primary_boxes) or not np.allclose(boxes, primary_boxes, rtol=0, atol=.001):
            notes.append(f"{k} extent conflict")
    extent = runs if notes else primary_boxes
    return dict(feasible=int(witness is not None), components="" if notes else len(primary_boxes),
                extents=json.dumps(extent, separators=(",", ":")), unresolved=" | ".join(notes))


def experiments(points, survey):
    minima, feasibility = [], []
    for plate in PLATES:
        for reading, geometry in SCENARIOS:
            locations, target, z = study(points, survey, plate, reading, geometry)
            full = Ranges(locations, target, z)
            for omitted in ("none", *survey):
                keep = np.array([code != omitted for code in survey])
                key = dict(plate=plate, reading=reading, geometry=geometry, omitted=omitted)
                problem = Ranges(locations[keep], target[keep], z[keep])
                result = problem.minimum()
                errors = full.residuals(result.witness)
                if np.max(np.abs(errors[keep])) > result.upper+1e-6:
                    raise ValueError(f"Invalid witness for {key}")
                minima.append(dict(
                    **key, n=int(keep.sum()), lower_m=f"{result.lower:.8f}", upper_m=f"{result.upper:.8f}",
                    witness_e_m=f"{result.witness[0]:.5f}", witness_n_m=f"{result.witness[1]:.5f}",
                    **{f"residual_{code}_m": f"{err:.4f}"
                       for code, err in zip(survey, errors, strict=True)}))
                widths = [("fixed", width) for width in WIDTHS]
                for test, width in widths + [("upper_plus_one", result.upper+1.)]:
                    feasibility.append(dict(**key, test=test, half_width_m=f"{width:.8f}",
                                             **regions(problem, width)))
    return minima, feasibility


def calculate():
    survey = {r["site"]: r for r in primary()}
    g = grids()
    sources, markers = references(g)
    points = vertices_by_plate(g, survey)
    checks = probes(points, survey, sources)
    minima, feasibility = experiments(points, survey)
    tables = {POINTS: encoded_csv(list(positions(points, survey))),
              MATCHES: encoded_csv(list(matches(points, survey))),
              PROBES: encoded_csv(checks), MINIMA: encoded_csv(minima), SHAPES: encoded_csv(feasibility)}
    stats = dict(
        lock=LOCK, inputs={p.name: sha256(p.read_bytes()).hexdigest()
                          for p in (*FROZEN, CONTROLS, FILLS, REFERENCE)},
        derivatives={p.name: sha256(v).hexdigest() for p, v in tables.items()},
        reference_epsg32620={k: [round(x, 4) for x in v] for k, v in sources.items()},
        markers=markers, min_problems=len(minima), feasibility_tests=len(feasibility),
        nonempty=sum(r["feasible"] for r in feasibility),
        unresolved=sum(bool(r["unresolved"]) for r in feasibility),
        max_components=max(r["components"] for r in feasibility if not r["unresolved"]),
        max_abs_grid_geodesic_m=round(max(abs(float(r["grid_m"])-float(r["geodesic_m"]))
                                       for r in checks), 2),
        widths_m=list(WIDTHS), slant_reference_m=1400,
    )
    tables[SUMMARY] = (json.dumps(stats, indent=2, sort_keys=True)+"\n").encode()
    return tables


def run(verify=False):
    for path, payload in calculate().items():
        if verify:
            if payload != path.read_bytes():
                raise ValueError(f"Check {path.name}")
        else:
            path.write_bytes(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
    stats = json.loads(SUMMARY.read_text())
    print(f"{stats['min_problems']} range tests, {stats['feasibility_tests']} widths, "
          f"{stats['unresolved']} unresolved component checks")
