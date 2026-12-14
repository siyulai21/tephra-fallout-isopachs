"""Register and cross-check the St Vincent 2021 field maps.

Pixel centres are integers from the upper left. Only the station marks are
interpreted. No contour shape, contour level or interpolation enters the data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from math import hypot
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import ConvexHull

from benchmarks.st_vincent_crater import LL, PLATES, XY, jpeg
from benchmarks.st_vincent_sources import (
    AUDIT, SRC, check_table, csv_rows, json_bytes, upstream,
)

ORIGINALS = {"C2": "cole-figure2.jpeg", "C10": "cole-figure10.jpeg",
             "F1": "constantinescu-figure1.jpeg", "S2": "constantinescu-s2.png"}
ORIGIN = np.array([690000., 1470000.])
F1_X = [74, 181, 288, 395, 502, 608.5, 715.5, 822.5, 929]
F1_Y = [32, 141.5, 250.5, 360, 469.5, 579, 688, 797.5, 907, 1016.5]
BARS = {"U1": (42, 798, 50), "U2": (855, 1612, 20)}
CUTS = {"U1": (304, 110, 715, 500), "U2": (304, 930, 715, 1320)}
COLE = ("C2", "C10a", "C10b", "C10c", "C10d", "C10e")
# Two competing S1-73 field positions. Ground metres, WGS84 UTM 20N, rounded to tens.
ALT73 = {"C2-XN": (694380, 1473260), "C2-XS": (694310, 1473030)}


def read(name):
    with (SRC / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def survey():
    return check_table(read("constantinescu-s1.csv"))


def station_xy(table):
    return np.array([[float(r["E_m"]), float(r["N_m"])] for r in table[:77]])


def source_pixels(cache=None, write=False):
    """Recover JPEG streams without resampling or running external PDF code."""
    if cache is not None:
        inputs = upstream(cache, {"map"})
        for key, name in ORIGINALS.items():
            if key == "S2":
                continue  # Embedded DOCX image checked against source by st_vincent_sources.
            payload = jpeg(inputs, key)
            if write:
                (SRC / name).write_bytes(payload)
            if (SRC / name).read_bytes() != payload:
                raise ValueError(f"Published source image differs from {key}")
    images = {}
    for key, name in ORIGINALS.items():
        path = SRC / name
        if key != "S2" and sha256(path.read_bytes()).hexdigest() != PLATES[key][3]:
            raise ValueError(f"Source edition mismatch for {key}")
        with Image.open(path) as image:
            images[key] = image.convert("RGB")
    return images


def point(mark):
    return np.array([float(mark[k]) for k in ("x", "y")])


def ties(mark):
    return [int(x) for x in mark["possible_S1"].split("+") if x]


def control_fit(rows, xy):
    """Fit native pixels = A @ [easting-690000,northing-1470000,1]."""
    en = xy[[int(r["s1_row"]) - 1 for r in rows]] - ORIGIN
    px = np.array([point(r) for r in rows])
    A = np.c_[en, np.ones(len(en))]
    if len(rows) < 6 or np.linalg.matrix_rank(A) != 3:
        raise ValueError("Underdetermined registration")
    matrix = np.linalg.lstsq(A, px, rcond=None)[0].T
    if np.linalg.det(matrix[:, :2]) >= 0:
        raise ValueError("Registration axes reversed")
    return matrix


def forward(matrix, en):
    return (np.asarray(en) - ORIGIN) @ matrix[:, :2].T + matrix[:, 2]


def inverse(matrix, px):
    return (np.asarray(px) - matrix[:, 2]) @ np.linalg.inv(matrix[:, :2]).T + ORIGIN


def stats(err):
    return dict(n=len(err), rms_m=round(float(np.sqrt(np.mean(np.square(err)))), 2),
                median_m=round(float(np.median(err)), 2), max_m=round(float(np.max(err)), 2))


def calibration(xy, controls, marklist):
    matrices, detail, summary = {}, [], {}
    indexed = {(r["mark"].split("-")[0], r["possible_S1"]): point(r) for r in marklist
               if len(ties(r)) == 1}
    for panel in COLE:
        subset = [r for r in controls if r["figure"] == panel]
        if len(set(r["s1_row"] for r in subset)) != len(subset):
            raise ValueError(f"Repeated control at {panel}")
        anchors = [r for r in subset if r["role"] == "anchor"]
        checks = [r for r in subset if r["role"] == "check"]
        matrix = matrices[panel] = control_fit(anchors, xy)
        scale = np.linalg.svd(matrix[:, :2], compute_uv=False)
        summary[panel] = dict(origin_m=ORIGIN.tolist(), matrix=np.round(matrix, 11).tolist(),
                              m_per_pixel=[round(float(1 / v), 3) for v in scale])
        mins = [control_fit(anchors[:k] + anchors[k + 1:], xy) for k in range(len(anchors))]
        for role, sample in [("anchor", anchors), ("check", checks)]:
            errors = []
            for r in sample:
                ix = int(r["s1_row"]) - 1
                pos = point(r)
                if not np.allclose(pos, indexed[panel, r["s1_row"]], atol=.11, rtol=0):
                    raise ValueError(f"Mismatch with independent pick register at {panel}, S1 {ix+1}")
                exp = forward(matrix, xy[ix])
                east, north = inverse(matrix, pos)
                distance = float(np.linalg.norm(xy[ix] - np.array([east, north])))
                jack = np.array([inverse(m, pos) for m in mins])
                errors.append(distance)
                detail.append(dict(**r, plotted_x=round(float(exp[0]), 2), plotted_y=round(float(exp[1]), 2),
                                   offset_px=round(hypot(*(exp - pos)), 2), offset_m=round(distance, 2),
                                   max_jackknife_shift_m=round(float(np.linalg.norm(jack - [east, north],
                                                                                   axis=1).max()), 2)))
            summary[panel][role] = stats(errors)
        if len(subset) != len(anchors) + len(checks) or summary[panel]["check"]["max_m"] > 180:
            raise ValueError(f"Review map control geometry in {panel}")
    return matrices, detail, summary


def f1_fit():
    """Fit the printed ticks. A separate even-index fit provides odd-index residuals."""
    axes = {}
    for name, coords, values in [
        ("longitude", F1_X, -61 - np.arange(22, 5, -2) / 60),
        ("latitude", F1_Y, 13 + np.arange(24, 5, -2) / 60),
    ]:
        fit = np.polyfit(coords, values, 1)
        reduced = np.polyfit(coords[::2], values[::2], 1)
        odd = np.polyval(reduced, coords[1::2]) - values[1::2]
        axes[name] = dict(ticks=coords, degrees=np.round(values, 9).tolist(),
                          coefficients=np.round(fit, 13).tolist(), alternate_n=len(odd),
                          max_alternate_error_px=round(float(np.max(np.abs(odd / reduced[0]))), 3))
    return axes


def f1_project(axes, px):
    return np.array(XY.transform(*[np.polyval(axes[key]["coefficients"], p)
                                   for key, p in zip(axes, px, strict=True)]))


def inside(hull, pixel):
    return bool((hull.equations[:, :2] @ pixel + hull.equations[:, 2] <= 1e-6).all())


def coordinate_fields(en):
    lon, lat = LL.transform(*en)
    return dict(map_E_m=round(float(en[0]), 1), map_N_m=round(float(en[1]), 1),
                map_longitude=round(lon, 6), map_latitude=round(lat, 6))


def crosswalk(xy, table, controls, marklist):
    matrices, detail, summary = calibration(xy, controls, marklist)
    hulls = {key: ConvexHull([point(r) for r in controls if r["figure"] == key and r["role"] == "anchor"])
             for key in COLE}
    axes = f1_fit()
    summary["F1"] = axes
    out = []
    if len({r["mark"] for r in marklist}) != len(marklist):
        raise ValueError("Duplicate mark ID")
    for mark in marklist:
        key = mark["mark"]
        panel = key.split("-")[0]
        pos = point(mark)
        if panel == "F1":
            en = f1_project(axes, pos)
            inside_net = F1_X[0] <= pos[0] <= F1_X[-1] and F1_Y[0] <= pos[1] <= F1_Y[-1]
        else:
            en = inverse(matrices[panel], pos)
            inside_net = inside(hulls[panel], pos)
        d = np.linalg.norm(xy - en, axis=1)
        ids = ties(mark)
        if len(ids) == 1:
            delta = en - xy[ids[0] - 1]
            de, dn, dist = (round(float(v), 1) for v in [*delta, d[ids[0] - 1]])
        else:
            de, dn, dist = "", "", ""
        if key in ALT73 and hypot(*(en - ALT73[key])) > 11:
            raise ValueError(f"Recalibrate the alternative position at {key}")
        if key.endswith("-S28") and panel.startswith("C"):
            if np.argmin(d) != 27 or dist > 110:
                raise ValueError(f"Check association at {key}")
        if panel.startswith("C10") and panel[-1] in "ab":
            source_cm = " / ".join(table[i-1]["U1_cm" if panel.endswith("a") else "U2_cm"] for i in ids)
        else:
            source_cm = ""
        out.append(dict(mark=key, possible_S1=mark["possible_S1"], x=mark["x"], y=mark["y"],
                        within_control_hull="yes" if inside_net else "no", **coordinate_fields(en),
                        dE_m=de, dN_m=dn, paired_distance_m=dist, nearest_S1=int(np.argmin(d)) + 1,
                        nearest_m=round(float(np.min(d)), 1), next_m=round(float(np.sort(d)[1]), 1),
                        map_mm=mark.get("reread_mm", ""), S1_cm=source_cm))
    for p in (*COLE, "F1"):
        rows = [r for r in out if r["mark"].startswith(p + "-")]
        summary[p].update(marks=len(rows), beyond_control_net=[r["mark"] for r in rows
                                                               if r["within_control_hull"] == "no"])
    return detail, out, summary, matrices


def s2_position(xy, unit):
    """Use S1 rows 1 and 9 in U2 for x. Each y axis has two numeric ticks."""
    x = 385 + (xy[:, 0] - 689991) * 292 / (703963 - 689991)
    y0, y1 = (345.5, 659) if unit == "U1" else (1159, 1472)
    y = y0 - (xy[:, 1] - 1470000) * (y1 - y0) / 15000
    return np.c_[x, y]


def colorbar(im, unit):
    y0, y1, high = BARS[unit]
    # Use labelled levels only. U2 has no printed zero and 2.5 cm stands at y=1527.
    ticks = ([42, 193, 345, 496, 647, 798] if unit == "U1"
             else [855, 951, 1047, 1143, 1239, 1335, 1431, 1527])
    values = high - (10 if unit == "U1" else 2.5) * np.arange(len(ticks))
    fit = np.polyfit(ticks, values, 1)
    scale = dict(y=ticks, cm=values.tolist(), cm_per_px=round(float(fit[0]), 6),
                 intercept=round(float(fit[1]), 6), bottom_cm=round(float(np.polyval(fit, y1)), 2))
    y = np.arange(y0 + 2, y1 - 1)
    return im[y, 1088], np.polyval(fit, y), scale


def colours(image, table, xy):
    """Compare rendered colours at centres, preserving overplots and absent symbols."""
    im = np.asarray(image, int)
    summary, out = {}, []
    for unit, (x0, y0, x1, y1) in CUTS.items():
        rgb = im[y0:y1, x0:x1]
        coloured = rgb.max(axis=2) - rgb.min(axis=2) > 9
        labels, n = nd.label(coloured, np.ones((3, 3), int))
        areas = np.bincount(labels.ravel())
        centres = np.array(nd.center_of_mass(coloured, labels, range(1, n + 1)))[:, ::-1] + [x0, y0]
        pos = s2_position(xy, unit)
        palette, implied, scale = colorbar(im, unit)
        snaps = np.rint(pos).astype(int)
        shapecount = Counter(labels[y-y0, x-x0] for x, y in snaps)
        singleton_errors = []
        for i, (x, y) in enumerate(snaps):
            group = labels[y-y0, x-x0]
            size = areas[group] if group else 0
            rgb = im[y, x]
            d = np.linalg.norm(palette - rgb, axis=1)
            best = np.flatnonzero(d == d.min())
            if not group:
                status = "background"
            elif shapecount[group] > 1 or not 95 <= size <= 110:
                status = "touching"
            else:
                status = "separate"
            if status == "separate" and i not in {0, 8}:
                singleton_errors.append(hypot(*(pos[i] - centres[group - 1])) * 15000 / 313.5)
            estimate = "" if not group else round(float(implied[best].mean()), 2)
            out.append(dict(mark=f"S2{unit[-1]}-S{i+1:02d}", unit=unit, S1_row=i+1,
                            S1_cm=table[i][f"{unit}_cm"], x=int(x), y=int(y),
                            isolated_centroid_x=round(float(centres[group - 1, 0]), 2) if status == "separate" else "",
                            isolated_centroid_y=round(float(centres[group - 1, 1]), 2) if status == "separate" else "",
                            patch=int(group) if group else "", patch_pixels=int(size), status=status,
                            RGB=" ".join(map(str, rgb)), closest_bar_cm=estimate,
                            RGB_distance="" if not group else round(float(d.min()), 2)))
        # The remaining coloured object in each map is the volcano symbol.
        unresolved = [k for k in range(1, n+1) if k not in shapecount]
        if len(unresolved) != 1 or abs(centres[unresolved[0] - 1, 0] - 537) > 2:
            raise ValueError(f"Recheck unresolved coloured marks in S2 {unit}")
        summary[unit] = dict(legend=scale, isolated_station_errors=stats(singleton_errors),
                             coloured_patches_minus_vent=n - 1,
                             sampled=dict(Counter(r["status"] for r in out if r["unit"] == unit)))
    return out, summary


def build(cache=None, write=False):
    images = source_pixels(cache, write)
    table = survey()
    xy = station_xy(table)
    marks = read("locator-marks.csv") + read("cole-figure10.csv")
    controls = read("cole-map-controls.csv")
    detail, sites, report, _ = crosswalk(xy, table, controls, marks)
    colour, report["S2"] = colours(images["S2"], table, xy)
    return {"registration.csv": csv_rows(detail), "panel-matches.csv": csv_rows(sites),
            "colour-check.csv": csv_rows(colour), "registration.json": json_bytes(report)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Also compare the original JPEG streams against pinned PDFs")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    outputs = build(args.cache, args.write)
    for name, payload in outputs.items():
        out = AUDIT / name
        if args.write:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(payload)
        if out.read_bytes() != payload:
            raise ValueError(f"Check the regenerated {name}")
    print("St Vincent station maps verified")


if __name__ == "__main__":
    main()
