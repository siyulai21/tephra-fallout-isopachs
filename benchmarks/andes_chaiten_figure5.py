"""Check the Alfano (2011) composite map against its source stations and independent terrain."""
from collections import Counter
import json
from math import hypot

import numpy as np
from pyproj import Geod
from scipy.spatial import Delaunay

from benchmarks.andes_chaiten_registration import AUDIT, FOLDER, UTM_TO_GEO
from benchmarks.andes_chaiten_terrain5 import OFFSET, PIXEL
from benchmarks.european_airfall import read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

GEOD = Geod(ellps="WGS84")
METRES = np.array([82000, 111100])


def fine_sites(mapped):
    # For replicated points use the register at its reported precision.
    primary = {r["locality"]: r for r in read_csv(FOLDER / "Watt-G.csv")}
    for row in read_csv(FOLDER / "Martin-S1-S2.csv"):
        if row["sample"][0].isdigit():
            primary.setdefault(row["sample"], row)
    thesis = {}
    for r in read_csv(FOLDER / "Alfano-thesis-sites.csv"):
        lon, lat = UTM_TO_GEO.transform(float(r["easting"]), float(r["northing"]))
        thesis[r["station"]] = {"longitude": f"{lon:.8f}", "latitude": f"{lat:.8f}"}
    if set(thesis) != {r["link"] for r in mapped if r["id"].startswith("A1-")}:
        raise ValueError("Direct station register differs from the Fig. 1 inventory")
    return primary, thesis


def geographic(xy, lonlat, train):
    """Fit north-up longitude(x) and latitude(y) separately."""
    coords = np.zeros((3, 2))
    for j in range(2):
        coords[[j, 2], j] = np.linalg.lstsq(xy[train][:, [j, 2]], lonlat[train, j], rcond=None)[0]
    if coords[0, 0] <= 0 or coords[1, 1] >= 0:
        raise ValueError("Reversed registration axis")
    return coords


def residuals(computed, targets):
    return np.array([GEOD.inv(*point, *target)[2] for point, target in zip(computed, targets, strict=True)])


def diagnostics(errors, train):
    def describe(values):
        return dict(count=len(values), median_m=round(float(np.median(values)), 1), max_m=round(float(max(values)), 1))

    return {"train": describe(errors[train]), "test": describe(errors[~train])}


def terrain(panel):
    """Check the imagery separately. Plate symbols can be offset from relief."""
    rows = [r for r in read_csv(FOLDER / "Alfano-5-terrain-controls.csv") if r["id"].startswith(f"A5{panel}-")]
    valid = [r for r in rows if r["status"] in {"train", "test"}]
    xy = np.array([[float(r["x"]), float(r["y"]), 1.] for r in valid])
    points = np.array([[float(r["longitude"]), float(r["latitude"])] for r in valid])
    train = np.array([r["status"] == "train" for r in valid])
    coeff = geographic(xy, points, train)
    errors = residuals(xy @ coeff, points)
    for row in rows:
        row["residual_m"] = ""
    for r, e in zip(valid, errors, strict=True):
        r["residual_m"] = f"{e:.2f}"
    report = dict(coefficients=np.round(coeff, 11).tolist(), **diagnostics(errors, train))
    return coeff, report, rows


def check_transcript(mark, link, labels, leaders):
    k = link["label"]
    line = link["leader"]
    if (k and (k[0] != mark["panel"] or float(labels[k]["label_cm"]) <= 0)
            or (line and (not k or mark["panel"] != "c"))):
        raise ValueError(f"Conflicting map mark and label for {mark['index']}")
    if not k:
        return "", "", ""
    x, y = float(mark["x"]), float(mark["y"])
    distance = ""
    if line:
        r = leaders[line]
        ends = [(float(r[f"x{i}"]), float(r[f"y{i}"])) for i in (1, 2)]
        near, far = sorted(ends, key=lambda p: hypot(p[0]-x, p[1]-y))
        gap = hypot(near[0]-x, near[1]-y)
        if gap > 1.5:
            raise ValueError(f"Leader {line} misses mark {mark['index']}")
        distance = f"{gap:.3f}"
        x, y = far
    r = labels[k]
    # Distance to a simple rectangle around the type, using a 5–7 pt cap height.
    dy = 7 if mark["panel"] == "b" else 5
    gap = hypot(max(float(r["x"]) - x, x - float(r["right"]), 0),
                max(float(r["y"]) - y - dy, y - float(r["y"]), 0))
    if gap > 8:
        raise ValueError(f"Number too far from {mark['index']}: {gap}")
    return r["label_cm"], distance, f"{gap:.3f}"


def survey(panel, markers, links, labels, leaders, primary):
    direct = [r for r in markers if links[r["index"]]["linked_station"]]
    targets = [primary[links[r["index"]]["linked_station"]] for r in direct]
    if len(direct) != dict(a=179, b=21, c=69)[panel]:
        raise ValueError(f"Station count changed in Fig. 5{panel}")
    x = np.array([[float(r["x"]), float(r["y"]), 1.] for r in direct])
    p = np.array([[float(r["longitude"]), float(r["latitude"])] for r in targets])
    train = np.array([int(r["index"]) % 4 != 0 for r in direct])
    transform = geographic(x, p, train)
    errors = residuals(x @ transform, p)
    distances = np.linalg.norm((x @ transform - p) / transform[[0, 1], [0, 1]], axis=1)
    if max(distances) > 1:
        raise ValueError(f"Conflicting marker and station in Fig. 5{panel}")
    match = {s["index"]: i for i, s in enumerate(direct)}
    controls = Delaunay(x[train, :2])
    report = dict(coefficients=np.round(transform, 11).tolist(),
                  max_marker_residual_pt=round(float(max(distances)), 4), **diagnostics(errors, train))
    if panel == "a":
        image_matrix, reference = None, []
    else:
        image_matrix, report["terrain"], reference = terrain(panel)
    rows, differences = [], []
    for r in markers:
        k = r["index"]
        s = links[k]
        u = np.array([float(r["x"]), float(r["y"]), 1.])
        native = (u[:2] - OFFSET) / PIXEL
        lon, lat = u @ transform
        value, line_error, label_error = check_transcript(r, s, labels, leaders)
        width = abs(GEOD.inv(lon, lat, lon + transform[0, 0], lat)[2])
        height = abs(GEOD.inv(lon, lat, lon, lat + transform[1, 1])[2])
        entry = dict(id=f"A5{panel}-{int(k):03d}", **r, linked_station=s["linked_station"], label=s["label"],
                     label_cm=value, leader=s["leader"], line_gap_pt=line_error, label_gap_pt=label_error,
                     native_x=f"{native[0]:.4f}", native_y=f"{native[1]:.4f}",
                     longitude=f"{lon:.7f}", latitude=f"{lat:.7f}", in_train_hull="yes" if controls.find_simplex(u[:2]) >= 0 else "no",
                     width_m=f"{width * float(r['width']):.1f}", height_m=f"{height * float(r['height']):.1f}",
                     control="", reference_lon="", reference_lat="", residual_m="", residual_pt="",
                     terrain_lon="", terrain_lat="", terrain_vs_marks_m="")
        if k in match:
            i = match[k]
            entry.update(control="train" if train[i] else "test",
                         reference_lon=targets[i]["longitude"], reference_lat=targets[i]["latitude"],
                         residual_m=f"{errors[i]:.2f}", residual_pt=f"{distances[i]:.4f}")
        if image_matrix is not None:
            image_lon, image_lat = np.r_[native, 1.] @ image_matrix
            gap = GEOD.inv(lon, lat, image_lon, image_lat)[2]
            differences.append(gap)
            entry.update(terrain_lon=f"{image_lon:.7f}", terrain_lat=f"{image_lat:.7f}", terrain_vs_marks_m=f"{gap:.2f}")
        rows.append(entry)
    if differences:
        report["terrain_vs_marks_m"] = np.round(np.percentile(differences, [0, 50, 100]), 1).tolist()
    return rows, report, reference


def registration(mapped):
    markers = read_csv(FOLDER / "Alfano-5-markers.csv")
    links = {r["index"]: r for r in read_csv(FOLDER / "Alfano-5-links.csv")}
    labels = {r["id"]: r for r in read_csv(FOLDER / "Alfano-5-labels.csv")}
    leaders = {r["segment"]: r for r in read_csv(FOLDER / "Alfano-5-leaders.csv")}
    survey_counts = Counter((r["shape"], r["panel"]) for r in markers)
    joins = [s["linked_station"] for s in links.values() if s["linked_station"]]
    if (survey_counts != {("diamond", "a"): 208, ("diamond", "b"): 21, ("circle", "b"): 24, ("circle", "c"): 74}
            or list(links) != [r["index"] for r in markers] or len(joins) != len(set(joins))
            or set(labels) != {s["label"] for s in links.values() if s["label"]}
            or set(leaders) != {s["leader"] for s in links.values() if s["leader"]}):
        raise ValueError("Fig. 5 inventory changed")
    distal, proximal = fine_sites(mapped)
    if set(joins) != (set(distal) - {"07-02"}) | set(proximal):
        raise ValueError("Changed Fig. 5 station crosswalk")
    rows, readings, terrain_controls = [], {}, []
    for panel in "abc":
        mapping = proximal if panel == "c" else distal
        selected = [r for r in markers if r["panel"] == panel]
        points, diagnostics, checks = survey(panel, selected, links, labels, leaders, mapping)
        rows.extend(points)
        readings[panel] = diagnostics
        terrain_controls.extend(checks)
    return rows, readings, terrain_controls


def publication(rows, readings, terrain_controls):
    return {
        AUDIT / "alfano-5-sites.csv": csv_bytes(list(rows[0]), rows),
        AUDIT / "alfano-5-registration.json": (json.dumps(readings, indent=2) + "\n").encode(),
        AUDIT / "alfano-5-terrain.csv": csv_bytes(list(terrain_controls[0]), terrain_controls),
    }
