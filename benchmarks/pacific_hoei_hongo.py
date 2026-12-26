"""Cross-check the likely Hongō excavation for phase A. No fitting data are written."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon

from benchmarks.european_airfall import ROOT, json_bytes, read_csv
from benchmarks.japanese_caldera_airfall import GEOD
from benchmarks.pacific_fuji_registration import TO_WGS84
from benchmarks.pacific_hoei_magill import (
    E0, N0, WIDTH_M, HEIGHT_M, HEIGHT, WHOLE_HEIGHT, UTM, ARTICLE, FOLDER,
)
from benchmarks.pacific_hoei_miyaji import BASE, REVIEW, as_csv, require

SOURCE = BASE/"hongo-2002"
OUT = REVIEW/"hongo-2002"
LAYER = ROOT/"data/audits/fuji-1707/layer-table.csv"
PHASE = REVIEW/"magill-review/phase-marks.csv"
HS = REVIEW/"magill-review/whole-sequence.csv"
FIXED = {
    SOURCE/"controls.json": "55562a0160b5a0356e8406d3ae36969d720c6ead721700aaa4725d758b9c6ddc",
    SOURCE/"observations.csv": "a772161bf67c467229923de8ede74a89ae67e142625307eaf1c098c098844aae",
    SOURCE/"sources.csv": "03402b68eb44cab63eab49dcc79b01ea2e880801df0654f0b63646961199a7b3",
    LAYER: "ec15fad6402f43876c76f60f44ab7e475320fd6f51987697045429f0a18c480c",
    PHASE: "9955f40fe823ba4b82bf06c5b2ffb5297d113a83b5a5792b6f718baa15611d73",
    HS: "31b1d3cde80892123d294456f7c1891ec77059a2f3a65d0467a23a1ce73c7f14",
}
# JGD2011 on GRS80. Inverse to geographic, then use numerical equality to
# WGS84 here. No centimetre-level geodetic precision is intended.
MODERN = Transformer.from_crs(6677, 6668, always_xy=True)
TOKYO = Transformer.from_crs(30169, 4301, always_xy=True)


def check_publications(directory):
    for r in read_csv(SOURCE/"sources.csv"):
        path = (FOLDER if r["file"] == ARTICLE else directory)
        if path is not None:
            path = path/r["file"]
            if r["file"] == ARTICLE and not path.exists():
                print(f"{ARTICLE}: external article absent locally. PDF bytes not checked.")
                continue
            require(path.stat().st_size == int(r["bytes"]), f"Changed size at {path.name}")
            digest = sha256()
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(1048576), b""):
                    digest.update(chunk)
            require(digest.hexdigest() == r["sha256"], f"Changed source {path.name}")


def check_image(directory, fig):
    from PIL import Image
    with TemporaryDirectory() as tmp:
        page = str(fig["page"])
        subprocess.run(["pdfimages", "-f", page, "-l", page, "-png",
                        str(directory/"nenpou4.pdf"), str(Path(tmp)/"raw")], check=True)
        with Image.open(Path(tmp)/"raw-000.png") as im:
            require(list(im.size) == fig["pixel_size"], "Changed Fig. 19 extent")
            im = im.convert("L")
            require(sha256(im.tobytes()).hexdigest() == fig["sha256_L"], "Changed Fig. 19 pixels")
            ink = np.asarray(im) > 100
            require(ink[1442, 1742:1974].sum() == fig["dark_at_y1442_x1742_1973"], "10 m ruler")
            counts = [ink[y-5:y+6, x-5:x+6].sum() for x, y, _ in fig["landmarks_x_y_id"]]
            require(counts == fig["ink_11_by_11"], "Excavation corners")


def check_features(directory, medical):
    """Read three features in original OOXML, ignoring phonetic annotations."""
    with ZipFile(directory/"HIKN_ikou_rist.xlsx") as z:
        workbook = ElementTree.fromstring(z.read("xl/workbook.xml"))
        require(workbook.find(".//{*}sheet").get("name") == "HIKN遺構一覧", "Feature table")
        shared = ElementTree.fromstring(z.read("xl/sharedStrings.xml"))
        strings = ["".join(x.text or "" for x in item.findall("{*}t")+item.findall("{*}r/{*}t"))
                   for item in shared]
        sheet1 = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
        cells = {v.get("r"): v for v in sheet1.findall(".//{*}c")}

    def value(key):
        cell = cells[key]
        require(cell.find("{*}f") is None, f"Unexpected formula at {key}")
        raw = cell.findtext("{*}v")
        if raw is None:
            return None
        if cell.get("t") == "s":
            return strings[int(raw)]
        return float(raw)

    require(value("I2") == "深さ\n(cm)" and value("J2") == "底面標高\n(m)", "Feature depth units")
    for obs in medical["features"].values():
        n, *expected = obs
        values = [value(f"{k}{n}") for k in "ABCDEFGHIJ"]
        require(values == expected, f"Changed feature at row {n}")


def load(directory=None):
    for path, digest in FIXED.items():
        require(sha256(path.read_bytes()).hexdigest() == digest, f"Changed evidence at {path.name}")
    controls = json.loads((SOURCE/"controls.json").read_text(encoding="utf-8"))
    check_publications(directory)
    if directory is not None:
        check_image(directory, controls["fig_19"])
        check_features(directory, controls["medical"])
    return controls


def forward(wgs):
    return MODERN.transform(*wgs, direction="INVERSE")


def line_fit(px, start, step):
    # Published tick labels are equally spaced. Fit all at once, including ends.
    m = start+step*np.arange(len(px))
    slope, offset = np.polyfit(px, m, 1)
    maximum = max(abs(np.array(px)*slope+offset-m))
    return slope, offset, maximum


def sheet(grid, rotate=False):
    a, b, e = line_fit(grid["east_grid"], grid["start_e"], grid["step_e"])
    c, d, n = line_fit(grid["north_grid"], grid["start_n"], grid["step_n"])

    def transform(p):
        p = np.array(p)
        return (p[..., ::-1] if rotate else p)*[a, c]+[b, d]

    return transform, dict(east_m_per_pt=round(a, 6), east_m_at_zero=round(b, 5),
                           north_m_per_pt=round(c, 6), north_m_at_zero=round(d, 5),
                           max_axis_residual_m=round(max(e, n), 5))


def fit(source, target, affine=False):
    """Centre, then solve a similarity with the map frame's required handedness."""
    cs, ct = source.mean(0), target.mean(0)
    x, y = source-cs, target-ct
    if affine:
        m = np.linalg.lstsq(x, y, rcond=None)[0]
    else:
        u, s, vt = np.linalg.svd(x.T@y)
        m = (u@vt)*(math.fsum(s)/np.sum(x*x))
    require(np.linalg.det(m) < 0, "Expected conversion from pixels downward to north upward")
    return m, ct-cs@m


def one_fit(key, src, target, patches, bar, affine=False):
    m, q = fit(src, target, affine)
    residuals = np.linalg.norm(src@m+q-target, axis=1)
    out = patches@m+q
    rows = dict(trial=key, controls=len(src), rms_m=round(np.sqrt(np.mean(residuals**2)), 4),
                max_m=round(max(residuals), 4), bar_m=round(np.linalg.norm(m[0])*bar, 4),
                separation_m=round(math.dist(*out), 4))
    for name, pos in zip(("NW", "SE", "mid"), [*out, out.mean(0)], strict=True):
        for axis, value in zip(("e", "n", "lon", "lat"), [*pos, *MODERN.transform(*pos)], strict=True):
            rows[f"{name}_{axis}"] = round(value, 3 if axis in ("e", "n") else 8)
    return rows, out


def trials(controls, vertices):
    f = controls["fig_19"]
    marks = np.array(f["landmarks_x_y_id"])
    src, target = marks[:, :2].copy(), vertices[marks[:, 2]]
    patches, bar = np.array(f["patches"]), np.diff(f["ten_m_x"])[0]
    principal, out = one_fit("native", src, target, patches, bar)
    rows = [principal, one_fit("affine", src, target, patches, bar, True)[0]]
    previous = src.copy()
    previous[0, 0] = f["first_trial_x0"]
    rows.append(one_fit("initial-corner", previous, target, patches, bar)[0])
    for i, (_, _, idx) in enumerate(marks):
        keep = np.arange(len(src)) != i
        rows.append(one_fit(f"omit-{idx}", src[keep], target[keep], patches, bar)[0])
    # A second operator measured a separate rendering and used one local grid crossing.
    v = controls["fig_19_second"]
    other = np.array(v["popup_fig"])
    dest = ((np.array(v["popup_map"])-v["grid_en_px"])*[1, -1]/v["px_per_m"]+v["grid_en_m"])
    for label, ids in zip(("second", "second-8", "second-9"),
                          [np.arange(len(other)), *v["trims"]], strict=True):
        rows.append(one_fit(label, other[ids], dest[ids], np.array(v["patches"]), v["ten_m_px"])[0])
    return rows, out


def bezier_y(points, x):
    p = np.asarray(points)
    if p[0, 0] > p[-1, 0]:
        p = p[::-1]
    require(np.all(np.diff(p[:, 0]) > 0) and p[0, 0] < x < p[-1, 0], "Check profile interpolation")
    a, b = 0., 1.
    for _ in range(60):
        t = (a+b)/2
        w = 1-t
        xx, y = np.array([w**3, 3*t*w*w, 3*t*t*w, t**3])@p
        if xx < x:
            a = t
        else:
            b = t
    return y


def host_graphic(v):
    # The floor ash at SU20 is a different urban deposit. No phase-specific reading.
    delta = bezier_y(v["floor"], v["x"])-bezier_y(v["top"], v["x"])
    half = math.fsum(v["line_widths"])/2
    cm = 100/(v["m_x"][1]-v["m_x"][0])
    return dict(apparent_cm=round(cm*delta, 4), line_only_low_cm=round(cm*(delta-half), 4),
                line_only_high_cm=round(cm*(delta+half), 4))


def one_kml(path):
    selected = [row for row in read_csv(path) if row["loc_id"] == "72"]
    require(len(selected) == 1, f"Unexpected Hongō count in {path.name}")
    return selected[0]


def cells(lonlat):
    east, north = UTM.transform(*lonlat)
    return {name: (round((east-E0)*w/WIDTH_M), round((north-N0)*h/HEIGHT_M))
            for name, w, h in (("A", 750, HEIGHT), ("HS", 900, WHOLE_HEIGHT))}


def station():
    original, a, hs = (one_kml(p) for p in (LAYER, PHASE, HS))
    require(original["A"] == a["point_label"] == "0.02kg/m^2", "Check the phase A numeral")
    require(a["phase"] == "A" and a["measured_x"] == a["fig5_x"] == "0", "Check A plot pair")
    require(hs["measured_x"] == "2", "Check HS plot")
    ll = (float(original["longitude"]), float(original["latitude"]))
    grid = cells(ll)
    for k, r in (("A", a), ("HS", hs)):
        require(grid[k] == (int(r["map_x"]), int(r["map_y"])), f"Check map pairing in {k}")
    return ll


def ward(data, original):
    """Locate two labels in the path. The local grid references true north."""
    north_d, minutes, seconds = data["west_of_true_dms"]
    angle = north_d+minutes/60+seconds/3600
    base = MODERN.transform(*data["en_A1"])
    start = np.array(data["pt_A1"])
    span = np.array(data["pt_R18"])-start
    scale = 17*data["spacing_m"]/span

    def locate(pt):
        e, n = (np.array(pt)-start)*[1, -1]*scale
        lon, lat, _ = GEOD.fwd(*base, math.degrees(math.atan2(e, n))-angle, math.hypot(e, n))
        return forward((lon, lat))

    edge = LineString([locate(p) for p in data["SE_edge"]])
    dist = edge.distance(Point(forward(original)))
    return {code: locate(data[code]) for code in ("SD236", "SD340")}, round(dist, 3)


def medical_building(data):
    """Locate SD4301 section b and SP4313 in Hongō report 14, attached plan 3."""
    grid = data["grid"]

    def crossing(key):
        a, b = np.array(grid["Dn"])
        c, d = np.array(grid[key])
        return a+(b-a)*np.linalg.solve(np.column_stack([b-a, c-d]), c-a)[0]

    start = crossing("211")
    delta = crossing("221")-start
    mpp = math.dist(*data["grid_en_m"].values())/np.linalg.norm(delta)
    x, y = delta
    rotation = np.array([[y, -x], [-x, -y]])/np.linalg.norm(delta)

    def locate(p):
        return (np.asarray(p)-start)@rotation*mpp+data["grid_en_m"]["Dn211"]

    check_dk = locate(grid["Dk"])[:, 0]+6450
    check_dt = locate(grid["Dt"])[:, 0]+6405
    # The two published plans share scale. Pure translation t approximates the
    # label positions without treating the type as precise ground control.
    pairs = np.array(list(data["control_labels_92_and_3"].values()))
    offsets = pairs[:, 1]-pairs[:, 0]
    t = offsets.mean(axis=0)
    labels = np.linalg.norm(offsets-t, axis=1)*mpp
    ab = locate(np.array(data["b_bprime"])+t)
    top = {k: round(float(r[-1])+float(r[-2])/100, 3) for k, r in data["features"].items()}
    details = {
        "scale_m_per_100_pt": round(mpp*100, 5),
        "max_other_grids_residual_m": round(max(abs(np.r_[check_dk, check_dt])), 3),
        "translation_pt": [round(x, 3) for x in t],
        "max_disagreement_label_m": round(max(labels), 3),
        "printed_transect_label_spacing_m": round(math.dist(*ab), 3),
        "feature_top_elevations_m": top,
    }
    positions = {"SD4301": ab.mean(0), "SP4313": locate(data["SP4313"]), "SP4028": locate(data["SP4028"])}
    return positions, details


def sites_table(points, polys, original):
    src = cells(original)
    sites = []
    for code, (role, p) in points.items():
        q = Point(p)
        lonlat = MODERN.transform(*p)
        grid = cells(lonlat)
        row = dict(key=code, description=role, easting_m=round(p[0], 3), northing_m=round(p[1], 3),
                   longitude=round(lonlat[0], 8), latitude=round(lonlat[1], 8),
                   from_72_m=round(GEOD.inv(*original, *lonlat)[2], 3))
        for k, poly in polys.items():
            # Negative is inside the digitised outline, positive outside.
            row[f"{k}_edge_m"] = round(poly.exterior.distance(q)*(-1 if poly.contains(q) else 1), 3)
        for k, (x, y) in grid.items():
            row[f"{k}_x"] = x
            row[f"{k}_y"] = y
            row[f"{k}_published_cell"] = (x, y) == src[k]
        sites.append(row)
    return sites


def build(controls):
    ref, old = controls["sheet_2024"], controls["annual_4"]
    project, calibration = sheet(ref)
    project_old, old_cal = sheet(old, True)
    outlines = {k: project(v) for k, v in ref["outlines"].items()}
    polys = {k: Polygon(p) for k, p in outlines.items()}
    require(all(p.is_valid and p.area > 0 for p in polys.values()), "Check excavation polygons")
    checks, patches = trials(controls, outlines["66-1"])
    require(all(polys["66-1"].contains(Point(p)) for p in patches), "Ash outside excavation")
    mid = patches.mean(0)
    first = Polygon(project_old(old["outline"])).centroid.coords[0]
    inferred = forward(TO_WGS84.transform(*TOKYO.transform(*first)))
    xy = {k: p.centroid.coords[0] for k, p in polys.items()}
    original = station()
    paths, edge = ward(controls["ward"], original)
    medical, hkn = medical_building(controls["medical"])
    points = {
        "72": ("Miyaji KML loc-id 72", forward(original)),
        "66-1": ("YGS02 outline centroid", xy["66-1"]),
        "NW": ("YGS02 northwestern hatch centre", patches[0]),
        "SE": ("YGS02 southeastern hatch centre", patches[1]),
        "mid": ("YGS02 hatch midpoint", mid),
        "66-2": ("YGS04 outline centroid", xy["66-2"]),
        "23": ("Ward A simplified outline centroid", xy["23"]),
        "SD236": ("Ward A west path label", paths["SD236"]),
        "SD340": ("Ward A south steps label", paths["SD340"]),
        "22": ("HF site label only", project(ref["marks"]["22"])),
        "24": ("Medical Education and Research site label", project(ref["marks"]["24"])),
        "SD4301": ("Approximate section b midpoint", medical["SD4301"]),
        "SP4313": ("Building foundation label", medical["SP4313"]),
        "SP4028": ("Separate compacted foundation label", medical["SP4028"]),
        "55": ("Second Central Clinical Building label only", project(ref["marks"]["55"])),
        "93": ("Itō centre site label only", project(ref["marks"]["93"])),
        "OKS07": ("Oiwake dormitory survey grid A1 only", controls["oiwake_A1_en_m"]),
        "old": ("Annual 4 unpartitioned 66 centroid assuming Tokyo datum", inferred),
        "modern": ("Annual 4 unpartitioned 66 centroid assuming JGD2011", first),
        "shift": ("KML numerals treated as Tokyo datum", forward(TO_WGS84.transform(*original))),
    }
    results = {
        "transforms.csv": as_csv(checks),
        "positions.csv": as_csv(sites_table(points, polys, original)),
    }
    observations = {r["id"]: r for r in read_csv(SOURCE/"observations.csv")}
    for r in observations.values():
        require(r["position"] in points, f"Check site {r['id']}")
    a, whole = [float(observations[k]["number"])/10 for k in ("M15-A", "M15-HS")]
    meta = {
        "sha256_inputs": {str(k.relative_to(ROOT)): v for k, v in FIXED.items()},
        "sha256_outputs": {k: sha256(b).hexdigest() for k, b in results.items()},
        "modern": calibration,
        "annual_4": old_cal,
        "annual_4_66_centroid_assuming_Tokyo_distance_to_66_1_m": round(math.dist(inferred, xy["66-1"]), 3),
        "annual_4_66_centroid_assuming_JGD2011_distance_to_66_1_m": round(math.dist(first, xy["66-1"]), 3),
        "outline_area_m2": {k: round(p.area, 2) for k, p in polys.items()},
        "distance_72_ward_SE_edge_m": edge,
        "site_24": hkn,
        "SU20_floor_at_layer_6": host_graphic(controls["su_20"]),
        "hypothesis": {
            "loc_id": 72, "possible_excavation": "YGS02", "location_rule": "mid",
            "longitude": round(MODERN.transform(*mid)[0], 5),
            "latitude": round(MODERN.transform(*mid)[1], 5),
            "phase_A_cm_approx": a, "whole_cm_approx": whole,
            "qualification": "Location inferred. Dimensions from Magill et al. p. 4. No second reading.",
        },
    }
    results["receipt.json"] = json_bytes(meta)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, help="Also check external PDFs, Fig. 19 raster and site 24 workbook")
    p.add_argument("--verify", action="store_true", help="Compare to the frozen audit without writing")
    args = p.parse_args()
    results = build(load(args.directory))
    for name, data in results.items():
        if args.verify:
            require((OUT/name).read_bytes() == data, f"Regenerate Hongō control {name}")
        else:
            OUT.mkdir(exist_ok=True, parents=True)
            (OUT/name).write_bytes(data)
    print("Hongō, one candidate locality. No new phase thickness or fit.")


if __name__ == "__main__":
    main()
