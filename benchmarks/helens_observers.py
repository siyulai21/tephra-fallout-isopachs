"""Additional eyewitness tests for the 18 May 1980 Mount St. Helens fallout.

Fig. 35 locations are observer positions at the eruption. Do not move mobile
witnesses back to them. Topographic envelopes are sensitivity scenarios, never
a point position or probability distribution for a mountaineer.
"""
import argparse
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pyproj import Geod, Transformer

from benchmarks.european_airfall import ROOT, read_csv

SOURCE = ROOT / "data/sources/mount-st-helens-1980/reinspection"
UTM = Transformer.from_crs(4326, 32610, always_xy=True)
GEOD = Geod(ellps="WGS84")
METERS_PER_PIXEL = 10000 / (1646-1264)  # pp1250-p54, Fig. 35, bar at y=2623
ORIGIN = np.asarray([1634., 2311.])     # map symbol 0 (aircraft), for conditioning only
GNIS = "observer-gnis.txt"
DEM = "observer-elevation.csv.gz"


def extract(gnis, terrain, verify):
    """Extract the two small source subsets when full public files are available."""
    inventory = {r["url"].split("/")[-1]: r for r in read_csv(SOURCE / "survey-sources.csv")}
    for path, key in [(gnis, "DomesticNames_WA_Text.zip"), (terrain, "USGS_1_n47w122.tif")]:
        if sha256(path.read_bytes()).hexdigest() != inventory[key]["sha256"]:
            raise ValueError(f"Wrong source edition for {path}")
    with ZipFile(gnis) as archive:
        raw = archive.read("Text/DomesticNames_WA.txt").decode("utf-8-sig").splitlines()
    used = {row["feature_id"] for row in read_csv(SOURCE / "observer-controls.csv")}
    retained = [r for r in raw[1:] if r.split("|")[0] in used]
    if len(retained) != len(used):
        raise ValueError("Missing or repeated place name")
    names = ("\n".join([raw[0], *retained])+"\n").encode()
    with Image.open(terrain) as im:
        sx, sy, _ = im.tag_v2[33550]
        _, _, _, x0, y0, _ = im.tag_v2[33922]
        heights = np.asarray(im)
    rows, cols = np.where(heights >= 3000)
    lines = ["x_index,y_index,lon_nad83,lat_nad83,m_navd88"]
    for i, j in zip(rows, cols, strict=True):
        lon, lat = x0 + (j+.5) * sx, y0 - (i+.5) * sy
        lines.append(f"{j},{i},{lon:.9f},{lat:.9f},{heights[i,j]:.9g}")
    cells = ("\n".join(lines)+"\n").encode()
    if verify:
        if names != (SOURCE / GNIS).read_bytes() or cells != gzip.decompress((SOURCE / DEM).read_bytes()):
            raise ValueError("Geographic source extracts do not match")
    else:
        (SOURCE / GNIS).write_bytes(names)
        with (SOURCE / DEM).open("wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as out:
            out.write(cells)


def marker(row):
    return float(row["x_px"]), float(row["y_px"])


def distance(point, other):
    return GEOD.inv(*point, *other)[2]


def controls(source):
    with (source / GNIS).open(encoding="utf8") as f:
        places = {r["feature_id"]: r for r in csv.DictReader(f, delimiter="|")}
    controls = read_csv(source / "observer-controls.csv")
    for row in controls:
        p = places[row["feature_id"]]
        if p["feature_name"] != row["place"]:
            raise ValueError("GNIS feature ID does not match observer map")
        row.update(longitude=p["prim_long_dec"], latitude=p["prim_lat_dec"])
    return controls


def point(row):
    return float(row["longitude"]), float(row["latitude"])


def solve(rows):
    xy = np.array([marker(r) for r in rows]) - ORIGIN
    en = np.column_stack(UTM.transform(*zip(*(point(r) for r in rows))))
    coef, _, rank, _ = np.linalg.lstsq(np.column_stack((xy, np.ones(len(rows)))), en, rcond=None)
    if rank < 3:
        raise ValueError("Fig. 35 controls do not constrain the affine fit")
    return coef


def predict(coef, position):
    e, n = np.r_[np.array(position) - ORIGIN, 1.] @ coef
    return UTM.transform(e, n, direction="INVERSE")


def registration(source):
    items = controls(source)
    fit = [r for r in items if r["role"] == "fit"]
    coef = solve(fit)
    omitted = [solve(fit[:i] + fit[i+1:]) for i in range(len(fit))]
    rows = []
    for row in items:
        if row["role"] == "summit":
            continue
        xy, dst = marker(row), point(row)
        loc = predict(coef, xy)
        deletion = ""
        if row in fit:
            deletion = f"{distance(predict(omitted[fit.index(row)], xy), dst):.1f}"
        rows.append(dict(**row, predicted_lon=f"{loc[0]:.7f}", predicted_lat=f"{loc[1]:.7f}",
                         mismatch_m=f"{distance(loc, dst):.1f}", deletion_m=deletion))
    max_error = max(max(float(r["deletion_m"] or 0), float(r["mismatch_m"])) for r in rows)
    return rows, coef, omitted, max_error


def nearest(sample, catalogue):
    return min((distance(sample, p), k) for k, p in catalogue.items())


def near_any(lon, lat, catalogue):
    """Nearest survey site to a finite set of elevation cells, using ellipsoidal distance."""
    origin = (lon[0], lat[0])
    def minimum(dst):
        return float(np.min(distance((lon, lat), (np.full_like(lon, dst[0]), np.full_like(lat, dst[1])))))
    radius = np.max(distance((lon, lat), (np.full_like(lon, origin[0]), np.full_like(lat, origin[1]))))
    best = nearest(origin, catalogue)
    for k, dst in catalogue.items():
        if distance(origin, dst) - radius <= best[0]:
            best = min(best, (minimum(dst), k))
    return best


def depth_mm(value):
    return f"{25.4*sum(Fraction(token) for token in value.split()):g}" if value else ""


def inventory(source, vent, survey, marks):
    residuals, coef, omitted, error = registration(source)
    vent = tuple(vent)
    positions = {"accepted": {r["id"]: point(r) for r in survey if r["kind"]},
                 "excluded": {r["id"]: point(r) for r in survey if not r["kind"] and r["longitude"]},
                 "symbol": {k: point(r) for k, r in marks.items()}}
    result = []
    for row in read_csv(source / "observer-sites.csv"):
        if not row["x_px"]:
            continue
        xy = marker(row)
        actual = predict(coef, xy)
        motion = max(distance(actual, predict(other, xy)) for other in omitted)
        rad = 10 * np.linalg.svd(coef[:2], compute_uv=False)[0]
        az, _, span = GEOD.inv(*vent, *actual)
        dx, dy = np.array(xy) - ORIGIN
        nominal = GEOD.fwd(*vent, np.degrees(np.arctan2(dx, -dy)),
                           METERS_PER_PIXEL * np.hypot(dx, dy))[:2]
        check = distance(actual, nominal)
        screen = rad + max(error, motion, check)
        status = dict(site=row["site"], x_px=row["x_px"], y_px=row["y_px"],
                      longitude=f"{actual[0]:.7f}", latitude=f"{actual[1]:.7f}",
                      from_survey_vent_m=f"{span:.1f}", azimuth_deg=f"{az%360:.2f}",
                      symbol_radius_m=f"{rad:.1f}", max_deletion_shift_m=f"{motion:.1f}",
                      vent_bar_shift_m=f"{check:.1f}", screen_m=f"{screen:.1f}")
        for kind, candidates in positions.items():
            gap, key = nearest(actual, candidates)
            status["nearest_"+kind], status[kind+"_m"] = key, f"{gap:.1f}"
        result.append(status)
    geometry = dict(pixel_origin=ORIGIN.astype(int).tolist(), frame="EPSG:32610", basis=["dx", "dy", "1"],
                    coefficients=np.round(coef, 7).tolist(), bar_px=[[1264, 2623], [1646, 2623]],
                    bar_km=10, recovered_bar_km=round(distance(predict(coef, (1264, 2623)),
                                                               predict(coef, (1646, 2623)))/1000, 3),
                    largest_control_error_m=error, role="External eyewitness locations only")
    depths = []
    for r in read_csv(source / "observer-depths.csv"):
        depths.append(dict(**r, from_mm=depth_mm(r["from_inches"]), to_mm=depth_mm(r["to_inches"])))
    return residuals, geometry, result, depths


def terrain_samples(source):
    """Return terrain cells for each of three position scenarios per mountain."""
    summits = {r["place"]: point(r) for r in controls(source) if r["role"] == "summit"}
    with gzip.open(source / DEM, "rb") as f:
        lon, lat, elevation = np.loadtxt(f, delimiter=",", usecols=(2, 3, 4), skiprows=1, unpack=True)
    for row in read_csv(source / "observer-depths.csv"):
        if not row["height_m"]:
            continue
        site = row["site"]
        summit = summits[{"75N": "Mount Rainier", "50Ea": "Mount Adams"}[site]]
        sep = distance((lon, lat), (np.full_like(lon, summit[0]), np.full_like(lat, summit[1])))
        region = sep < 10000
        if row["aspect"] == "S":
            region &= lat < summit[1]
        diff = abs(elevation - int(row["height_m"]))
        for band in (50, 100, 200):
            use = region & (diff <= band)
            yield site, band, lon[use], lat[use]


def scenarios(source, locations, vent, survey):
    """Return georeferencing sensitivity samples and a reproducible spatial screen."""
    probes = []
    for row in locations:
        if row["site"] not in {"20N", "22N", "8SE", "8W", "15E"}:
            continue
        lon, lat = point(row)
        for radius in (float(row["screen_m"]), 2000):
            ring = [(lon, lat)] + [GEOD.fwd(lon, lat, az, fraction * radius)[:2]
                                   for fraction in (.5, 1.) for az in range(0, 360, 5)]
            probes.append((row["site"], f"map-{radius:g}m", *map(np.asarray, zip(*ring))))
    for site, band, lon, lat in terrain_samples(source):
        probes.append((site, f"terrain-{band}m", lon, lat))
    accepted = {r["id"]: point(r) for r in survey if r["kind"]}
    excluded = {r["id"]: point(r) for r in survey if not r["kind"] and r["longitude"]}
    for name, kind, lon, lat in probes:
        span = distance((lon, lat), (np.full_like(lon, vent[0]), np.full_like(lat, vent[1])))
        hits = dict(site=name, scenario=kind, points=len(lon),
                    lon_min=f"{lon.min():.7f}", lon_max=f"{lon.max():.7f}",
                    lat_min=f"{lat.min():.7f}", lat_max=f"{lat.max():.7f}",
                    vent_min_km=f"{span.min()/1000:.3f}", vent_max_km=f"{span.max()/1000:.3f}")
        for key, candidates in [("accepted", accepted), ("excluded", excluded)]:
            gap, station = near_any(lon, lat, candidates)
            hits["nearest_"+key], hits[key+"_m"] = station, f"{gap:.1f}"
        yield hits, lon, lat


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-extract public Washington GNIS and 3DEP geographic checks")
    parser.add_argument("--gnis", type=Path, required=True)
    parser.add_argument("--terrain", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    extract(args.gnis, args.terrain, args.verify)
