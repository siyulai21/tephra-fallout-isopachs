"""Recover one post-eruption LP-212 section without editing the published 282-site edition.

The control, source and sensitivity tables are exact byte streams. Export to
an ignored directory with --export PATH. Only --write updates the supplement.
--external PATH checks original files. --download also retrieves missing files.
"""
from __future__ import annotations

import argparse
import csv
import gzip
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import shapely

from benchmarks.european_airfall import COLUMNS, json_bytes, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes
from benchmarks.tajogaite_airfall import AUDIT, FITTING, GEOD, PROJECT, REPORTED, SRC, VENT, lava_footprints
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.fitting import MARKER, fitting_bytes
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular.geometry import DEFAULT_CONTINUATION, Continuation
from src.empirical_isopach.models.wrapped_angular.packet import protocol


DEST = AUDIT / "las-manchas"
LON = "-17.878136"
LAT = "28.606552"
LM = (float(LON), float(LAT))
DEPTH = "100"
DOI23 = "https://doi.org/10.1126/sciadv.ade7641"
DOI24 = "https://doi.org/10.1029/2024GC011491"
REF = (f"Dayton et al. (2023), {DOI23}, supplement pp. 2 and 9, Las Manchas section. "
       f"Dayton et al. (2024), {DOI24}, Fig. 1d and section 2. One section, 17 January 2022.")
PRIOR = {
    REPORTED: "85148368a638336622c55dca2629c65912dfcc04dca484872da517ba69fbaa58",
    FITTING: "8a8cecf35cfec06baba2ceb60fc9f4d50d2214a2974dbc24b6c8d74705c48cfe",
    AUDIT / "localities.csv": "6e5a717064a42bea2c373db8a7b85e7f0545622e96c9e033a166bfe2aae4a0d5",
    SRC / "emsr546-areas.zip": "ca443d518152f21a9d39078765385ab980096dce0095bf85799a9ba0ee9850e4",
    SRC / "la-palma-ign-2026.geojson.gz": "887bcfb7127c6eaf73d86d4f757b7fa215fec2095d60a7b62bafd9b4e796b3e0",
}
PAPER = "https://pmc-oa-opendata.s3.amazonaws.com/PMC9908012.1/"
ID = "3d35f03a09054a6b8daf446d8ba5d353"
SERVICE = "https://services.arcgis.com/hkQNLKNeDVYBjvFE/arcgis/rest/services/carreteras/FeatureServer/2"
QUERY = ("/query?where=1%3D1&geometry=218050%2C3167283%2C219050%2C3168283&geometryType=esriGeometryEnvelope"
         "&inSR=32628&outSR=32628&outFields=%2A&f=json")
ORTHO = ("https://www.ign.es/wms/pnoa-historico?service=WMS&request=GetMap&version=1.3.0&crs=EPSG:32628"
         "&layers=PNOA20{}&styles=&bbox=218490,3167723,218610,3167843&format=image/jpeg&width=800&height=800")
EXTERNAL = {
    "dayton-aws-paper.pdf": (PAPER + "PMC9908012.1.pdf",
                            "8f7db0f26b4a173305c7bb5f4bfb2ff04389b5e9dfba138b656f7290c10b7451"),
    "dayton-aws-sm.pdf": (PAPER + "sciadv.ade7641_sm.pdf",
                         "8d31eabce6ce88440c6484db2f87a6f2c417ccf4239b0a212f2e6e505fe96071"),
    "dayton-gc-paper.pdf": ("https://uu.diva-portal.org/smash/get/diva2:1880597/FULLTEXT01.pdf",
                           "072138e3369fab10bbc565b364b9f812f6eba87ef2bb218846bab1331b0d71da"),
    "lm-fs-meta.json": (f"https://www.arcgis.com/sharing/rest/content/items/{ID}?f=json",
                       "11bcb5cfc46ff164c866a4f7e333c947004e6c427547486bb854c5f2d2b9348c"),
    "lm-red-info.json": (SERVICE + "?f=json",
                        "330116968ac2a907cec6c0ce1f5b5500a56d67b7a19af2a0e1cb24eaebcc1495"),
    "lm-red.json": (SERVICE + QUERY, "826bae065def6dee5ff7615e15b599999d60bd3dbbdc9c9f7cdc75a48cae65f0"),
    "lm-ortho21.jpg": (ORTHO.format(21), "ba4b75cceb6658f55fb33abf6bc713f75a94645cc8a978ffb78238cb6853bcd5"),
    "lm-ortho24.jpg": (ORTHO.format(24), "b8f08510368f2d0f13ada62768b9984dc7a3cbe6ab1eb5b5b5b5399d7d596f76"),
}
SCENARIOS = ("omit", "section", "bound", "section-omit-R13")
PROBES = ("LM", "R13", "LP67", "LP39", "LP64", "LP35", "S004", "S415", "R18", "R14", "LP34", "R12", "S268")
RADIUS = 100  # metres. Includes the nearest prior point with an early minimum, R13 only.


def digest(blob):
    return sha256(blob).hexdigest()


def raw(folder, name, download):
    path = folder / name
    url, expected = EXTERNAL[name]
    if not path.exists() and download:
        with urlopen(url, timeout=120) as response:
            payload = response.read()
        if digest(payload) != expected:
            raise ValueError(f"Upstream edition changed for {name}")
        path.write_bytes(payload)
    payload = path.read_bytes()
    if digest(payload) != expected:
        raise ValueError(f"Unexpected local digest for {name}")
    return payload


def road_extract(folder, download=False):
    """Check the three original papers and reproduce the public road and imagery extracts."""
    data = {name: raw(folder, name, download) for name in EXTERNAL}
    meta, info, routes = (json.loads(data[k]) for k in ("lm-fs-meta.json", "lm-red-info.json", "lm-red.json"))
    roads = [r for r in routes["features"] if r["attributes"]["NOMENCLATU"] == "LP-212"]
    if (meta["id"] != ID or info["serviceItemId"] != ID or info["id"] != 2 or len(roads) != 1
            or routes["spatialReference"]["wkid"] != 32628 or roads[0]["attributes"]["OBJECTID"] != 40):
        raise ValueError("Unexpected road features")
    keep = ("id", "modified", "created", "title", "owner", "accessInformation", "url", "licenseInfo")
    road = dict(item={key: meta[key] for key in keep}, editingInfo=info["editingInfo"],
                serviceLayer=info["id"], spatialReference=routes["spatialReference"], feature=roads[0])
    return {"lp212.json": json_bytes(road), **{k: v for k, v in data.items() if k.endswith(".jpg")}}


def check_prior():
    for path, expected in PRIOR.items():
        if digest(path.read_bytes()) != expected:
            raise ValueError(f"Expected the original 282-location edition at {path.name}")


def point():
    return dict(EvidenceID="LM", Site="Las Manchas LP-212", Lon=LON, Lat=LAT, Thickness=DEPTH,
                **{"Vent Lon": f"{VENT[0]:.9f}", "Vent Lat": f"{VENT[1]:.9f}"},
                Kind="measurement", Limit_cm="", Lower_cm="", Upper_cm="", Reference=REF)


def scenario_tables():
    """Keep the one-sided stress test distinct from any ordinary catalogue transformation."""
    check_prior()
    existing = read_csv(REPORTED)
    previous = read_csv(FITTING)
    if len(existing) != 282 or fitting_bytes(REPORTED) != FITTING.read_bytes():
        raise ValueError("Unexpected 282-location release")
    sites = [s for s in existing if GEOD.inv(*LM, float(s["Lon"]), float(s["Lat"]))[2] <= RADIUS]
    if [s["EvidenceID"] for s in sites] != ["R13"]:
        raise ValueError("Check overlap with prior fitting locations")
    clean = [s for s in existing if s["EvidenceID"] != "R13"]
    measured = point()
    lower = dict(measured, Kind="lower_limit", Thickness="", Limit_cm=DEPTH)
    # Preserve the 20 original points fitted at their reported minima. Only
    # the new LM record gets an event likelihood in the bound experiment.
    stress = csv_bytes([*COLUMNS, MARKER], [*previous, {**lower, MARKER: ""}])
    result = {"omit": (REPORTED.read_bytes(), FITTING.read_bytes())}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "reported.csv"
        for name, base, row in (("section", existing, measured), ("bound", existing, lower),
                                ("section-omit-R13", clean, measured)):
            reported = csv_bytes(COLUMNS, [*base, row])
            path.write_bytes(reported)
            fitted = fitting_bytes(path)
            if name == "bound":
                if read_csv_from_bytes(fitted)[-1] != {**measured, MARKER: DEPTH}:
                    raise ValueError("Ordinary point conversion changed")
                fitted = stress
            result[name] = reported, fitted
    return result


def read_csv_from_bytes(blob):
    return list(csv.DictReader(io.StringIO(blob.decode("utf-8-sig"), newline="")))


def load_table(blob):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "input.csv"
        path.write_bytes(blob)
        data, meta = read_observations(path)
    axis = EarthDomain.wgs84(VENT[1]).axis_scale
    geometry = Continuation.from_training(DEFAULT_CONTINUATION, data.xy, axis, data.xy)
    if tuple(meta["vent_lonlat"]) != VENT:
        raise ValueError("Unexpected vent")
    return data, meta, geometry


def identities(tables):
    records = {}
    for name in SCENARIOS:
        reported, fitted = tables[name]
        data, meta, geometry = load_table(fitted)
        lower = int(data.lower_censored.sum())
        minima = int(data.reported_minimum.sum())
        n = len(data.xy)
        if (lower != int(name == "bound") or data.censored.sum() != lower
                or minima != 20 - int(name == "section-omit-R13") or n != 282 + int(name in ("section", "bound"))):
            raise ValueError(f"Reconcile observation classes in {name}")
        records[name] = dict(n=n, n_measured=n-lower-minima, n_minima_fitted_as_points=minima,
                             n_lower_likelihood=lower, reported_sha256=digest(reported),
                             fit_sha256=meta["input_sha256"], mode=geometry.mode, protocol=protocol(geometry.mode))
    return records


def tape_check():
    """An oblique tape supports a scale check only. No measurement is derived from the image."""
    cm = np.arange(30., 100., 10.)
    y = np.array([362., 459., 551., 631., 707., 779., 844.])
    # Approximate centre of each printed double digit, in the native 2024 Fig. 1d raster.
    def projective(d, pixels):
        design = np.column_stack([np.ones_like(d), d, -pixels*d])
        a, b, c = np.linalg.lstsq(design, pixels, rcond=None)[0]
        if c <= 0. or b <= a*c:
            raise ValueError("Recheck tape labels and perspective")
        return (lambda v: (a+b*v)/(1.+c*v)), (lambda row: (row-a)/(b-c*row))

    forward, inverse = projective(cm, y)
    left_out = []
    for j, v in enumerate(cm):
        test, _ = projective(np.delete(cm, j), np.delete(y, j))
        left_out.append(abs(test(v)-y[j]))
    # Perturb label centres at the corners of a +/-3 native pixel box.
    # This is a finite diagnostic, without probability or global range claims.
    cases = []
    for changes in product((-3., 3.), repeat=len(y)):
        _, revised = projective(cm, y+changes)
        cases.extend([revised(890.), revised(898.)])
    return dict(source="Dayton et al. 2024 Fig. 1d, PDF page 3, JPEG object 267, native 828 x 1051",
                jpeg_sha256="d77a7f37706c6eadd0b4a9d890f58db7dc9c5ef727c8c281350931cac4a0e480",
                unit_assumed="cm", labels=cm.astype(int).tolist(), label_centre_y_px=y.astype(int).tolist(),
                successive_pixel_spacings=np.diff(y).astype(int).tolist(),
                residual_max_px=round(float(np.max(np.abs(forward(cm)-y))), 2),
                deletion_residual_max_px=round(float(max(left_out)), 2),
                implied_frame_top_reading=round(float(inverse(0)), 2),
                extrapolated_casing_end_y_px=894, implied_casing_end_reading=round(float(inverse(894)), 2),
                perturbations=len(cases), perturbed_readings=[round(float(q), 2) for q in (min(cases), max(cases))],
                native_2023_S1=dict(jpeg_object=29, width_px=520, height_px=653,
                                    jpeg_sha256="72e36380bef1f93790343cec82c64ec1f3559d7185576644b0d5d2c8dfc08946",
                                    horizontal_20cm_x_px=[300, 425],
                                    vertical_transitions_y_px=[7, 68, 129, 190, 251, 312, 373, 435, 496, 557]))


def route_diagnostics(road_blob):
    """Along-road and perpendicular offsets in projected metres. Use no inverse fitted model."""
    if digest(road_blob) != "2cc1c3b01fa947e8ff64d2525d1ba64d5f49e54b44bb780da5da0dcefa15b627":
        raise ValueError("Unexpected LP-212 evidence")
    paths = json.loads(road_blob)["feature"]["geometry"]["paths"]
    if len(paths) != 1 or len(paths[0]) != 372:
        raise ValueError("Recheck route topology")
    road = shapely.LineString(paths[0])
    site = shapely.Point(*PROJECT.transform(*LM))
    start = road.project(site)
    land = shapely.from_geojson(gzip.decompress((SRC / "la-palma-ign-2026.geojson.gz").read_bytes()))
    if not shapely.intersects_xy(land, *LM):
        raise ValueError("Check land assignment")
    flows = {}
    for key, flow in lava_footprints().items():
        if flow.covers(site):
            raise ValueError("A flow intersects the LP-212 site")
        # Report *all* crossings to the north in traversal order.
        distances = sorted(road.project(p)-start for p in shapely.get_parts(road.intersection(flow.boundary)))
        if len(distances) % 2 or min(distances) < 0:
            raise ValueError("Inspect intersections before forming pairs")
        intervals = []
        for near, far in zip(distances[::2], distances[1::2], strict=True):
            if not flow.covers(road.interpolate(start + (near+far)/2)):
                raise ValueError("Road intersection unexpectedly tangential")
            intervals.append([round(near, 2), round(far, 2)])
        flows[f"MONIT{key}"] = dict(nearest_edge_m=round(flow.distance(site), 2),
                                      along_road_inside_intervals_m=intervals)
    bearings, _, vent_m = GEOD.inv(*VENT, *LM)
    placement = dict(epsg=32628, easting_m=round(site.x, 2), northing_m=round(site.y, 2),
                     offset_from_road_m=round(site.distance(road), 2), road_chainage_m=round(start, 2),
                     road_length_m=round(road.length, 2), flows=flows, ign_land=True,
                     overhead_pixel_xy_from_upper_left=[round((site.x-218490)/.15, 2),
                                                        round((3167843-site.y)/.15, 2)],
                     geodesic_vent_distance_m=round(vent_m, 1), geodesic_bearing_deg=round(bearings % 360, 2))
    nearby = []
    for row in read_csv(AUDIT / "localities.csv"):
        if not row["longitude"]:
            continue
        ll = float(row["longitude"]), float(row["latitude"])
        angle, _, distance = GEOD.inv(*LM, *ll)
        if distance > 500:
            continue
        point_xy = shapely.Point(*PROJECT.transform(*ll))
        nearby.append(dict(id=row["id"], separation_m=round(distance, 2), bearing_deg=round(angle % 360, 1),
                           road_offset_m=round(road.distance(point_xy), 2), source_class=row["source_class"],
                           source_value_cm=row["source_value_cm"], kind=row["kind"], accepted_id=row["accepted_id"]))
    nearby.sort(key=lambda row: row["separation_m"])
    expected = [r["id"] for r in nearby if r["accepted_id"] or r["separation_m"] <= 200.]
    if tuple(expected) != PROBES[1:]:
        raise ValueError("Check local probe set")
    return placement, nearby


def build(source):
    tables = scenario_tables()
    placement, nearby = route_diagnostics(source["lp212.json"])
    for suffix in ("21", "24"):
        key = f"lm-ortho{suffix}.jpg"
        if digest(source[key]) != EXTERNAL[key][1]:
            raise ValueError(f"Unexpected imagery in {key}")
    record = dict(
        published_edition={p.name: h for p, h in PRIOR.items()},
        sources={name: dict(url=url, sha256=sha) for name, (url, sha) in EXTERNAL.items()},
        site=point(), date="2022-01-17", placement=placement, tape=tape_check(),
        adjacent_radius_m=RADIUS, probes=list(PROBES), scenarios=identities(tables),
    )
    return {"design.json": json_bytes(record), "neighbours.csv": csv_bytes(list(nearby[0]), nearby),
            "section.csv": csv_bytes(COLUMNS, [point()])}


def run(folder=DEST, external=None, download=False, write=False, export=None):
    if external:
        external = Path(external)
        if download:
            external.mkdir(parents=True, exist_ok=True)
        source = road_extract(external, download)
    else:
        if download:
            raise ValueError("--download requires --external outside the repository")
        source = {name: (folder / name).read_bytes() for name in ("lp212.json", "lm-ortho21.jpg", "lm-ortho24.jpg")}
    files = {**source, **build(source)}
    if write:
        folder.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        path = folder / name
        if write:
            path.write_bytes(payload)
        if path.read_bytes() != payload:
            raise ValueError(f"Check Las Manchas supplement at {path.name}")
    if export:
        export.mkdir(parents=True, exist_ok=True)
        for name, (reported, model) in scenario_tables().items():
            (export / f"{name}-reported.csv").write_bytes(reported)
            (export / f"{name}-likelihood.csv").write_bytes(model)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, help="Evidence cache outside the repository")
    parser.add_argument("--download", action="store_true", help="Fetch missing external evidence")
    parser.add_argument("--write", action="store_true", help="Update only supplement data")
    parser.add_argument("--export", type=Path, help="Export the four pairs of complete inputs")
    files = run(**vars(parser.parse_args()))
    print("Verified Las Manchas audit and four input pairs. Design SHA-256", digest(files["design.json"]))
