"""Pin comparison localities and the GLO-90 terrain guard used in the Chumildén path test."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pyproj import Transformer

from benchmarks import andes_chaiten_path_winds as winds
from benchmarks import andes_chaiten_weather as weather
from benchmarks.andes_chaiten import GEOD, VENT
from benchmarks.european_airfall import json_bytes, read_csv

GEONAMES = "a0b099e3d262cc4235dda186538f8871455250c49d2ab957bf283746fd42b53c"
GN_URL = "https://download.geonames.org/export/dump/CL.zip"
DEM_URL = "https://copernicus-dem-90m.s3.amazonaws.com/"
STEP = .005
WEST, NORTH = -73.5, -42.
SIZE = 300
PROJECT = Transformer.from_crs(
    "EPSG:4326", f"+proj=aeqd +datum=WGS84 +lon_0={VENT[0]} +lat_0={VENT[1]}", always_xy=True)


def classify(lon, lat):
    angle, _, metres = GEOD.inv(*VENT, lon, lat)
    offset = (angle-weather.BEARING+180) % 360-180
    return (angle % 360, metres/1000, abs(offset) <= 22.5)


def gazetteer(archive):
    if winds.digest(archive) != GEONAMES:
        raise ValueError("Changed GeoNames CL.zip edition")
    with ZipFile(archive) as source:
        rows = [line.decode().split("\t") for line in source.open("CL.txt")]
    result = []
    for row in rows:
        if row[6] != "P":
            continue
        lon, lat = float(row[5]), float(row[4])
        az, distance, same = classify(lon, lat)
        if not 32.2 <= distance <= 42.2:
            continue
        target = row[0] == "3884914"
        use = "target" if target else ("neighbor" if same else "outside")
        result.append(dict(id=row[0], name=row[1], feature=row[7], lon=row[5], lat=row[4], use=use,
                           km=f"{distance:.6f}", deg=f"{az:.6f}"))
    return sorted(result, key=lambda x: int(x["id"])), len(rows), sum(r[6] == "P" for r in rows)


def tiles():
    for south in (42, 43, 44):
        for longitude in (74, 73, 72):
            stem = f"Copernicus_DSM_COG_30_S{south:02d}_00_W{longitude:03d}_00_DEM"
            yield stem, -float(longitude), float(1-south)


def terrain(folder):
    """Pool native post maxima over 0.005° cells, including both edges and one post beyond."""
    width = SIZE*6+3
    grid = np.full((width, width), np.nan, np.float32)
    files = {}
    for stem, west, north in tiles():
        tile = folder / (stem+".tif")
        files[tile.name] = dict(url=DEM_URL+stem+"/"+tile.name, sha256=winds.digest(tile))
        with Image.open(tile) as img:
            tags = img.tag_v2
            g = tags[34735]
            keys = {g[k]: g[k+3] for k in range(4, len(g), 4)}
            if (img.size != (1200, 1200) or tags[33550] != (1/1200, 1/1200, 0.)
                    or tags[33922] != (0., 0., 0., west, north, 0.) or keys[1025] != 2
                    or keys[2048] != 4326 or img.mode != "F"):
                raise ValueError(f"Wrong DEM registration for {stem}")
            block = np.asarray(img)
        y0 = int((NORTH-north)*1200)+1
        x0 = int((west-WEST)*1200)+1
        yl, yh = max(y0, 0), min(y0+1200, width)
        xl, xh = max(x0, 0), min(x0+1200, width)
        if grid[yl:yh, xl:xh].size == 0 or np.isfinite(grid[yl:yh, xl:xh]).any():
            raise ValueError("Missing or overlapping terrain")
        grid[yl:yh, xl:xh] = block[yl-y0:yh-y0, xl-x0:xh-x0]
    if not np.isfinite(grid).all() or grid.min() < -100 or grid.max() > 5000:
        raise ValueError("Missing or implausible terrain in the study area")
    sections = np.lib.stride_tricks.sliding_window_view(grid, (9, 9))[::6, ::6]
    upper = np.max(sections, axis=(2, 3))
    if upper.shape != (SIZE, SIZE):
        raise ValueError("Changed support")
    return upper, files


def build(dem, places):
    if winds.digest(winds.OUT / "PLAN.md") != winds.PLAN:
        raise ValueError("Design changed")
    uppers, info = terrain(dem)
    records, n, inhabited = gazetteer(places)
    files = {"terrain.npz": winds.pack(upper_m=uppers), "controls.csv": weather.csv_data(records)}
    summary = dict(plan_sha256=winds.PLAN, geonames=dict(url=GN_URL, sha256=GEONAMES, total=n,
                                                      class_P=inhabited, selected=len(records)),
                   grid=dict(north=NORTH, west=WEST, step_deg=STEP, pixels=SIZE, native_spacing=1/1200,
                             halo_posts=1, per_max=81, units="metres"), tiles=info,
                   sha256={k: sha256(v).hexdigest() for k, v in files.items()})
    return {**files, "domain.json": json_bytes(summary)}


def read(folder=winds.SOURCE):
    manifest = json.loads((folder / "domain.json").read_bytes())
    if (winds.digest(winds.OUT / "PLAN.md") != winds.PLAN or manifest["plan_sha256"] != winds.PLAN
            or manifest["geonames"]["sha256"] != GEONAMES or manifest["geonames"]["selected"] != 12
            or set(manifest["tiles"]) != {s+".tif" for s, _, _ in tiles()}):
        raise ValueError("Changed terrain guard, design or localities")
    for key in ("terrain.npz", "controls.csv"):
        if winds.digest(folder / key) != manifest["sha256"][key]:
            raise ValueError("Changed path controls")
    with np.load(folder / "terrain.npz", allow_pickle=False) as raw:
        upper = raw["upper_m"]
    if (upper.shape != (SIZE, SIZE) or not np.isfinite(upper).all()
            or upper.min() < -100 or upper.max() > 5000):
        raise ValueError("Missing terrain")
    places = read_csv(folder / "controls.csv")
    if len(places) != 12 or len(set(r["id"] for r in places)) != 12:
        raise ValueError("Incomplete matching sample")
    for r in places:
        xy = (float(r["lon"]), float(r["lat"]))
        angle, distance, same = classify(*xy)
        if r["id"] == "3884914":
            if not same or r["use"] != "target" or xy != weather.VILLAGE:
                raise ValueError("Changed target")
        elif r["use"] != ("neighbor" if same else "outside"):
            raise ValueError("Changed angular control")
        if (not 32.2 <= distance <= 42.2 or abs(float(r["km"])-distance) > 5.01e-7
                or abs(float(r["deg"])-angle) > 5.01e-7):
            raise ValueError("Inconsistent matched distance or bearing")
    return upper, places


def centres(places):
    for r in places:
        yield dict(id="GN-"+r["id"], name=r["name"], use=r["use"],
                   lon=float(r["lon"]), lat=float(r["lat"]))
    bearing, _, m = GEOD.inv(*VENT, *weather.VILLAGE)
    for offset in range(45, 360, 45):
        lon, lat = GEOD.fwd(*VENT, bearing+offset, m)[:2]
        yield dict(id=f"rotation-{offset}", name=f"+{offset} degrees", use="rotation", lon=lon, lat=lat)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=Path)
    parser.add_argument("--cl-zip", type=Path)
    parser.add_argument("--output", type=Path, default=winds.SOURCE)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.tiles and args.cl_zip:
        for filename, body in build(args.tiles, args.cl_zip).items():
            target = args.output / filename
            if args.verify:
                if target.read_bytes() != body:
                    raise ValueError(f"Changed derivative {filename}")
            else:
                args.output.mkdir(exist_ok=True, parents=True)
                target.write_bytes(body)
    elif args.tiles or args.cl_zip or not args.verify:
        parser.error("Use --tiles and --cl-zip for extraction or --verify for the offline check")
    read(args.output)
    print("Verified terrain guard and geodesic comparison sites")
