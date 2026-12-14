"""Check the closed-basin locality, DMS precision and recent water masks at Lago Teo."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import label

from benchmarks.andes_chaiten import GEOD, FOLDER
from benchmarks.andes_chaiten_teo_assays import SOURCE, OUT
from benchmarks.european_airfall import json_bytes, read_csv

MASKS = SOURCE/"teo-windows.npz"
TILE = "S45W075"
COVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
SATELLITES = (
    ("2020", "v100", "ccc9702d35dbc014da8be5ffb23a876133a0b6e57e720b6e26575bc40da0ff12"),
    ("2021", "v200", "fc13737980ee04a2cb0384955b64fc695115558aae61d54c30ea067e666133d1"),
)
# WorldCover cells span 1/12,000 degree. GLO-30 has a point at each arcsecond.
BOX = (27445, 10747, 161, 161)
DEM = (1028, 3218, 61, 61)


def site():
    r, = [r for r in read_csv(SOURCE/"sections.csv") if r["id"] == "LT-LTT-1"]

    def angle(raw):
        d, m, s = map(float, raw.split())
        return -d-m/60-s/3600

    return angle(r["longitude_W"]), angle(r["latitude_S"])


def assets():
    for year, version, digest in SATELLITES:
        name = f"ESA_WorldCover_10m_{year}_{version}_{TILE}_Map.tif"
        yield year, dict(file=name, url=f"{COVER}/{version}/{year}/map/{name}", sha256=digest,
                         gdal_window=BOX)
    src, = [r for r in read_csv(FOLDER/"originals.csv") if r["id"] == "DEM"]
    yield "elevation", dict(file=src["local_name"], url=src["public_locator"],
                            sha256=src["sha256"], gdal_window=DEM)


def extract(folder):
    data = {}
    with TemporaryDirectory() as tmp:
        for k, item in assets():
            path = folder/item["file"]
            if sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(f"Check source {k}")
            box = item["gdal_window"]
            raw = Path(tmp)/f"{k}.bin"
            subprocess.run(["gdal_translate", "-q", "-of", "ENVI", "-srcwin", *map(str, box),
                            str(path), str(raw)], check=True)
            if k == "elevation" and "byte order = 0" not in raw.with_suffix(".hdr").read_text():
                raise ValueError("Expected little-endian grid")
            data[k] = np.fromfile(raw, dtype="<f4" if k == "elevation" else "u1").reshape(box[3], box[2])
    return data


def xy(i, j):
    return -75+(BOX[0]+i)/12000, -42-(BOX[1]+j)/12000


def diameter(xy_pairs):
    lon, lat = xy_pairs
    if not 2 <= len(lon) <= 2000:
        raise ValueError("Inspect the lake extent")
    a, b = np.triu_indices(len(lon), k=1)
    return round(float(GEOD.inv(lon[a], lat[a], lon[b], lat[b])[2].max()), 2)


def measure(lake):
    if lake[0].any() or lake[-1].any() or lake[:, 0].any() or lake[:, -1].any():
        raise ValueError("Truncated lake in comparison window")
    j, i = np.nonzero(lake)
    centers = xy(i+.5, j+.5)
    # Raster area uses geodesic quadrilaterals by row. Translation in longitude
    # preserves their area. The masks specify pixel support, not a surveyed shore.
    area = 0.
    for y in np.unique(j):
        lon, lat = xy(np.asarray([0, 1, 1, 0]), np.asarray([y, y, y+1, y+1]))
        area += abs(GEOD.polygon_area_perimeter(lon, lat)[0])*int(sum(j == y))
    corners = np.unique(np.vstack([np.stack([i+di, j+dj], axis=1) for di, dj in
                                    ((0, 0), (1, 0), (0, 1), (1, 1))]), axis=0)
    dj, di = np.nonzero(~lake)
    lon, lat = xy(di+.5, dj+.5)
    x, y = site()
    dry = GEOD.inv(np.full_like(lon, x), np.full_like(lat, y), lon, lat)[2].min()
    return dict(pixels=int(i.size), area_ha=round(area/10000, 5),
                center_diameter_m=diameter(centers),
                corner_diameter_m=diameter(xy(*corners.T)),
                center_mean_lon_lat=[round(float(z.mean()), 8) for z in centers],
                mean_center_offset_m=round(GEOD.inv(x, y, *(z.mean() for z in centers))[2], 2),
                nearest_nonlake_center_m=round(float(dry), 2))


def terrain(data):
    x, y = site()
    i, j = (x+75)*12000-BOX[0], (-42-y)*12000-BOX[1]
    if abs(i-(80+1/3)) > 1.e-7 or abs(j-80) > 1.e-7:
        raise ValueError("Inspect DMS placement on the row edge")
    # Include the full ±0.05 arcsecond rounding box, independent of additional
    # location error. It intersects one pixel column and two pixel rows.
    half = .05/3600*12000
    ix = list(range(int(np.floor(i-half)), int(np.floor(i+half))+1))
    iy = list(range(int(np.floor(j-half)), int(np.floor(j+half))+1))
    if ix != [80] or iy != [79, 80]:
        raise ValueError("Changed pixel boundary")
    result = {}
    components = {}
    for year, _, _ in SATELLITES:
        grid = data[year]
        if grid.shape != BOX[2:][::-1] or grid.dtype != "u1":
            raise ValueError("Invalid water window")
        labels, _ = label(grid == 80)
        ids = set(labels[np.ix_(iy, ix)].ravel())
        if len(ids) != 1 or 0 in ids:
            raise ValueError("DMS rounding reaches land or multiple components")
        lake = labels == next(iter(ids))
        components[year] = lake
        result[year] = measure(lake)
        diagonal, _ = label(grid == 80, np.ones((3, 3), dtype=int))
        result[year]["eight_connected_pixels"] = int(np.sum(diagonal == diagonal[80, 80]))
    a, b = components.values()
    h = data["elevation"]
    if h.shape != DEM[2:][::-1] or not np.isfinite(h).all():
        raise ValueError("Check GLO-30 crop")
    col = round((x+73)*3600)-DEM[0]
    row = round((-42-y)*3600)-DEM[1]
    xx, yy = -73+(col+DEM[0])/3600, -42-(row+DEM[1])/3600
    return dict(dms_lon_lat=[round(z, 10) for z in site()], row_edge=True,
                pixel_col=[u+BOX[0] for u in ix], pixel_rows=[u+BOX[1] for u in iy],
                water_code=80, connected_neighbors=4, masks=result,
                shared_pixels=int(np.sum(a & b)), either_pixels=int(np.sum(a | b)),
                dem_lon_lat=[round(z, 9) for z in (xx, yy)],
                dem_offset_m=round(GEOD.inv(x, y, xx, yy)[2], 2),
                nearest_surface_m=float(h[row, col]))


def run(*, originals=None, verify=True):
    if not verify and originals is None:
        raise ValueError("Original rasters are required to generate the check")
    if originals:
        source = extract(originals)
        if not verify:
            np.savez_compressed(MASKS, **source)
    with np.load(MASKS, allow_pickle=False) as crops:
        if originals:
            for name, actual in source.items():
                np.testing.assert_array_equal(crops[name], actual)
        answer = terrain(crops)
    checksum = sha256(MASKS.read_bytes()).hexdigest()
    files = {SOURCE/"terrain.json": json_bytes(dict(assets=dict(assets()), windows_sha256=checksum)),
             OUT/"lake-geometry.json": json_bytes(answer)}
    for path, data in files.items():
        if verify:
            if path.read_bytes() != data:
                raise ValueError(f"Review Lago Teo terrain check at {path.name}")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--originals", type=Path)
    parser.add_argument("--verify", action="store_true")
    run(**vars(parser.parse_args()))
