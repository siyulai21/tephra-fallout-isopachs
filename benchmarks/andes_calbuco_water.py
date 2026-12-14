"""Check the printed McNamara positions against two WorldCover editions and GLO-30.

Offline replay reads native pixel windows. With --geotiffs, validate the complete
upstream files and re-extract the windows and the packed map with gdal_translate.
"""

import argparse
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Geod
import shapely

from src.empirical_isopach.visualization.shorelines import (
    WATER_BOX,
    WATER_FILE,
    WATER_SHA256,
    WATER_STEP,
    geometry,
    lake_mask,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ROOT / "data/sources/calbuco-2015"
SOURCE = SOURCES / "McNamara-T1.csv"
WINDOWS = SOURCES / "lakes/lake-windows.npz"
RECEIPT = SOURCES / "lakes/lake-grids.json"
TABLE = ROOT / "data/audits/calbuco-2015/lake-placements.csv"
GEOD = Geod(ellps="WGS84")
GLO = "Copernicus_DSM_COG_10_S42_00_W073_00_DEM"
ASSETS = {
    "water2020": (
        "ESA_WorldCover_10m_2020_v100_S42W075_Map.tif",
        "4c8274fddd3e7d78b15f180ec3f5e25dbb8b340defa6a34edd8bbddca67b6ec9",
    ),
    "water2021": (
        "ESA_WorldCover_10m_2021_v200_S42W075_Map.tif",
        "1b3bf73474b76b73cbdd08623679e8b0257254a9aebb0a0ea0f8771549ff29d1",
    ),
    "elevation": (GLO + ".tif", "e02f6a8dc3c71b96a68448b13159d8bbfec571d2cb8b3d1f70300c9a4f6e7b48"),
}
HOST = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
BASE = {
    "water2020": f"{HOST}/v100/2020/map/",
    "water2021": f"{HOST}/v200/2021/map/",
    "elevation": f"https://copernicus-dem-30m.s3.amazonaws.com/{GLO}/",
}
RADIUS = {"water2020": 64, "water2021": 64, "elevation": 6}
# Global source window in native pixels, column, row, width, height.
EXTENT = (22800, 22800, 13200, 5520)


def coordinate(value):
    degrees, minutes = value.split()
    return -int(degrees) - Fraction(minutes) / 60


def stations():
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        return [(r["Sample"], coordinate(r["W"]), coordinate(r["S"])) for r in csv.DictReader(stream)]


def indices(kind, lon, lat):
    # The ESA origin is a cell corner. GLO-30 places its first post at 73 W, 41 S.
    if kind == "elevation":
        return int((lon + 73) * 3600 + Fraction(1, 2)), int((-41 - lat) * 3600 + Fraction(1, 2))
    return int((lon + 75) * WATER_STEP), int((-39 - lat) * WATER_STEP)


def block(source, window, kind):
    with TemporaryDirectory() as tmp:
        raw = Path(tmp) / "pixels.bin"
        subprocess.run(
            ["gdal_translate", "-q", "-of", "ENVI", "-srcwin", *map(str, window), str(source), str(raw)],
            check=True,
        )
        dtype = "<f4" if kind == "elevation" else "u1"
        if kind == "elevation" and "byte order = 0" not in raw.with_suffix(".hdr").read_text():
            raise ValueError("Expected little-endian surface heights")
        return np.fromfile(raw, dtype=dtype).reshape(window[3], window[2])


def extract(folder):
    crops = {}
    for kind, (name, digest) in ASSETS.items():
        source = folder / name
        if sha256(source.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed for {name}")
        r = RADIUS[kind]
        # Read a single rectangle containing the 12 local windows.
        xy = np.asarray([indices(kind, x, y) for _, x, y in stations()])
        col, row = xy.min(axis=0) - r
        width, height = xy.max(axis=0) + r + 1 - [col, row]
        box = block(source, (col, row, width, height), kind)
        crops[kind] = np.stack([box[j - r : j + r + 1, i - r : i + r + 1] for i, j in xy - [col, row]])
        if kind == "water2021":
            packed = np.packbits(block(source, EXTENT, kind) == 80).tobytes()
            if sha256(packed).hexdigest() != WATER_SHA256:
                raise ValueError("The native annual water mask differs")
    return crops, packed


def receipt(crops):
    record = dict(
        station_file_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
        station_order=[r[0] for r in stations()],
        map_window_col_row_width_height=EXTENT,
        map_bounds=WATER_BOX,
        packed_sha256=WATER_SHA256,
        grids={},
    )
    for kind, (name, digest) in ASSETS.items():
        record["grids"][kind] = dict(
            url=BASE[kind] + name,
            file_sha256=digest,
            native_pixels_sha256=sha256(crops[kind].tobytes()).hexdigest(),
            radius_px=RADIUS[kind],
            centre_column_row=[indices(kind, x, y) for _, x, y in stations()],
        )
    return (json.dumps(record, ensure_ascii=False, indent=2) + "\n").encode()


def nearby(crop, kind, lon, lat):
    """Count class 80 among native pixel centres within 100 geodesic metres."""
    col, row = indices(kind, lon, lat)
    r = RADIUS[kind]
    x, y = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
    longitude = -75 + (col + x + 0.5) / WATER_STEP
    latitude = -39 - (row + y + 0.5) / WATER_STEP
    lon0, lat0 = np.full(x.shape, float(lon)), np.full(x.shape, float(lat))
    distances = GEOD.inv(lon0, lat0, longitude, latitude)[2]
    inside = distances <= 100
    if inside[[0, -1]].any() or inside[:, [0, -1]].any():
        raise ValueError("Window truncates a comparison circle")
    return int(inside.sum()), int(np.count_nonzero(crop[inside] == 80))


def points(crops):
    records = []
    for i, (code, lon, lat) in enumerate(stations()):
        x, y = float(lon), float(lat)
        old = False
        for level in (1, 5, 2, 3, 4):
            geom = geometry(f"f/10/4/{level}")
            if geom is not None and shapely.intersects_xy(geom, x, y):
                old = level in (1, 5, 3)
        mask = np.array([-1], dtype=np.int8)
        lake_mask(mask, np.array([x]), np.array([y]))
        row = dict(
            site=code,
            longitude=f"{x:.9f}",
            latitude=f"{y:.9f}",
            medium="core" if code.startswith(("LQ", "LPT", "TLS")) else "land",
            position="disputed" if code == "EN02" else "published",
            gshhg_land=int(old),
        )
        for kind in ("water2020", "water2021"):
            radius = RADIUS[kind]
            crop = crops[kind][i]
            row[kind] = int(crop[radius, radius])
            n, wet = nearby(crop, kind, lon, lat)
            row["centres_100m"] = n
            row[f"{kind}_wet_100m"] = wet
        if mask[0] != int(row["water2021"] != 80):
            raise ValueError(f"Rendered classification disagrees with native grid at {code}")
        r = RADIUS["elevation"]
        row["glo30_m"] = f"{crops['elevation'][i, r, r]:.2f}"
        records.append(row)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue().encode()


def run(folder=None, *, verify=True):
    if not verify:
        if folder is None:
            raise ValueError("Rebuild requires the three named GeoTIFFs")
        crops, packed = extract(folder)
        WATER_FILE.write_bytes(gzip.compress(packed, compresslevel=7, mtime=0))
        np.savez_compressed(WINDOWS, **crops)
        RECEIPT.write_bytes(receipt(crops))
        TABLE.write_bytes(points(crops))
    with np.load(WINDOWS, allow_pickle=False) as data:
        saved = {key: data[key] for key in ASSETS}
    if verify and folder is not None:
        crops, packed = extract(folder)
        for key in ASSETS:
            np.testing.assert_array_equal(saved[key], crops[key])
        if gzip.decompress(WATER_FILE.read_bytes()) != packed:
            raise ValueError("WorldCover crop changed")
    if RECEIPT.read_bytes() != receipt(saved) or TABLE.read_bytes() != points(saved):
        raise ValueError("Calbuco station windows or the placement ledger changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geotiffs", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.geotiffs, verify=args.verify)
    print("Checked 12 printed positions against two WorldCover editions and Copernicus GLO-30.")
