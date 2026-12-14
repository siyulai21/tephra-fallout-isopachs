"""Modern GSHHG and Copernicus GLO-90 checks for published southern Patagonian sites.

Use the elevation model for a gross position diagnostic only. It describes a
modern surface including vegetation, water flattening and other edits.
"""
from functools import lru_cache
from hashlib import sha256
from math import floor, isfinite
from pathlib import Path

import numpy as np
from PIL import Image
import shapely

from src.empirical_isopach.visualization.shorelines import geometry


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/sources/reclus-r1"
OUT = ROOT / "data/audits/reclus-r1"
SERVER = "https://copernicus-dem-90m.s3.amazonaws.com"
SUPPLIED = ("Copernicus_DSM_COG_30_", "_00_DEM")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tile(lon, lat):
    if not (-81 < lon < -65 and -55 < lat < -50 and isfinite(lon) and isfinite(lat)):
        raise ValueError("Outside the selected GLO-90 grid band")
    return f"S{-floor(lat):02d}_00_W{-floor(lon):03d}"


def source(key):
    name = SUPPLIED[0] + key + SUPPLIED[1]
    return f"{SERVER}/{name}/{name}.tif"


def mask(lon, lat):
    """Apply GSHHG 2.3.7 full resolution to the point, irrespective of scale."""
    i, j = floor((lon+180)/10), floor((lat+90)/10)
    level = 0
    for k in (1, 5, 2, 3, 4):
        layer = geometry(f"f/{i}/{j}/{k}")
        if layer is not None and shapely.intersects_xy(layer, lon, lat):
            level = k
    return ("ocean", "land", "lake", "island", "pond", "ice")[level]


@lru_cache(maxsize=12)
def grid(path, key, expected):
    """WGS84 pixel-is-point at three arcsec latitude and 4.5 arcsec longitude."""
    if digest(path) != expected:
        raise ValueError(f"Inspect changed GLO-90 tile {key}")
    south, west = -int(key[1:3]), -int(key[-3:])
    with Image.open(path) as im:
        tags = im.tag_v2
        gis = tags[34735]
        keys = {gis[i]: tuple(gis[i+1:i+4]) for i in range(4, len(gis), 4)}
        if (im.size != (800, 1200) or im.mode != "F"
                or tuple(tags[33550]) != (1/800, 1/1200, 0)
                or tuple(tags[33922]) != (0, 0, 0, west, south+1, 0)
                or keys[1025] != (0, 1, 2) or keys[2048] != (0, 1, 4326)):
            raise ValueError(f"Unexpected GLO-90 encoding {key}")
        return np.array(im)


def cell(lon, lat, dx=0, dy=0):
    tile(lon, lat)
    west, x = divmod(round(lon*800) + dx, 800)
    colat, y = divmod(round(-lat*1200) + dy, 1200)
    return tile(west+.5, -colat-.5), x, y


def height(directory, hashes, lon, lat):
    """Nearest cell centre, with ties to even. Follow adjacent tiles at a seam."""
    def sample(dx, dy):
        key, x, y = cell(lon, lat, dx, dy)
        path = directory / source(key).split("/")[-1]
        if not path.exists():
            path = directory / f"r1-{key}.tif"
        return grid(path, key, hashes[key])[y, x]

    subset = np.array([[sample(dx, dy) for dx in (-1, 0, 1)] for dy in (-1, 0, 1)])
    if not np.isfinite(subset).all() or subset.min() < -100:
        raise ValueError("Check missing surface cells")
    return {name: round(float(v), 1) for name, v in
            zip(("centre_m", "min_3x3_m", "max_3x3_m"),
                (subset[1, 1], subset.min(), subset.max()), strict=True)}
