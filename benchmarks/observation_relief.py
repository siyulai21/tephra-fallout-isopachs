"""Offline NOAA ETOPO terrain for the observation atlas."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

ASSETS = Path(__file__).resolve().parent / "assets/observation-relief"
RECEIPT = ASSETS / "source.json"
SOURCE = "NOAA ETOPO 2022 / Copernicus GLO-90"
DOI = "https://doi.org/10.25921/fd45-gt74"
COPERNICUS = "https://registry.opendata.aws/copernicus-dem/"
COPERNICUS_CREDIT = (
    "Produced using Copernicus WorldDEM™-90 © DLR e.V. 2010-2014 and © Airbus Defence "
    "and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; "
    "all rights reserved."
)
TINTS = np.array([[245, 238, 215], [209, 222, 174], [161, 184, 136],
                  [200, 183, 143], [173, 137, 103], [146, 112, 95],
                  [200, 184, 176], [248, 244, 239]]) / 255
ELEVATION_STOPS = [0, 100, 450, 1000, 1800, 3200, 4600, 6500]


@lru_cache(maxsize=1)
def inventory():
    return json.loads(RECEIPT.read_text())


EUROPEAN_RECEIPT = ASSETS / "european-sources.json"
ATLAS_CASE = ContextVar("observation_relief_case", default=None)
EUROPEAN_CASES = {"laacher-see", "campanian-ignimbrite"}


@lru_cache(maxsize=1)
def european_inventory():
    return json.loads(EUROPEAN_RECEIPT.read_text())


@contextmanager
def atlas_terrain(slug):
    token = ATLAS_CASE.set(slug)
    try:
        yield
    finally:
        ATLAS_CASE.reset(token)


def relief_provenance():
    source = {
        "source": SOURCE,
        "doi": DOI,
        "copernicus": COPERNICUS,
        "style": "hypsometric tint and northwest hillshade",
        "assets_sha256": sha256(RECEIPT.read_bytes()).hexdigest(),
    }
    if ATLAS_CASE.get() in EUROPEAN_CASES:
        source["regional_assets_sha256"] = sha256(EUROPEAN_RECEIPT.read_bytes()).hexdigest()
    return source


def verify_assets():
    tiles = inventory()["tiles"] + european_inventory()["tiles"]
    hashes = {tile["file"]: tile["sha256"] for tile in tiles}
    for name, expected in hashes.items():
        path = ASSETS / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Elevation tile differs from the source receipt: {path.name}")


@lru_cache(maxsize=24)
def grid(name, key):
    with np.load(ASSETS / name) as data:
        return data[key]


def sample(tile, lon, lat):
    west, _, _, north = tile["bounds"]
    spacing = tile["arcseconds"] / 3600
    y = (north - lat) / spacing - .5
    x = (lon - west) / spacing - .5
    return map_coordinates(grid(tile["file"], tile["key"]), [y, x], order=1,
                           mode="nearest", output=np.float32)


def elevation(lon, lat, valid, span):
    """Sample the fine crop if it covers the frame, else use the global grid."""
    tiles = inventory()["tiles"]
    slug = ATLAS_CASE.get()
    if slug in EUROPEAN_CASES:
        tiles = [t for t in european_inventory()["tiles"] if t["case"] == slug] + tiles
    lon = (lon + 180) % 360 - 180
    z = np.zeros(lon.shape, dtype=np.float32)
    if not valid.any():
        return z
    longitude, latitude = lon[valid], lat[valid]
    lon_min, lon_max = longitude.min(), longitude.max()
    lat_min, lat_max = latitude.min(), latitude.max()
    for arcseconds, maximum in ((3, 45), (15, 365), (60, 1450)):
        if span > maximum:
            continue
        for tile in tiles:
            if tile["arcseconds"] != arcseconds:
                continue
            west, south, east, north = tile["bounds"]
            padding = .5 * tile["arcseconds"] / 3600
            if (west + padding <= lon_min and lon_max <= east - padding
                    and south + padding <= lat_min and lat_max <= north - padding):
                z[valid] = sample(tile, longitude, latitude)
                return z
    covered = np.zeros_like(valid)
    for tile in tiles:
        if "coverage" not in tile:
            continue
        west, south, east, north = tile["coverage"]
        inside = valid & (lat >= south) & ((lat < north) | ((north == 90) & (lat == 90)))
        inside &= (lon >= west) & (lon < east)
        if inside.any():
            z[inside] = sample(tile, lon[inside], lat[inside])
            covered |= inside
    if (valid & ~covered).any():
        raise ValueError("Global relief grid does not cover a valid map coordinate")
    return z


def terrain_rgb(lon, lat, mask, x, y):
    """Shade projected land and keep oceans and lakes in the map's blue."""
    valid = mask >= 0
    land = mask == 1
    canvas = np.ones((*mask.shape, 3), dtype=np.float32)
    canvas[mask == 0] = (.898, .937, .953)
    if not land.any():
        return canvas
    z = elevation(lon, lat, valid, max(np.ptp(x), np.ptp(y)))
    z = gaussian_filter(z, .65)
    north, east = np.gradient(z, (y[1] - y[0]) * 1000, (x[1] - x[0]) * 1000)
    # Light from 315° at 45° altitude, with shadow fill for dark terrain.
    exaggeration = 1.8
    light = (.7071 + .5 * exaggeration * (east - north)) / np.sqrt(
        1 + exaggeration**2 * (east**2 + north**2)
    )
    tint = np.column_stack([np.interp(z[land], ELEVATION_STOPS, channel) for channel in TINTS.T])
    illumination = np.clip(1 + .43 * (light[land] - .7071), .63, 1.13)
    canvas[land] = np.clip(tint * illumination[:, None], 0, 1)
    return canvas
