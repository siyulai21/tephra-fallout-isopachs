"""Offline NOAA ETOPO terrain for the observation atlas."""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

ASSETS = Path(__file__).resolve().parents[1] / "assets/relief"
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
TOYA_CAULLE_RECEIPT = ASSETS / "toya-caulle-sources.json"
JAPAN_RECEIPT = ASSETS / "caldera-sources.json"
ISOPACH_RECEIPT = ASSETS / "isopach-sources.json"
ICELAND_RECEIPT = ASSETS / "iceland-sources.json"
ECUADOR_RECEIPT = ASSETS / "ecuador-sources.json"
ALASKA_RECEIPT = ASSETS / "alaska-sources.json"
MEXICO_RECEIPT = ASSETS / "mexico-sources.json"
SURVEY_RECEIPT = ASSETS / "surveys-sources.json"
COASTAL_RECEIPT = ASSETS / "coastal-sources.json"
ST_VINCENT_RECEIPT = ASSETS / "st-vincent-sources.json"
SOUTHERN_ANDES = {"calbuco-2015", "chaiten-2008"}
LA_PALMA = "tajogaite-2021"
ST_VINCENT = "soufriere-st-vincent-2021"
COASTAL_CASES = SOUTHERN_ANDES | {LA_PALMA}
SURVEY_REGIONS = {
    "vesuvius-pollena-472": "vesuvius",
    "vesuvius-1631": "vesuvius",
    "fuji-1707": "fuji",
    "mount-st-helens-1980": "mount-st-helens",
    "taupo-232": "taupo",
    "kikai-akahoya": "kikai",
    "hudson-1991": "hudson",
    "mocho-neltume": "mocho",
    "mocho-pirehueico": "mocho",
    "mocho-huilo": "mocho",
    "mocho-enco": "mocho",
}
ATLAS_CASE = ContextVar("observation_relief_case", default=None)
EUROPEAN_CASES = {"laacher-see", "campanian-ignimbrite"}


@lru_cache(maxsize=1)
def european_inventory():
    return json.loads(EUROPEAN_RECEIPT.read_text())


@lru_cache(maxsize=1)
def toya_caulle_inventory():
    return json.loads(TOYA_CAULLE_RECEIPT.read_text())


@lru_cache(maxsize=1)
def caldera_inventory():
    return json.loads(JAPAN_RECEIPT.read_text())


@lru_cache(maxsize=1)
def iceland_inventory():
    return json.loads(ICELAND_RECEIPT.read_text())


@lru_cache(maxsize=1)
def ecuador_inventory():
    return json.loads(ECUADOR_RECEIPT.read_text())


@lru_cache(maxsize=1)
def alaska_inventory():
    return json.loads(ALASKA_RECEIPT.read_text())


@lru_cache(maxsize=1)
def mexico_inventory():
    return json.loads(MEXICO_RECEIPT.read_text())


@lru_cache(maxsize=1)
def survey_inventory():
    return json.loads(SURVEY_RECEIPT.read_text())


@lru_cache(maxsize=1)
def coastal_inventory():
    return json.loads(COASTAL_RECEIPT.read_text())


@lru_cache(maxsize=1)
def st_vincent_inventory():
    return json.loads(ST_VINCENT_RECEIPT.read_text())


@lru_cache(maxsize=1)
def isopach_inventory():
    return json.loads(ISOPACH_RECEIPT.read_text())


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
    if ATLAS_CASE.get() in {"aira-osumi", "shikotsu-1"}:
        source["regional_assets_sha256"] = sha256(JAPAN_RECEIPT.read_bytes()).hexdigest()
    if ATLAS_CASE.get() in {"toya", "cordon-caulle-2011"}:
        source["regional_assets_sha256"] = sha256(TOYA_CAULLE_RECEIPT.read_bytes()).hexdigest()
    if ATLAS_CASE.get() in {"askja-1875", "veidivotn-1477"}:
        source["regional_assets_sha256"] = sha256(ICELAND_RECEIPT.read_bytes()).hexdigest()
    if ATLAS_CASE.get() == "reventador-2002":
        source["regional_assets_sha256"] = sha256(ECUADOR_RECEIPT.read_bytes()).hexdigest()
    if ATLAS_CASE.get() == "aniakchak-1931-t1":
        source["regional_assets_sha256"] = sha256(ALASKA_RECEIPT.read_bytes()).hexdigest()
    if ATLAS_CASE.get() == "el-chichon-1982":
        source["regional_assets_sha256"] = sha256(MEXICO_RECEIPT.read_bytes()).hexdigest()
    if ATLAS_CASE.get() == ST_VINCENT:
        source["regional_assets_sha256"] = sha256(ST_VINCENT_RECEIPT.read_bytes()).hexdigest()
        source["source"] = SOURCE.replace("GLO-90", "GLO-30 and GLO-90")
    if ATLAS_CASE.get() in SURVEY_REGIONS:
        source["regional_assets_sha256"] = sha256(SURVEY_RECEIPT.read_bytes()).hexdigest()
        if SURVEY_REGIONS[ATLAS_CASE.get()] == "mocho":
            source["andes_assets_sha256"] = sha256(TOYA_CAULLE_RECEIPT.read_bytes()).hexdigest()
    if ATLAS_CASE.get() in COASTAL_CASES:
        source["regional_assets_sha256"] = sha256(COASTAL_RECEIPT.read_bytes()).hexdigest()
        if ATLAS_CASE.get() in SOUTHERN_ANDES:
            source["andes_assets_sha256"] = sha256(TOYA_CAULLE_RECEIPT.read_bytes()).hexdigest()
        if ATLAS_CASE.get() in {LA_PALMA, "calbuco-2015"}:
            source["source"] = SOURCE.replace("GLO-90", "GLO-30 and GLO-90")
    return source


def verify_assets():
    tiles = inventory()["tiles"] + european_inventory()["tiles"] + isopach_inventory()["tiles"] + caldera_inventory()["tiles"] + toya_caulle_inventory()["tiles"]
    tiles += survey_inventory()["tiles"] + mexico_inventory()["tiles"] + iceland_inventory()["tiles"]
    tiles += coastal_inventory()["tiles"] + alaska_inventory()["tiles"] + ecuador_inventory()["tiles"]
    tiles += st_vincent_inventory()["tiles"]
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
    slug = ATLAS_CASE.get()
    european = [t for t in european_inventory()["tiles"] if t["case"] == slug] if slug in EUROPEAN_CASES else []
    regional = [t for t in caldera_inventory()["tiles"] if t["case"] == slug]
    regional += [t for t in toya_caulle_inventory()["tiles"] if t["case"] == slug]
    if slug in {"askja-1875", "veidivotn-1477"}:
        regional += iceland_inventory()["tiles"]
    if slug == "aniakchak-1931-t1":
        regional += alaska_inventory()["tiles"]
    if slug == "el-chichon-1982":
        regional += mexico_inventory()["tiles"]
    region = SURVEY_REGIONS.get(slug)
    if region:
        regional += [t for t in survey_inventory()["tiles"] if t["case"] == region]
        if region == "mocho":
            regional += [t for t in toya_caulle_inventory()["tiles"] if t["case"] == "cordon-caulle-2011"]
    tiers = ((3, 45), (15, 365), (60, 1450))
    if slug == "reventador-2002":
        regional += ecuador_inventory()["tiles"]
        tiers = ((3, 50), (15, 365), (60, 1450))
    if slug == ST_VINCENT:
        regional += st_vincent_inventory()["tiles"]
        tiers = ((1, 25), (3, 90), (15, 365), (60, 1450))
    if slug in COASTAL_CASES:
        regional += [t for t in coastal_inventory()["tiles"] if t["case"] == slug]
        if slug in SOUTHERN_ANDES:
            regional += [t for t in toya_caulle_inventory()["tiles"] if t["case"] == "cordon-caulle-2011"]
            if slug == "calbuco-2015":
                tiers = ((1, 25), (3, 65), (15, 365), (60, 1450))
        else:
            tiers = ((1, 25), (3, 75), (15, 365))
    return sample_relief(lon, lat, valid, span, regional + european + inventory()["tiles"], tiers)[0]


def sample_relief(lon, lat, valid, span, tiles, tiers):
    lon = (lon + 180) % 360 - 180
    z = np.zeros(lon.shape, dtype=np.float32)
    if not valid.any():
        return z, None
    longitude, latitude = lon[valid], lat[valid]
    lon_min, lon_max = longitude.min(), longitude.max()
    lat_min, lat_max = latitude.min(), latitude.max()
    for arcseconds, maximum in tiers:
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
                return z, tile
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
    return z, None


def terrain_rgb(lon, lat, mask, x, y):
    """Shade projected land and keep oceans and lakes in the map's blue."""
    elevation_grid = elevation(lon, lat, mask >= 0, max(np.ptp(x), np.ptp(y)))
    return shade(elevation_grid, mask, x, y)


def isopach_terrain(lon, lat, mask, x, y):
    """Choose a DEM with pixel spacing appropriate to the whole map frame."""
    tiers = ((1, 25), (3, 90), (15, 650), (60, 2450))
    tiles = isopach_inventory()["tiles"] + european_inventory()["tiles"] + caldera_inventory()["tiles"] + toya_caulle_inventory()["tiles"] + inventory()["tiles"]
    tiles += survey_inventory()["tiles"] + mexico_inventory()["tiles"] + iceland_inventory()["tiles"]
    tiles += coastal_inventory()["tiles"] + alaska_inventory()["tiles"] + ecuador_inventory()["tiles"]
    tiles += st_vincent_inventory()["tiles"]
    z, tile = sample_relief(lon, lat, mask >= 0, max(np.ptp(x), np.ptp(y)), tiles, tiers)
    resolution = tile["arcseconds"] if tile else 120
    source = {1: "Copernicus GLO-30", 3: "Copernicus GLO-90"}.get(resolution, "NOAA ETOPO 2022")
    data = {"source": source, "arcseconds": resolution}
    if tile:
        data.update(file=tile["file"], key=tile["key"], sha256=tile["sha256"])
    else:
        data["inventory_sha256"] = sha256(RECEIPT.read_bytes()).hexdigest()
    return shade(z, mask, x, y), data


def shade(elevation_grid, mask, x, y):
    valid = mask >= 0
    land = mask == 1
    canvas = np.ones((*mask.shape, 3), dtype=np.float32)
    canvas[mask == 0] = (.898, .937, .953)
    if not land.any():
        return canvas
    z = gaussian_filter(elevation_grid, .65)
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
