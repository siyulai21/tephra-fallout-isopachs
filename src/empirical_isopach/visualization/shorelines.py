"""Scale-dependent GSHHG land and inland water for near-vent panels."""
from functools import lru_cache
from hashlib import sha256
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import shapely

from ..core.projection import make_laea_transform

ASSETS = Path(__file__).parents[1]/"assets/shorelines"
TIERS = {"f":"full","h":"high","i":"intermediate"}
IGN = ASSETS / "la-palma-ign-2026.geojson.gz"
IGN_SHA256 = "887bcfb7127c6eaf73d86d4f757b7fa215fec2095d60a7b62bafd9b4e796b3e0"
IGN_CREDIT = "BDLJE CC-BY 4.0 ign.es"
# Open water surrounds this entire box between La Palma and its neighbours.
ISLAND_BOX = (-18.1, 28.35, -17.65, 28.95)
WATER_FILE = ASSETS / "calbuco-2021-water.bin.gz"
WATER_SHA256 = "fc2b0f05178898676d27c0aaa8d71c404596c4ea895990e04f5d466a8f54f3d2"
WATER_BOX = (-73.10, -41.36, -72.00, -40.90)
WATER_STEP = 12000  # Native pixels per degree
WATER_CREDIT = ("© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data "
                "(2021) processed by ESA WorldCover consortium")


def calbuco_vent(vent):
    return bool(-72.68 < vent[0] < -72.56 and -41.39 < vent[1] < -41.27)


def water_provenance():
    return dict(source=WATER_CREDIT, file=WATER_FILE.name, packed_sha256=WATER_SHA256,
                bounds_lonlat=list(WATER_BOX), pixels_per_degree=WATER_STEP,
                doi="https://doi.org/10.5281/zenodo.7254221", usage="Class 80 for map display only")


@lru_cache(maxsize=1)
def lake_grid():
    packed = gzip.decompress(WATER_FILE.read_bytes())
    if sha256(packed).hexdigest() != WATER_SHA256:
        raise ValueError("Calbuco water mask differs from the 2021 WorldCover crop")
    west, south, east, north = WATER_BOX
    height, width = round((north - south) * WATER_STEP), round((east - west) * WATER_STEP)
    # Keep packed bits in memory. In each row the leftmost pixel occupies the high bit.
    return np.frombuffer(packed, dtype=np.uint8).reshape(height, width // 8)


def lake_mask(surface, lng, phi):
    """Use the containing native cell, including the west and north edges only."""
    west, south, east, north = WATER_BOX
    select = (lng >= west) & (lng < east) & (phi > south) & (phi <= north)
    if not select.any():
        return
    grid = lake_grid()
    ix = np.minimum(((lng[select] - west) * WATER_STEP).astype(int), grid.shape[1] * 8 - 1)
    iy = np.minimum(((north - phi[select]) * WATER_STEP).astype(int), len(grid) - 1)
    surface[select] = (grid[iy, ix // 8] & (128 >> (ix % 8))) == 0


def la_palma_vent(vent):
    west, south, east, north = ISLAND_BOX
    return bool(west < vent[0] < east and south < vent[1] < north)


def island_provenance():
    return dict(source=IGN_CREDIT, revision="2026-11-26", file=IGN.name, sha256=IGN_SHA256,
                bounds_lonlat=list(ISLAND_BOX), usage="Post-eruption municipal union for map display")


@lru_cache(maxsize=1)
def island():
    payload = IGN.read_bytes()
    if sha256(payload).hexdigest() != IGN_SHA256:
        raise ValueError(f"La Palma shoreline checksum differs: {IGN.name}")
    shape = shapely.from_geojson(gzip.decompress(payload))
    if not shape.is_valid or not shapely.contains_properly(shapely.box(*ISLAND_BOX), shape):
        raise ValueError("Invalid or truncated La Palma shoreline")
    shapely.prepare(shape)
    return shape


def island_mask(surface, lng, phi):
    """Replace GSHHG on La Palma only. Neither fitting nor integration uses this mask."""
    west, south, east, north = ISLAND_BOX
    select = (lng >= west) & (lng <= east) & (phi >= south) & (phi <= north)
    surface[select] = shapely.intersects_xy(island(), lng[select], phi[select])


@lru_cache(maxsize=1)
def index():
    return json.loads((ASSETS/"index.json").read_text())


@lru_cache(maxsize=16)
def pack(number):
    name = f"shore-{number:02d}.zip"
    payload = (ASSETS/name).read_bytes()
    if sha256(payload).hexdigest()!=index()["packs_sha256"][name]:
        raise ValueError(f"Shoreline pack checksum differs: {name}")
    return ZipFile(io.BytesIO(payload))


@lru_cache(maxsize=96)
def geometry(key):
    number = index()["members"].get(key)
    if number is None:
        return None
    with np.load(io.BytesIO(pack(number).read(key)),allow_pickle=False) as data:
        coords = np.cumsum(data["delta"],dtype=np.int64,axis=0)*1e-6
        polygons = shapely.from_ragged_array(shapely.GeometryType.POLYGON,coords,(data["rings"],data["polygons"]))
    result = shapely.geometrycollections(polygons)
    shapely.prepare(result)
    return result


def detail(bounds):
    # A local panel occupies approximately 500 printed pixels in the GitHub figure.
    width = float(max(bounds[2:]-bounds[:2]))
    pixel = width/500.
    tier = "f" if pixel<=.3 else "h" if pixel<=1.5 else "i"
    return dict(source=index()["version"],archive_sha256=index()["source_sha256"],
                tier=tier,resolution=TIERS[tier],km_per_display_pixel=pixel,raster_long_side=901)


def local_mask(x,y,vent,tier,*,la_palma=False,calbuco=False):
    xx,yy = np.meshgrid(x,y)
    _,inverse,_ = make_laea_transform(*vent)
    lon,lat = inverse.transform(xx,yy)
    ok = np.isfinite(lon)&np.isfinite(lat)
    mask = np.full(xx.shape,-1,dtype=np.int8)
    if not ok.any():
        return mask
    lng = (lon[ok]+180.)%360.-180.
    phi = lat[ok]
    tx = np.clip(np.floor((lng+180.)/10).astype(int),0,35)
    ty = np.clip(np.floor((phi+90.)/10).astype(int),0,17)
    tiles = 36*ty+tx
    surface = np.zeros(len(tiles),dtype=np.int8)
    for tile in np.unique(tiles):
        ids = np.flatnonzero(tiles==tile)
        part = np.zeros(len(ids),dtype=np.int8)
        for level in (1,5,2,3,4):
            shape = geometry(f"{tier}/{tile%36}/{tile//36}/{level}")
            if shape is not None:
                inside = shapely.intersects_xy(shape,lng[ids],phi[ids])
                part[inside] = level in (1,3,5)
        surface[ids] = part
    if la_palma:
        island_mask(surface, lng, phi)
    if calbuco:
        lake_mask(surface, lng, phi)
    mask[ok] = surface
    return mask
