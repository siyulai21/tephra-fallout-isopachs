"""Native 2021 permanent-water masks and GLO-30 relief for Hunga observation plates."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/sources/hunga-2022"
FILE = DIRECTORY / "islands.npz"
SOURCES = DIRECTORY / "geography.json"
# The windows do not include the eruptive complex.
BOXES = {"tongatapu": (-175.48, -21.48, -174.70, -20.90),
         "haapai": (-174.93, -20.55, -174.47, -19.93)}
WATER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
DEM = "https://copernicus-dem-30m.s3.amazonaws.com/"


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def provenance():
    receipt = json.loads(SOURCES.read_bytes())
    if digest(FILE) != receipt["sha256"] or receipt["bounds"] != {k: list(v) for k, v in BOXES.items()}:
        raise ValueError("Hunga map windows changed")
    return dict(file=FILE.relative_to(ROOT).as_posix(), sha256=receipt["sha256"],
                receipt=SOURCES.relative_to(ROOT).as_posix(), receipt_sha256=digest(SOURCES))


@lru_cache(maxsize=1)
def layers():
    provenance()
    with np.load(FILE, allow_pickle=False) as data:
        return dict(data)


def apply(lon, lat, mask, elevation):
    """Replace classified cells only. Fall back to GSHHG and regional relief elsewhere."""
    from scipy.ndimage import map_coordinates

    for name, (west, south, east, north) in BOXES.items():
        use = (lon >= west) & (lon < east) & (lat > south) & (lat <= north)
        if not use.any():
            continue
        x = lon[use] - west
        y = north - lat[use]
        i, j = (x*12000).astype(int), (y*12000).astype(int)
        data = layers()
        valid, wet = ((data[name + key][j, i//8] & (128 >> (i % 8))) != 0 for key in ("_valid", "_water"))
        mask[use] = np.where(valid, ~wet, mask[use])
        elevation[use] = map_coordinates(data[name + "_height"], [y*3600, x*3600],
                                          output=np.float32, order=1, mode="nearest")


def rebuild(directory):
    """GDAL is required only when rebuilding the compact crops from the GeoTIFFs."""
    from osgeo import gdal

    gdal.UseExceptions()
    arrays, sources = {}, {}
    for key, (west, south, east, north) in BOXES.items():
        for water, scale in ((True, 12000), (False, 3600)):
            h, w = round((north-south)*scale), round((east-west)*scale)
            target = np.full((h, w), -1, dtype=np.int16)
            names = (["ESA_WorldCover_10m_2021_v200_S" + s + "W177_Map" for s in ("21", "24")]
                     if water else [f"Copernicus_DSM_COG_10_S{s}_00_W{e}_00_DEM"
                                    for s, e in ((20, 175), (21, 175), (21, 176), (22, 175), (22, 176))])
            for name in names:
                path = directory / (name + ".tif")
                ds = gdal.Open(str(path))
                x0, dx, a, y0, b, dy = ds.GetGeoTransform()
                # GLO-30 elevations are posts. WorldCover pixels are areas.
                lon = x0 if water else x0 + dx/2
                lat = y0 if water else y0 + dy/2
                col, row = (west-lon)*scale, (lat-north)*scale
                if (ds.GetSpatialRef().GetAuthorityCode(None) != "4326" or a or b or
                        not np.allclose([dx*scale, dy*scale, col, row],
                                        [1, -1, round(col), round(row)], atol=1e-6, rtol=0)):
                    raise ValueError(f"Unexpected raster grid for {name}")
                i, j = round(col), round(row)
                left, top = max(0, -i), max(0, -j)
                right, bottom = min(w, ds.RasterXSize-i), min(h, ds.RasterYSize-j)
                if left >= right or top >= bottom:
                    continue
                values = ds.ReadAsArray(i+left, j+top, right-left, bottom-top)
                if not np.isfinite(values).all():
                    raise ValueError(f"Invalid surface values for {name}")
                target[top:bottom, left:right] = np.rint(np.maximum(values, 0)).astype(np.int16)
                base = WATER if water else DEM + name + "/"
                sources[path.name] = dict(url=base + path.name, sha256=digest(path))
            if (target < 0).any():
                raise ValueError("Incomplete source grid")
            if water:
                arrays[key + "_valid"] = np.packbits(target != 0, axis=1)
                arrays[key + "_water"] = np.packbits(target == 80, axis=1)
            else:
                arrays[key + "_height"] = target.astype("<i2")
    return arrays, sources


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--write", action="store_true", help="Create new source crops")
    args = p.parse_args()
    arrays, sources = rebuild(args.source)
    if args.write:
        with FILE.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        receipt = dict(bounds=BOXES, sha256=digest(FILE), sources=sources)
        with SOURCES.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    if (sources != json.loads(SOURCES.read_bytes())["sources"] or arrays.keys() != layers().keys()
            or any(not np.array_equal(a, layers()[key]) for key, a in arrays.items())):
        raise ValueError("Check Hunga terrain sources and crops")
    print("Verified", len(sources), "source rasters and", len(arrays), "arrays")


if __name__ == "__main__":
    main()
