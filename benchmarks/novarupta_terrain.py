"""Build compact observation-atlas relief windows for southern Alaska."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/sources/novarupta-1912"
FILE = DIRECTORY / "relief.npz"
RECEIPT = DIRECTORY / "terrain.json"
DEM = "https://copernicus-dem-90m.s3.amazonaws.com/"
ETOPO = "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/"
REGION = "ETOPO_2022_v1_15s_N60W165_surface"
# west, south, east, north, longitude posts/degree, latitude posts/degree
WINDOWS = {
    "region": (-157.75, 57., -150.5, 60., 240, 240),
    "naknek": (-156.9, 58.55, -156.45, 58.8, 800, 1200),
    "valley": (-156., 58.1, -154.85, 58.65, 800, 1200),
    "coast": (-155., 57.85, -153.05, 58.35, 800, 1200),
    "strait": (-153.8, 58.35, -153.05, 58.55, 800, 1200),
    "kodiak": (-152.75, 57.35, -152.15, 57.95, 800, 1200),
    "iliamna": (-154.3, 59.65, -153.65, 59.9, 800, 1200),
    "seldovia": (-152., 59.25, -151.4, 59.55, 800, 1200),
    "katalla": (-145.15, 60., -144., 60.5, 600, 1200),
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def provenance():
    receipt = json.loads(RECEIPT.read_bytes())
    if digest(FILE) != receipt["sha256"] or receipt["windows"] != {k: list(v) for k, v in WINDOWS.items()}:
        raise ValueError("Novarupta terrain changed")
    return dict(file=FILE.relative_to(ROOT).as_posix(), sha256=receipt["sha256"],
                receipt=RECEIPT.relative_to(ROOT).as_posix(), receipt_sha256=digest(RECEIPT))


@lru_cache(maxsize=1)
def layers():
    provenance()
    with np.load(FILE, allow_pickle=False) as data:
        return dict(data)


def apply(lon, lat, z, span):
    from scipy.ndimage import map_coordinates

    for key, (w, s, e, n, dx, dy) in WINDOWS.items():
        if span > {"region": 365, "katalla": 60}.get(key, 45):
            continue
        use = (lon >= w) & (lon < e) & (lat > s) & (lat <= n)
        if use.any():
            offset = .5 if key == "region" else 0.
            coords = [(n - lat[use])*dy - offset, (lon[use] - w)*dx - offset]
            z[use] = map_coordinates(layers()[key], coords, output=np.float32, order=1, mode="nearest")


def rebuild(folder):
    from osgeo import gdal

    gdal.UseExceptions()
    arrays, sources = {}, {}
    for key, (w, s, e, n, dx, dy) in WINDOWS.items():
        width, height = round((e-w)*dx), round((n-s)*dy)
        target = np.full((height, width), -1, dtype=np.int16)
        names = ([REGION] if key == "region" else
                 [f"Copernicus_DSM_COG_30_N{y}_00_W{-x}_00_DEM"
                  for y in range(int(np.floor(s)), int(np.ceil(n)))
                  for x in range(int(np.floor(w)), int(np.ceil(e)))])
        for name in names:
            path = folder / (name + ".tif")
            ds = gdal.Open(str(path))
            x, px, a, y, b, py = ds.GetGeoTransform()
            shift = 0. if key == "region" else .5
            column, row = (w - x)*dx - shift, (y - n)*dy - shift
            i, j = round(column), round(row)
            if (ds.GetSpatialRef().GetAuthorityCode("GEOGCS") != "4326" or a or b or
                    not np.allclose([px*dx, py*dy, column, row], [1, -1, i, j], rtol=0, atol=1e-6)):
                raise ValueError(f"Review pixel registration for {name}")
            left, top = max(0, -i), max(0, -j)
            right, bottom = min(width, ds.RasterXSize-i), min(height, ds.RasterYSize-j)
            values = ds.ReadAsArray(i+left, j+top, right-left, bottom-top)
            if not np.isfinite(values).all() or np.min(values) < -12000 or np.max(values) > 9000:
                raise ValueError(f"Invalid height in {name}")
            target[top:bottom, left:right] = np.rint(np.maximum(0, values)).astype(np.int16)
            base = ETOPO if key == "region" else DEM + name + "/"
            sources[path.name] = dict(url=base + path.name, sha256=digest(path))
        if (target < 0).any():
            raise ValueError(f"Missing cells in {key}")
        arrays[key] = target.astype("<i2")
    return arrays, sources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--write", action="store_true", help="Create new crops from the original GeoTIFFs")
    args = parser.parse_args()
    arrays, sources = rebuild(args.source)
    if args.write:
        with FILE.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        with RECEIPT.open("x", encoding="utf-8") as stream:
            json.dump(dict(windows=WINDOWS, sha256=digest(FILE), sources=sources), stream, indent=2, sort_keys=True)
            stream.write("\n")
    if (sources != json.loads(RECEIPT.read_bytes())["sources"] or arrays.keys() != layers().keys()
            or any(not np.array_equal(v, layers()[k]) for k, v in arrays.items())):
        raise ValueError("Check Novarupta terrain sources and crops")
    print("Verified", len(sources), "source rasters and", len(arrays), "arrays")
