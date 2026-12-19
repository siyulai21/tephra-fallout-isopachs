"""Rebuild and sample the Reventador observation atlas relief across the equator."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/sources/reventador-2002"
FILE = DIRECTORY / "relief.npz"
RECEIPT = DIRECTORY / "terrain.json"
DEM = "https://copernicus-dem-90m.s3.amazonaws.com/"
ETOPO = "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/"
# West, south, east, north, longitude and latitude samples per degree.
WINDOWS = {
    "survey": (-78.75, -.75, -77.50, .15, 1200, 1200),
    "region": (-79.7, -1.5, -76.1, 1., 240, 240),
}
NAMES = {
    "survey": [f"Copernicus_DSM_COG_30_{y}_00_W{x}_00_DEM"
               for y in ("N00", "S01") for x in ("079", "078")],
    "region": [f"ETOPO_2022_v1_15s_N{y}W090_surface" for y in ("15", "00")],
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def provenance():
    receipt = json.loads(RECEIPT.read_bytes())
    if digest(FILE) != receipt["sha256"] or receipt["windows"] != {k: list(v) for k, v in WINDOWS.items()}:
        raise ValueError("Reventador terrain changed")
    return dict(file=FILE.relative_to(ROOT).as_posix(), sha256=receipt["sha256"],
                receipt=RECEIPT.relative_to(ROOT).as_posix(), receipt_sha256=digest(RECEIPT))


@lru_cache(maxsize=1)
def layers():
    provenance()
    with np.load(FILE, allow_pickle=False) as data:
        return dict(data)


def apply(lon, lat, z, span):
    """Select one crop for the entire frame, retaining the default relief if neither fits."""
    from scipy.ndimage import map_coordinates

    for key, (w, s, e, n, dx, dy) in WINDOWS.items():
        if span > (45 if key == "survey" else 365):
            continue
        # GLO-90 posts start at the northwest corner. ETOPO values are at cell centres.
        offset = 0. if key == "survey" else .5
        x, y = (lon - w)*dx - offset, (n - lat)*dy - offset
        array = layers()[key]
        if (0 <= x.min() and x.max() <= array.shape[1]-1 and
                0 <= y.min() and y.max() <= array.shape[0]-1):
            z[:] = map_coordinates(array, [y, x], output=np.float32, order=1)
            return


def rebuild(folder):
    from osgeo import gdal

    gdal.UseExceptions()
    arrays, sources = {}, {}
    for key, (w, s, e, n, dx, dy) in WINDOWS.items():
        paths = []
        for name in NAMES[key]:
            path = folder / (name + ".tif")
            base = ETOPO if key == "region" else DEM + name + "/"
            sources[path.name] = dict(url=base + path.name, sha256=digest(path))
            paths.append(str(path))
        # Mosaic before cropping so the equator and 78° W each have one sample.
        ds = gdal.BuildVRT("", paths, strict=True, VRTNodata=-99999)
        x, px, a, y, b, py = ds.GetGeoTransform()
        shift = .5 if key == "survey" else 0.
        column, row = (w-x)*dx - shift, (y-n)*dy - shift
        i, j = round(column), round(row)
        if (ds.GetSpatialRef().GetAuthorityCode("GEOGCS") != "4326" or a or b or
                not np.allclose([px*dx, py*dy, column, row], [1, -1, i, j], rtol=0, atol=1e-6)):
            raise ValueError(f"Check pixel registration for {key}")
        values = ds.ReadAsArray(i, j, round((e-w)*dx), round((n-s)*dy))
        if not np.isfinite(values).all() or values.min() < -12000 or values.max() > 9000:
            raise ValueError(f"Invalid or missing height in {key}")
        arrays[key] = np.rint(np.maximum(0, values)).astype("<i2")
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
        raise ValueError("Check Reventador terrain sources and crops")
    print("Verified", len(sources), "source rasters and", len(arrays), "arrays")
