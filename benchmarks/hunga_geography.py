"""Native 2021 permanent-water masks and GLO-30 relief for detailed observation plates."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, floor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "data/sources/hunga-2022"
FILE = DIRECTORY / "islands.npz"
SOURCES = DIRECTORY / "geography.json"
# The windows do not include the eruptive complex.
BOXES = {"tongatapu": (-175.48, -21.48, -174.70, -20.90),
         "haapai": (-174.93, -20.55, -174.47, -19.93)}
LAKE = ROOT / "data/sources/vesuvius-1631"
RIFT = ROOT / "data/audits/corbetti-wkyp"
WINDOWS = {
    "corbetti-wkyp": (RIFT / "water.npz", RIFT / "water.json", {
        "tilo": (38.01, 7.01, 38.18, 7.13), "chamo": (37.43, 5.67, 37.76, 6.00),
        "guracha": (39.81, 6.81, 39.94, 6.94), "babogaya": (38.92, 8.72, 39.07, 8.86),
        "kori": (39.35, 7.85, 39.46, 7.96), "wergoba": (39.63, 6.91, 39.74, 7.02),
    }),
    "hunga-2022": (FILE, SOURCES, BOXES),
    "vesuvius-1631": (LAKE / "monticchio.npz", LAKE / "geography.json",
                      {"monticchio": (15.57, 40.90, 15.65, 40.96)}),
}
WATER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
DEM = "https://copernicus-dem-30m.s3.amazonaws.com/"


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def provenance(case="hunga-2022"):
    grid, source, boxes = WINDOWS[case]
    receipt = json.loads(source.read_bytes())
    if digest(grid) != receipt["sha256"] or receipt["bounds"] != {k: list(v) for k, v in boxes.items()}:
        raise ValueError(f"{case} map windows changed")
    return dict(file=grid.relative_to(ROOT).as_posix(), sha256=receipt["sha256"],
                receipt=source.relative_to(ROOT).as_posix(), receipt_sha256=digest(source))


@lru_cache(maxsize=2)
def layers(case="hunga-2022"):
    provenance(case)
    with np.load(WINDOWS[case][0], allow_pickle=False) as data:
        return dict(data)


def apply(lon, lat, mask, elevation, case="hunga-2022"):
    """Replace classified cells only. Fall back to GSHHG and regional relief elsewhere."""
    from scipy.ndimage import map_coordinates

    for name, (west, south, east, north) in WINDOWS[case][2].items():
        use = (lon >= west) & (lon < east) & (lat > south) & (lat <= north)
        if not use.any():
            continue
        x = lon[use] - west
        y = north - lat[use]
        i, j = (x*12000).astype(int), (y*12000).astype(int)
        data = layers(case)
        valid, wet = ((data[name + key][j, i//8] & (128 >> (i % 8))) != 0 for key in ("_valid", "_water"))
        mask[use] = np.where(valid, ~wet, mask[use])
        if case == "corbetti-wkyp":
            continue  # Relief comes from the separately verified survey tiles.
        elevation[use] = map_coordinates(data[name + "_height"], [y*3600, x*3600],
                                          output=np.float32, order=1, mode="nearest")


def rebuild(directory, case="hunga-2022"):
    """GDAL is required only when rebuilding the compact crops from the GeoTIFFs."""
    from osgeo import gdal

    gdal.UseExceptions()
    arrays, sources = {}, {}
    for key, (west, south, east, north) in WINDOWS[case][2].items():
        for water, scale in ((True, 12000), (False, 3600)):
            if not water and case == "corbetti-wkyp":
                continue
            h, w = round((north-south)*scale), round((east-west)*scale)
            target = np.full((h, w), -1, dtype=np.int16)
            names = (["ESA_WorldCover_10m_2021_v200_S" + s + "W177_Map" for s in ("21", "24")]
                     if water else [f"Copernicus_DSM_COG_10_S{s}_00_W{e}_00_DEM"
                                    for s, e in ((20, 175), (21, 175), (21, 176), (22, 175), (22, 176))])
            if case == "corbetti-wkyp":
                names = [f"ESA_WorldCover_10m_2021_v200_N{n:02d}E{e:03d}_Map"
                         for n in range(floor(south / 3)*3, ceil(north), 3)
                         for e in range(floor(west / 3)*3, ceil(east), 3)]
            if key == "monticchio":
                names = ["ESA_WorldCover_10m_2021_v200_N39E015_Map" if water else
                         "Copernicus_DSM_COG_10_N40_00_E015_00_DEM"]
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
    p.add_argument("--case", choices=WINDOWS, default="hunga-2022")
    args = p.parse_args()
    grid, source, boxes = WINDOWS[args.case]
    arrays, sources = rebuild(args.source, args.case)
    if args.write:
        with grid.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        receipt = dict(bounds=boxes, sha256=digest(grid), sources=sources)
        with source.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    saved = layers(args.case)
    if (sources != json.loads(source.read_bytes())["sources"] or arrays.keys() != saved.keys()
            or any(not np.array_equal(a, saved[key]) for key, a in arrays.items())):
        raise ValueError(f"Check {args.case} terrain sources and crops")
    print("Verified", len(sources), "source rasters and", len(arrays), "arrays")


if __name__ == "__main__":
    main()
