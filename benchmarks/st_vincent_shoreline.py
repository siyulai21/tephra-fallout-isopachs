"""St Vincent annual WorldCover land and independent shoreline checks.

The pre-event 2020 grid is the display reference. The 2021 grid, previous
GSHHG line, independent relief and local GIS traces are diagnostic only.
"""
from __future__ import annotations

import argparse
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import zlib

import contourpy
import numpy as np
from PIL import Image, TiffImagePlugin
from scipy import ndimage
import shapely as sh

from benchmarks.st_vincent_crater import LL, XY
from benchmarks.st_vincent_panels import read, survey
from benchmarks.st_vincent_sources import AUDIT, SRC, csv_rows, json_bytes, upstream

MASK = SRC / "st-vincent-worldcover-2020.geojson.gz"
BOUNDS = (-61.32, 13.11, -61.06, 13.40)
SHAPE = (3480, 3120)
WORLD = {
    2020: ("esa-svg-20.tif", "57ba25aeb169f6eed1a5a9fac0b8d61e73cfaf34e36e87653f142cef199d486d"),
    2021: ("esa-svg.tif", "93303035441765e31be009c62f65306b624a531940552156bb5963c75acc2902"),
}


def header(raw):
    """Read the first image file directory. Decode only the requested tiles."""
    if raw[:4] != b"II*\0":
        raise ValueError("Expected a little-endian classic TIFF")
    with io.BytesIO(raw) as f:
        ifd = TiffImagePlugin.ImageFileDirectory_v2(f.read(8))
        f.seek(int.from_bytes(raw[4:8], "little"))
        ifd.load(f)
    return ifd


def worldcover_window(payload, west, row, col, shape):
    t = header(payload)
    if ([t[i] for i in (256, 257, 258, 259, 262, 277, 317, 322, 323)] !=
            [36000, 36000, (8,), 8, 3, 1, 1, 1024, 1024]
            or t[33550] != (1 / 12000, 1 / 12000, 0)
            or t[33922] != (0, 0, 0, west, 15, 0)
            or t[34735][8:16] != (1025, 0, 1, 1, 2048, 0, 1, 4326)):
        raise ValueError("Recheck ESA grid, area convention or compression")
    result = np.zeros(shape, np.uint8)
    end, right = row + shape[0], col + shape[1]
    if min(row, col) < 0 or max(end, right) > 36000:
        raise ValueError("Reading outside N12 tile bounds")
    for y in range(row // 1024, (end - 1) // 1024 + 1):
        for x in range(col // 1024, (right - 1) // 1024 + 1):
            k = y * 36 + x
            offset, length = t[324][k], t[325][k]
            tile = np.frombuffer(zlib.decompress(payload[offset:offset + length]),
                                 np.uint8).reshape(1024, 1024)
            i, j = y * 1024, x * 1024
            a, b = max(i, row), min(i + 1024, end)
            c, d = max(j, col), min(j + 1024, right)
            result[a - row:b - row, c - col:d - col] = tile[a - i:b - i, c - j:d - j]
    if 0 in result:
        raise ValueError("Unexpected nodata in WorldCover")
    return result


def classify(payload, year):
    # Pixel areas. Independent GDAL ReadAsArray(20160, 19200, 3120, 3480)
    # digests in WORLD lock the complete classes before water classification.
    result = worldcover_window(payload, -63, 19200, 20160, SHAPE)
    if sha256(result.tobytes()).hexdigest() != WORLD[year][1]:
        raise ValueError(f"Incomplete or altered {year} classification")
    return result != 80


def mask_path(year):
    return SRC / f"st-vincent-worldcover-{year}.bits.gz"


def grid(year):
    packed = gzip.decompress(mask_path(year).read_bytes())
    return np.unpackbits(np.frombuffer(packed, np.uint8), bitorder="big").reshape(SHAPE)


def lines(mask, scale=12000, offset=0.5):
    """Serial half-height contours between pixel centres. Preserve all islets and holes."""
    if (mask[[0, -1]].any() or mask[:, [0, -1]].any()
            or tuple(mask.shape) != (round((BOUNDS[3] - BOUNDS[1]) * scale),
                                     round((BOUNDS[2] - BOUNDS[0]) * scale))):
        raise ValueError("Boundary must be entirely offshore with the expected dimensions")
    curves = contourpy.contour_generator(z=mask.astype(float), name="serial").lines(0.5)
    if not all(np.array_equal(c[0], c[-1]) for c in curves):
        raise ValueError("Unexpected open contour")
    coords = [np.column_stack([BOUNDS[0] + (c[:, 0] + offset) / scale,
                               BOUNDS[3] - (c[:, 1] + offset) / scale]) for c in curves]
    geom = sh.orient_polygons(sh.normalize(sh.build_area(sh.MultiLineString(coords))))
    if geom.geom_type != "MultiPolygon" or not geom.is_valid:
        raise ValueError("Invalid land polygons")
    return geom


def geometry(mask):
    """Return canonical GeoJSON and verify all classification transitions on both axes."""
    geo = lines(mask)
    pts = sh.get_coordinates(geo)
    rounded = pts.round(8)
    # Each half-grid vertex stands for exactly one change in the mask. Check
    # both row and column transitions even at saddle cells and isolated pixels.
    indices = np.column_stack([2 * (rounded[:, 0] - BOUNDS[0]) * 12000,
                               2 * (BOUNDS[3] - rounded[:, 1]) * 12000])
    if abs(indices - indices.round()).max() > 0.0002:
        raise ValueError("Point moved off lattice")
    x, y = indices.round().astype(int).T
    if np.any((x + y) % 2 != 1):
        raise ValueError("Non-transition vertex")
    across = np.zeros_like(mask, bool)
    down = np.zeros_like(mask, bool)
    i = (x % 2) == 0
    across[y[i] // 2, x[i] // 2] = True
    down[y[~i] // 2, x[~i] // 2] = True
    if not (np.array_equal(across, mask != np.roll(mask, 1, axis=1))
            and np.array_equal(down, mask != np.roll(mask, 1, axis=0))):
        raise ValueError("Transition missing after rounding")
    obj = sh.set_coordinates(geo, rounded)
    if not obj.is_valid or not sh.equals_exact(obj, geo, tolerance=8e-9):
        raise ValueError("Invalid or displaced shoreline")
    return (json.dumps(sh.geometry.mapping(obj), separators=(",", ":")) + "\n").encode()


def project(geometry):
    return sh.transform(geometry, XY.transform, interleaved=False)


def comparison_inputs(inputs):
    from src.empirical_isopach.visualization.shorelines import geometry as gshhg

    def clipped(g):
        # Avoid introducing an artificial edge. The clipping box lies in water.
        return sh.union_all([p for p in sh.get_parts(g) if sh.intersects(p, sh.box(*BOUNDS))])

    def tile(name):
        with Image.open(io.BytesIO(inputs[name])) as r:
            if (r.size != (3600, 3600) or r.tag_v2[33922] != (0, 0, 0, -62, 14, 0)
                    or r.tag_v2[33550] != (1 / 3600, 1 / 3600, 0)):
                raise ValueError(f"Recheck terrain point registration in {name}")
            return np.asarray(r)

    local = sh.get_parts(sh.from_geojson(inputs["arc-svg.geojson"]))
    if len(local) != 533:
        raise ValueError("Check local line inventory")
    water = tile("glo30-water.tif")[2160:3204, 2448:3384]
    if not set(np.unique(water)) <= {0, 1, 2, 3}:
        raise ValueError("Unexpected Copernicus WBM code")
    return {
        "GLO30": project(lines(water != 1, scale=3600, offset=0)),
        "local": project(sh.build_area(sh.union_all(local))),
        "gbOpen": project(clipped(sh.from_geojson(inputs["geo-svg.geojson"]))),
        "GSHHG": project(clipped(gshhg("f/11/10/1"))),
    }, tile("demcop.tif")


def offsets(reference, target):
    """Sample main-island exterior every 20 m, nearest exterior of any target part."""
    edge = max(sh.get_parts(reference), key=lambda g: g.area).exterior
    x, y = np.asarray(edge.coords).T
    distance = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    ticks = np.arange(0, distance[-1], 20)
    p = sh.points(np.interp(ticks, distance, x), np.interp(ticks, distance, y))
    sections = []
    for poly in sh.get_parts(target):
        v = np.asarray(poly.exterior.coords)
        sections.append(np.stack([v[:-1], v[1:]], axis=1))
    index = sh.STRtree(sh.linestrings(np.vstack(sections)))
    d = sh.distance(p, index.geometries[index.nearest(p)])
    pct = np.quantile(d, [0.5, 0.95, 0.99, 1.0]).round(1)
    return dict(n=len(p), median_m=pct[0], p95_m=pct[1], p99_m=pct[2], maximum_m=pct[3],
                maximum_at_EN_m=np.round(p[np.argmax(d)].coords[0]).astype(int).tolist())


def distal(inputs):
    """Screen the two U2 load-only positions against area and point grids."""
    from pyproj import Geod

    geod = Geod(ellps="WGS84")
    points = [(r["sample"], *LL.transform(int(r["E_m"]), int(r["N_m"])))
              for r in survey()[77:]]
    points.extend((r["sample"], float(r["W_deg_signed"]), float(r["N_deg"]))
                  for r in read("horwell-table1.csv") if r["island"] == "Barbados")
    raster = {}
    for name in ("glo30-bb.tif", "glo30-bb-water.tif"):
        with Image.open(io.BytesIO(inputs[name])) as im:
            if (im.size != (3600, 3600) or im.tag_v2[33922] != (0, 0, 0, -60, 14, 0)
                    or im.tag_v2[33550] != (1 / 3600, 1 / 3600, 0)):
                raise ValueError("Check Barbados DEM reference point")
            raster[name] = np.asarray(im)
    out = []
    for i, (tag, lon, lat) in enumerate(points):
        other, x, y = points[(i + 2) % len(points)]
        j, k = round((14 - lat) * 3600), round((lon + 60) * 3600)
        rec = dict(sample=tag, longitude=f"{lon:.7f}", latitude=f"{lat:.7f}",
                   other_candidate=other, separation_m=f"{geod.inv(lon, lat, x, y)[2]:.1f}",
                   GLO30_height_m=f"{raster['glo30-bb.tif'][j, k]:.1f}",
                   GLO30_WBM=raster["glo30-bb-water.tif"][j, k])
        r, c = int((15 - lat) * 12000), int((lon + 60) * 12000)
        for year in (20, 21):
            a = worldcover_window(inputs[f"esa-bb-{year}.tif"], -60, r - 150, c - 150,
                                  (301, 301))
            rec[f"WC{year}"] = a[150, 150]
            ocean = a == 80
            # Opposite class includes inland water. This is a grid check,
            # not an estimate of tidal shoreline or distance to dry beach.
            rr, cc = np.where(ocean != ocean[150, 150])
            gx, gy = -60 + (cc + c - 149.5) / 12000, 15 - (rr + r - 149.5) / 12000
            dist = geod.inv(np.full_like(gx, lon), np.full_like(gy, lat), gx, gy)[2]
            rec[f"WC{year}_nearest_opposite_centre_m"] = f"{dist.min():.1f}"
        out.append(rec)
    return csv_rows(out)


def checks(geo, inputs):
    targets, dem = comparison_inputs(inputs)
    grids = dict(WC20=project(sh.from_geojson(geo)), WC21=project(lines(grid(2021))))
    targets = {**grids, **targets}
    table = []
    for row in survey()[:77]:
        e, n = int(row["E_m"]), int(row["N_m"])
        lon, lat = LL.transform(e, n)
        q = sh.Point(e, n)
        j, i = (14 - lat) * 3600, (lon + 62) * 3600
        h, = ndimage.map_coordinates(dem, [[j], [i]], order=1)
        z = dict(sample=row["sample"], E_m=e, N_m=n, GLO30_height_m=f"{h:.1f}")
        for label, g in targets.items():
            z[label + "_m"] = f"{q.distance(g.boundary) * (1 if g.covers(q) else -1):.1f}"
        table.append(z)
    report = dict(WGS84_bounds_WSEN=list(BOUNDS),
                  geometry_sha256=sha256(geo).hexdigest(), measurements_crs="EPSG:32620")
    for name, g in grids.items():
        raw = grid(2000 + int(name[-2:]))
        report[name] = dict(
            pixels=int(raw.sum()), packed_sha256=sha256(np.packbits(raw).tobytes()).hexdigest(),
            polygons=len(g.geoms), holes=sum(len(p.interiors) for p in g.geoms),
            area_km2=round(g.area / 1e6, 5), offsets_to={k: offsets(g, gg)
                                                    for k, gg in targets.items() if k != name})
    return {"coast-sites.csv": csv_rows(table), "coast-check.json": json_bytes(report)}


def keep(path, desired, write, compressed=False):
    if write:
        if compressed:
            with path.open("wb") as f, gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0) as z:
                z.write(desired)
        else:
            path.write_bytes(desired)
    raw = path.read_bytes()
    if (gzip.decompress(raw) if compressed else raw) != desired:
        raise ValueError(f"Derived result differs in {path.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="Also verify ESA classes from both original tiles")
    p.add_argument("--fetch", action="store_true", help="Retrieve missing files into the external cache")
    p.add_argument("--comparisons", action="store_true", help="Verify survey checks against other maps")
    p.add_argument("--write", action="store_true", help="Regenerate instead of verify")
    args = p.parse_args()
    if not args.cache and (args.fetch or args.comparisons):
        p.error("Choose --cache outside the repository")
    if args.cache:
        raw = upstream(args.cache, {"coast"}, args.fetch)
        for year, (name, _) in WORLD.items():
            packed = np.packbits(classify(raw[name], year), bitorder="big").tobytes()
            keep(mask_path(year), packed, args.write, True)
    geo = geometry(grid(2020))
    keep(MASK, geo, args.write, True)
    print(f"2020 GeoJSON SHA-256 {sha256(geo).hexdigest()}", flush=True)
    if args.comparisons:
        raw = upstream(args.cache, {"terrain", "comparison", "distal"}, args.fetch)
        keep(AUDIT / "barbados-coast.csv", distal(raw), args.write)
        for name, payload in checks(geo, raw).items():
            keep(AUDIT / name, payload, args.write)
        print("Verified shoreline comparisons")


if __name__ == "__main__":
    main()
