"""Cerro Benítez field locations checked against native grids and Fig. 2a.

Interpret paths as checks on the modern surface and land-cover maps only.
"""
import argparse
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from math import atan2, cos, degrees, floor, hypot, radians, sin
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from pyproj import Transformer
from scipy import ndimage

from benchmarks import andes_reclus_del_carlo as dc


ROOT = dc.terrain.ROOT
SRC = dc.SRC / "benitez"
OUT = dc.terrain.OUT / "benitez"
PLAN = dc.SRC / "BENITEZ-CHECK.md"
SIGNED = "69345cb7de6208c60340c239d4f72afd7c240ca3bf8552d57bd4b67d3cee7d17"
FIGURE = "303a6730da5b325002c5e0fbc134b9ca6aded9102e1bab2839fd63dc15893e72"
UTM18 = Transformer.from_crs(32718, 4326, always_xy=True)
SITES = ("S11", "PATICE", "M21")
PAIRINGS = tuple(combinations(SITES, 2))
OPEN = {"grass_wet": (30, 90), "plus_shrub_water": (20, 30, 80, 90)}
ASSETS = ("GLO90", "GLO30", "WC20", "WC21")
RESULTS = ("coordinates.csv", "pairs.csv", "arrows.csv", "elevations.csv", "connections.csv",
           "land-cover.csv", "openings.csv", "grids.json")
RADIUS = 2000.
GEOD = dc.boom.GEOD


def points():
    if dc.terrain.digest(PLAN) != SIGNED:
        raise ValueError("Changed protocol")
    s11 = {r["station"]: r for r in dc.read_csv(dc.SRC/"S11-T1.csv")}
    rows = dc.read_csv(SRC/"positions.csv")
    result = {}
    for r in rows:
        x, y = r["x"], r["y"]
        if r["reference"] == "UTM18S":
            ref = s11[r["station"]]
            if (x, y, r["elevation_m"]) != tuple(ref[k] for k in ("east_m", "north_m", "elevation_m")):
                raise ValueError("UTM or height mismatch")
            xy = UTM18.transform(float(x), float(y))
        elif r["reference"] == "DMS":
            xy = tuple(float(dc.dms(q)[0]) for q in (x, y))
        elif r["reference"] == "decimal":
            xy = (float(x), float(y))
        else:
            raise ValueError("Unsupported position")
        result[r["source"]] = xy
    if tuple(result) != (*SITES, "S11-DH"):
        raise ValueError("Unresolved station identity")
    return result, {r["source"]: int(r["elevation_m"]) for r in rows}


def reading(delta, bar, bearing, metres):
    """Conservative joint arrow test for arbitrary independent isotropic errors.

    Each tip has radius 5, the scale length can change by ±4 native px and the
    rotation by ±3°. The two positions have fixed distance d. Find the closest
    possible map vector to the target before independent tip movements.
    """
    length = hypot(*delta)
    angle = degrees(atan2(*delta)) % 360
    excess = radians(max(0., abs((angle-bearing+180) % 360 - 180)-3.))
    closest = np.clip(length*cos(excess), metres*(bar-4)/4000, metres*(bar+4)/4000)
    best = hypot(length-closest*cos(excess), closest*sin(excess))
    return dict(arrow_length_m=round(length*4000/bar, 2), arrow_azimuth_deg=round(angle, 3),
                min_vector_error_px=round(max(0., best-10.), 3), reading_suffices=int(best <= 10))


def positions(p, z):
    coords = [dict(reading=k, lon=round(x, 9), lat=round(y, 9), reported_m=z[k])
              for k, (x, y) in p.items()]
    pair = []
    for a, b in PAIRINGS:
        bearing, _, d = GEOD.inv(*p[a], *p[b])
        pair.append(dict(first=a, second=b, metres=round(d, 2), azimuth_deg=round(bearing % 360, 3)))
    marks = {r["feature"]: np.array([float(r["x"]), float(r["y"])])
             for r in dc.read_csv(SRC/"M21-F2.csv")}
    delta = (marks["core"] - marks["DH"])*[1., -1.]
    bar = np.linalg.norm(marks["bar_end"] - marks["bar_start"])
    arrows = []
    for name in SITES:
        bearing, _, d = GEOD.inv(*p["S11-DH"], *p[name])
        arrows.append(dict(from_DH_to=name, metres=round(d, 2), azimuth_deg=round(bearing % 360, 3),
                           **reading(delta, bar, bearing, d)))
    return coords, pair, arrows


@dataclass(frozen=True)
class Grid:
    layer: str
    cols: int
    rows: int
    left: int
    top: int
    dx: int
    dy: int
    area: bool
    window: tuple

    def centres(self):
        col, row, nx, ny = self.window
        offset = .5 if self.area else 0.
        return np.meshgrid(self.left+(col+np.arange(nx)+offset)/self.dx,
                           self.top-(row+np.arange(ny)+offset)/self.dy)

    def point(self, xy):
        x, y = xy
        pixel = floor if self.area else round
        i = pixel((x-self.left)*self.dx)
        j = pixel((self.top-y)*self.dy)
        return j-self.window[1], i-self.window[0]

    @classmethod
    def from_record(cls, r, centre):
        left, top, dx, dy, w, h = map(int, (r[k] for k in
            ("ul_lon", "ul_lat", "cells_lon", "cells_lat", "width", "height")))
        x, y = centre
        col, row = floor((x-left)*dx), floor((top-y)*dy)
        # The saved crop surrounds the analysed square with extra posts.
        rx, ry = int(.0315*dx)+3, int(.020*dy)+3
        window = (col-rx, row-ry, 2*rx+1, 2*ry+1)
        if col-rx < 0 or row-ry < 0 or col+rx >= w or row+ry >= h:
            raise ValueError("Window needs adjacent tiles")
        return cls(r["layer"], w, h, left, top, dx, dy, r["registration"]=="Area", window)

    def require_metadata(self, path):
        meta = json.loads(subprocess.check_output(["gdalinfo", "-json", str(path)]))
        offset = 0. if self.area else .5
        affine = [self.left-offset/self.dx, 1/self.dx, 0., self.top+offset/self.dy, 0., -1/self.dy]
        if (meta["size"] != [self.cols, self.rows] or len(meta["bands"]) != 1
                or meta["bands"][0]["type"] != ("Byte" if self.area else "Float32")
                or 'ID["EPSG",4326]' not in meta["coordinateSystem"]["wkt"]
                or meta["metadata"][""]["AREA_OR_POINT"] != ("Area" if self.area else "Point")
                or not np.allclose(meta["geoTransform"], affine, atol=1.e-12, rtol=0)):
            raise ValueError(f"Unexpected grid registration for {path}")

    def extract(self, path):
        self.require_metadata(path)
        with TemporaryDirectory() as folder:
            raw = Path(folder)/"raw.bin"
            subprocess.run(["gdal_translate", "-q", "-of", "ENVI", "-srcwin",
                            *map(str, self.window), str(path), str(raw)], check=True)
            if not self.area and "byte order = 0" not in raw.with_suffix(".hdr").read_text():
                raise ValueError("Expected little-endian GLO-DEM")
            return np.fromfile(raw, dtype="u1" if self.area else "<f4").reshape(self.window[3:1:-1])


def grids(p):
    centre = np.mean([p[name] for name in SITES], axis=0)
    entries = dc.read_csv(SRC/"rasters.csv")
    if tuple(r["layer"] for r in entries) != ASSETS:
        raise ValueError("Missing a source grid")
    return centre, entries, {r["layer"]: Grid.from_record(r, centre) for r in entries}


def extract(directory, entries, specs):
    arrays = {}
    for r in entries:
        path = directory/r["file"]
        if dc.terrain.digest(path) != r["sha256"]:
            raise ValueError(f"Expected original {path.name}")
        key = r["layer"]
        arrays[key] = specs[key].extract(path)
    return arrays


def structure(n):
    if n not in (4, 8):
        raise ValueError("Use four or eight neighbours")
    return ndimage.generate_binary_structure(2, 1 if n == 4 else 2)


def boundary(mask, n):
    return mask & ~ndimage.binary_erosion(mask, structure(n))


def surface_link(height, inside, a, b, n):
    """Find first sublevel set with both stations in the same component."""
    if not (inside[a] and inside[b]):
        raise ValueError("Sites outside comparison box")
    levels = np.unique(height[inside])
    if not np.isfinite(levels).all() or levels[0] < -100:
        raise ValueError("Check missing topography")
    low, high = 0, len(levels)-1
    def component(i):
        labels, _ = ndimage.label(inside & (height <= levels[i]), structure(n))
        return labels == labels[a] if labels[a] and labels[a] == labels[b] else None

    while low < high:
        mid = (low+high)//2
        if component(mid) is None:
            low = mid+1
        else:
            high = mid
    selected = component(low)
    if selected is None:
        raise ValueError("Disconnected comparison mask")
    return float(levels[low]), bool(np.any(selected & boundary(inside, n)))


def heights(name, h, inside, index):
    records, paths = [], []
    for key, (y, x) in index.items():
        window = h[y-1:y+2, x-1:x+2]
        records.append(dict(grid=name, witness=key, native_m=round(float(h[y, x]), 2),
                            min3_m=round(float(window.min()), 2), max3_m=round(float(window.max()), 2)))
    for a, b in PAIRINGS:
        for n in (4, 8):
            z, edge = surface_link(h, inside, index[a], index[b], n)
            paths.append(dict(grid=name, first=a, second=b, neighbours=n,
                              link_m=round(z, 2), above_first_m=round(z-float(h[index[a]]), 2),
                              above_second_m=round(z-float(h[index[b]]), 2), reaches_edge=int(edge)))
    return records, paths


def membership(labels, selection):
    return set(map(int, np.unique(labels[selection]))) - {0}


def openings(name, codes, inside, index, nearby):
    results = []
    for label, values in OPEN.items():
        keep = inside & np.isin(codes, values)
        for n in (4, 8):
            groups, _ = ndimage.label(keep, structure(n))
            edge = membership(groups, boundary(inside, n))
            for method, locations in (("containing", index), ("within30", nearby)):
                regions = {key: membership(groups, loc) for key, loc in locations.items()}
                for a, b in PAIRINGS:
                    overlap = regions[a] & regions[b]
                    results.append(dict(grid=name, classes=label, neighbours=n, sampling=method,
                                        first=a, second=b,
                                        first_present=int(bool(regions[a])), second_present=int(bool(regions[b])),
                                        shared=int(bool(overlap)), shared_reaches_edge=int(bool(overlap & edge)),
                                        first_reaches_edge=int(bool(regions[a] & edge)),
                                        second_reaches_edge=int(bool(regions[b] & edge))))
    return results


def land_use(name, codes, inside, index, distances):
    # No assumptions about the distribution of forest and grassland classes.
    allowed = {10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100}
    if not set(np.unique(codes[inside])) <= allowed:
        raise ValueError("Unclassified WorldCover pixels")
    records, nearby = [], {}
    for k, loc in index.items():
        for radius in (30, 100):
            disk = distances[k] <= radius
            if np.any(disk & ~inside):
                raise ValueError("Incomplete survey disk")
            if radius == 30:
                nearby[k] = disk
            records.append(dict(grid=name, witness=k, containing=int(codes[loc]), radius_m=radius,
                                pixel_centres=int(disk.sum()),
                                **{f"class_{v}": int((codes[disk] == v).sum()) for v in sorted(allowed)}))
    return records, openings(name, codes, inside, index, nearby)


def evaluate(p, z, centre, specs, arrays):
    coord, pairs, marks = positions(p, z)
    info = dict(centre_lon_lat=centre.tolist(), half_width_m=RADIUS, grids={})
    elevation, connections, area, connected = [], [], [], []
    masks = {}
    for key in ASSETS:
        spec, value = specs[key], arrays[key]
        geometry = spec.window, spec.area, spec.dx, spec.dy, spec.left, spec.top
        if geometry not in masks:
            x, y = spec.centres()
            if x.shape != value.shape:
                raise ValueError("Invalid grid window")
            proj = Transformer.from_crs(4326, f"+proj=aeqd +lon_0={centre[0]} +lat_0={centre[1]} "
                                         "+ellps=WGS84 +units=m +type=crs", always_xy=True)
            u, v = proj.transform(x, y)
            inside = (np.maximum(abs(u), abs(v)) <= RADIUS)
            if (inside[[0, -1]].any() or inside[:, [0, -1]].any()):
                raise ValueError("Truncated native window")
            indices = {k: spec.point(p[k]) for k in SITES}
            if not all(inside[loc] for loc in indices.values()):
                raise ValueError("Site outside fixed box")
            distances = {}
            if spec.area:
                # Restrict the expensive distance calculation to a bounding square
                # safely larger than either disk at the native spacing.
                for k, (j, i) in indices.items():
                    sub = np.s_[j-30:j+31, i-30:i+31]
                    w = np.full(x.shape, np.inf)
                    lon, lat = p[k]
                    w[sub] = GEOD.inv(np.full_like(x[sub], lon), np.full_like(y[sub], lat),
                                      x[sub], y[sub])[2]
                    if np.any(w[sub][[0, -1], :] <= 100) or np.any(w[sub][:, [0, -1]] <= 100):
                        raise ValueError("Insufficient neighbourhood")
                    distances[k] = w
            masks[geometry] = inside, indices, distances
        inside, indices, nearby = masks[geometry]
        info["grids"][key] = dict(window=spec.window, dtype=value.dtype.str,
                                  pixels_in_square=int(inside.sum()),
                                  local_row_col=indices, raw_sha256=sha256(value.tobytes()).hexdigest())
        if spec.area:
            r, s = land_use(key, value, inside, indices, nearby)
            area.extend(r)
            connected.extend(s)
        else:
            r, s = heights(key, value, inside, indices)
            elevation.extend(r)
            connections.extend(s)
    tables = [coord, pairs, marks, elevation, connections, area, connected]
    return {**{file: dc.tab(rows) for file, rows in zip(RESULTS[:-1], tables, strict=True)},
            RESULTS[-1]: dc.json_bytes(info)}


def manifest():
    files = [PLAN, dc.SRC/"S11-T1.csv"]
    files += [SRC/name for name in ("positions.csv", "M21-F2.csv", "rasters.csv", "windows.npz")]
    files += [OUT/name for name in RESULTS]
    return "".join(f"{dc.terrain.digest(path)}  {path.relative_to(ROOT)}\n" for path in files).encode()


def run(*, directory=None, figure=None, write=False):
    if figure is not None and dc.terrain.digest(figure) != FIGURE:
        raise ValueError("Expected the native McCulloch et al. Fig. 2 JPEG")
    p, z = points()
    centre, entries, specs = grids(p)
    file = SRC/"windows.npz"
    if write:
        if directory is None or figure is None:
            raise ValueError("Supply the four GeoTIFFs and original Figure 2")
        arrays = extract(directory, entries, specs)
        np.savez_compressed(file, **arrays)
    else:
        with np.load(file, allow_pickle=False) as saved:
            arrays = {k: saved[k] for k in ASSETS}
        if directory is not None:
            for k, value in extract(directory, entries, specs).items():
                if not np.array_equal(arrays[k], value):
                    raise ValueError(f"Changed crop {k}")
    result = evaluate(p, z, centre, specs, arrays)
    for name, content in result.items():
        if write:
            (OUT/name).write_bytes(content)
        elif (OUT/name).read_bytes() != content:
            raise ValueError(f"Inspect {name} mismatch")
    if write:
        (OUT/"SHA256SUMS").write_bytes(manifest())
    elif (OUT/"SHA256SUMS").read_bytes() != manifest():
        raise ValueError("Changed inputs or outputs")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Original GeoTIFFs")
    parser.add_argument("--figure", type=Path, help="Fig. 2 native JPEG")
    parser.add_argument("--write", action="store_true")
    result = run(**vars(parser.parse_args()))
    print("Recomputed", len(result), "products")
