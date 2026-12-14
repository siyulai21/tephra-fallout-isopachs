"""Modern surface and cover checks for the S11 station and digit comparisons.

Build per-station windows without warp or interpolation. Read disjoint source
rectangles through GDAL. Preserve registration at the 52°S tile seam.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from math import floor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as et

import numpy as np

from benchmarks import andes_reclus_benitez as ben
from benchmarks import andes_reclus_stern as s


SRC, OUT = s.SRC, s.OUT
WINDOWS = SRC/"windows.npz"
CODES = (10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100)


@dataclass(frozen=True)
class Profile:
    key: str
    dx: int
    dy: int
    radius_x: int
    radius_y: int
    span: int

    @property
    def area(self):
        return self.key.startswith("WC")

    @property
    def shape(self):
        return 2*self.radius_y+1, 2*self.radius_x+1

    def indices(self, xy):
        locate = floor if self.area else round
        i = locate(xy[0]*self.dx)
        j = locate(-xy[1]*self.dy)
        return i+np.arange(-self.radius_x, self.radius_x+1), j+np.arange(-self.radius_y, self.radius_y+1)

    def centres(self, xy):
        u, v = self.indices(xy)
        offset = .5 if self.area else 0.
        return np.meshgrid((u+offset)/self.dx, -(v+offset)/self.dy)

    def distances(self, xy):
        x, y = self.centres(xy)
        return s.GEOD.inv(np.full(x.shape, xy[0]), np.full(y.shape, xy[1]), x, y)[2]

    def rectangles(self, xy):
        """Return native source and destination offsets for every intersecting tile."""
        x, y = self.indices(xy)
        west = (x // (self.dx*self.span))*self.span
        south = -(y // (self.dy*self.span)+1)*self.span
        for a in np.unique(west):
            i, = np.where(west == a)
            for b in np.unique(south):
                j, = np.where(south == b)
                yield (self.key, int(a), int(b)), (
                    int(x[i[0]]-a*self.dx), int(y[j[0]]+(b+self.span)*self.dy),
                    int(i[0]), int(j[0]), len(i), len(j))


SPEC = (
    Profile("GLO90", 800, 1200, 1, 1, 1),
    Profile("GLO30", 2400, 3600, 5, 5, 1),
    Profile("WC20", 12000, 12000, 91, 57, 3),
    Profile("WC21", 12000, 12000, 91, 57, 3),
)


def records():
    return {(r["layer"], int(r["lon"]), int(r["lat"])): r for r in s.dc.read_csv(SRC/"rasters.csv")}


def stack(layer, sites, tiles, directory):
    """Concatenate small native rectangles in station order using a local GDAL VRT."""
    n, (ny, nx) = len(sites), layer.shape
    dataset = et.Element("VRTDataset", rasterXSize=str(nx), rasterYSize=str(n*ny))
    kind = "Byte" if layer.area else "Float32"
    band = et.SubElement(dataset, "VRTRasterBand", dataType=kind, band="1")
    found = np.zeros((n, ny, nx), dtype=np.uint8)
    groups = defaultdict(list)
    for k, site in enumerate(sites.values()):
        for source, block in layer.rectangles(site.xy):
            groups[source].append((k, block))
    for label, blocks in sorted(groups.items()):
        r = tiles[label]
        if r["http"] == "404":
            if layer.area or label[1] != -77:
                raise ValueError("Unexpected missing raster")
            continue
        path = (directory/r["file"]).resolve()
        if s.terrain.digest(path) != r["sha256"]:
            raise ValueError(f"Changed original {path.name}")
        _, left, bottom = label
        width, height = layer.dx*layer.span, layer.dy*layer.span
        grid = ben.Grid(layer.key, width, height, left, bottom+layer.span,
                        layer.dx, layer.dy, layer.area, ())
        grid.require_metadata(path)
        for k, (u, v, i, j, w, h) in blocks:
            if not (0 <= u < u+w <= width and 0 <= v < v+h <= height):
                raise ValueError("Tile seam crossed within read")
            found[k, j:j+h, i:i+w] += 1
            src = et.SubElement(band, "SimpleSource")
            et.SubElement(src, "SourceFilename", relativeToVRT="0").text = str(path)
            et.SubElement(src, "SourceBand").text = "1"
            et.SubElement(src, "SrcRect", xOff=str(u), yOff=str(v), xSize=str(w), ySize=str(h))
            et.SubElement(src, "DstRect", xOff=str(i), yOff=str(k*ny+j), xSize=str(w), ySize=str(h))
    absent = np.array([t == "JA" and not layer.area for t in sites])
    if not (np.all(found[~absent] == 1) and np.all(found[absent] == 0)):
        raise ValueError("Incomplete or duplicated source coverage")
    with TemporaryDirectory() as tmp:
        vrt, raw = Path(tmp)/"native.vrt", Path(tmp)/"raw.bin"
        et.ElementTree(dataset).write(vrt, encoding="utf-8")
        subprocess.run(["gdal_translate", "-q", "-of", "ENVI", str(vrt), str(raw)], check=True)
        if not layer.area and "byte order = 0" not in raw.with_suffix(".hdr").read_text():
            raise ValueError("Check DEM byte order")
        arrays = np.fromfile(raw, dtype="u1" if layer.area else "<f4").reshape(n, ny, nx)
        if np.any(absent):
            arrays[absent] = np.nan
        return arrays


def extract(directory, sites):
    tiles = records()
    return {spec.key: stack(spec, sites, tiles, directory) for spec in SPEC}


def full_disk(distances, r):
    selection = distances <= r
    if (selection[[0, -1]].any() or selection[:, [0, -1]].any() or not selection.any()):
        raise ValueError("Clipped or empty neighbourhood")
    return selection


def terrain_record(spec, site, patch):
    row = dict(key=site.key, layer=spec.key, centre_m="", min3_m="", max3_m="",
               n100="", min100_m="", max100_m="")
    if site.key == "JA":
        if not np.isnan(patch).all():
            raise ValueError("Missing tile treated as observed")
        return row
    if not np.isfinite(patch).all() or np.min(patch) < -100:
        raise ValueError("Inspect nodata values")
    i, j = spec.radius_x, spec.radius_y
    nine = patch[j-1:j+2, i-1:i+2]
    row.update(centre_m=round(float(patch[j, i]), 2),
               min3_m=round(float(nine.min()), 2), max3_m=round(float(nine.max()), 2))
    if spec.key == "GLO30":
        zz = patch[full_disk(spec.distances(site.xy), 100)]
        row.update(n100=len(zz), min100_m=round(float(zz.min()), 2), max100_m=round(float(zz.max()), 2))
    return row


def cover_records(spec, site, patch, d):
    code = int(patch[spec.radius_y, spec.radius_x])
    for radius in (30, 100, 500):
        counts = np.bincount(patch[full_disk(d, radius)], minlength=101)
        if counts[0] + sum(counts[c] for c in CODES) != counts.sum():
            raise ValueError("Unexpected WorldCover code")
        yield dict(key=site.key, layer=spec.key, containing=code, radius_m=radius, centres=int(counts.sum()),
                   unclassified=int(counts[0]),
                   **{f"class_{v}": int(counts[v]) for v in CODES})


def numerical(sites, arrays):
    heights, classes, ids = [], [], []
    for k, site in enumerate(sites.values()):
        distance = SPEC[-1].distances(site.xy)
        for layer in SPEC:
            key = layer.key
            if arrays[key].shape != (len(sites), *layer.shape):
                raise ValueError("Unexpected station or window count")
            a = arrays[key][k]
            ids.append(dict(key=site.key, layer=key, sha256=sha256(a.tobytes()).hexdigest()))
            if layer.area:
                classes.extend(cover_records(layer, site, a, distance))
            else:
                heights.append(terrain_record(layer, site, a))
    return heights, classes, ids


def test_limits(km, bearing, h, land):
    """Prespecified tolerance and the relaxed angular and height tolerances."""
    def accept(scale):
        return int(7 <= km <= 13 and abs(bearing-180) <= 30*scale and land
                   and abs(float(h)-77) <= 10*scale)
    return accept(1), accept(2)


def corrections(sites, centres, arrays):
    out = []
    for k, p in enumerate(sites.values()):
        if p.station != "PD":
            continue
        z = float(arrays["GLO30"][k, 5, 5])
        codes = [int(arrays[q.key][k, q.radius_y, q.radius_x]) for q in SPEC[2:]]
        for ref in centres:
            d, az = s.displace(ref.xy, p.xy)
            primary, wider = test_limits(d/1000, az, z, all(v in CODES and v != 80 for v in codes))
            out.append(dict(key=p.key, ref=ref.key, east_m=int(p.x) if p.grid == 32718 else "",
                            lat=round(p.xy[1], 9), lon=round(p.xy[0], 9),
                            km=round(d/1000, 4), azimuth_deg=round(az, 3),
                            GLO30_m=round(z, 2), WC20=codes[0], WC21=codes[1],
                            nominal=primary, double_angle_and_height=wider))
    return out


def run(*, directory=None, write=False):
    baseline = s.anchors()
    sites = {k: baseline[k] for k in s.PRIMARY}
    sites.update(s.digit_checks(baseline)[0])
    if write:
        if directory is None:
            raise ValueError("Supply the original tiles")
        arrays = extract(directory, sites)
        np.savez_compressed(WINDOWS, keys=np.array(list(sites)), **arrays)
    else:
        with np.load(WINDOWS, allow_pickle=False) as z:
            if list(z["keys"]) != list(sites):
                raise ValueError("Changed site order")
            arrays = {q.key: z[q.key] for q in SPEC}
        if directory is not None:
            for k, data in extract(directory, sites).items():
                if not np.array_equal(arrays[k], data, equal_nan=True):
                    raise ValueError(f"Changed native grid {k}")
    heights, cover, ids = numerical(sites, arrays)
    checks = corrections(sites, [baseline[k] for k in s.CENTRES], arrays)
    files = {"elevations.csv": heights, "cover.csv": cover, "windows.csv": ids,
             "dumestre.csv": checks}
    s.compare({name: s.dc.tab(rows) for name, rows in files.items()}, write)
    return len(sites), len(checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Local folder with original native GeoTIFFs")
    parser.add_argument("--write", action="store_true")
    print("Checked site windows and positions from Puerto Natales", run(**vars(parser.parse_args())))
