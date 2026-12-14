"""Present-day Hōei rim polygons, GSI cell samples and slope diagnostics.

Grid cells are addressed in XYZ world pixel coordinates, with positive y south.
Elevation differences span two neighbouring centres, rather than one pixel.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import gzip
import json

import numpy as np
import shapely

from benchmarks.pacific_fuji_sources import centre, crater_rims
from benchmarks.pacific_hoei_baba_map import DIGESTS, INDEX, RECEIPT, RIMS, X, Y, distance, rim_centres
from benchmarks.pacific_hoei_origin import OUT, digest, require
from benchmarks.pacific_hoei_variants import GEOD
from src.Laea import make_laea_transform

BOX = {13: (range(7252, 7255), range(3234, 3237)), 14: (X, Y)}
GSI = "https://cyberjapandata.gsi.go.jp/xyz/dem/{z}/{x}/{y}.txt"
SAMPLES, SOURCES = "gsi-samples.csv.gz", "terrain.json"
COLUMNS = ("zoom", "pixel_x", "pixel_y", "elevation_cm", "E_minus_W_cm", "N_minus_S_cm")
MISSING = np.iinfo(np.int32).min


@lru_cache(maxsize=1)
def segments():
    require(digest(RIMS) == DIGESTS[RIMS], "Changed GSJ rim records")
    arcs = crater_rims(include_hoei=True)
    first = arcs[82]
    lines = {"I": [first],
             "II": [arcs[85], arcs[141][::-1], arcs[110], first[86:5:-1]],
             "III": [arcs[113], arcs[64], arcs[141]]}
    require({k: centre(sum(v, [])) for k, v in lines.items()} == rim_centres(), "Changed joins")
    return lines


def shapes(vent):
    """Preserve arcing linework and both faces of the crossing at the III closure."""
    project = make_laea_transform(*vent)[0]
    rings, pieces = {}, []
    for name, arcs in segments().items():
        points = np.column_stack(project.transform(*zip(*sum(arcs, []))))
        outline = shapely.Polygon(points)
        polygon = shapely.make_valid(outline, method="linework")
        require(outline.is_valid == (name != "III") and polygon.is_valid and
                polygon.geom_type == ("MultiPolygon" if name == "III" else "Polygon"), "Unexpected GSJ rim")
        gaps = [distance(a[-1], b[0]) for a, b in zip(arcs, arcs[1:]+arcs[:1], strict=True)]
        overlap = sum(polygon.intersection(p).area for p in pieces)
        rings[name] = dict(gaps_m=gaps, raw_valid=outline.is_valid, raw_area_km2=outline.area,
                           valid_areas_km2=sorted(p.area for p in shapely.get_parts(polygon)),
                           overlap_previous_km2=overlap)
        pieces.append(polygon)
    whole = shapely.union_all(pieces)
    expanded = whole.buffer(.1, quad_segs=32)
    check = sum(sum(r["valid_areas_km2"])-r["overlap_previous_km2"] for r in rings.values())
    require(whole.is_valid and expanded.is_valid and abs(whole.area-check) < 1.e-9 and
            expanded.area > whole.area, "Crater mask closure")
    return (whole, expanded), dict(craters=rings, area_km2=whole.area, buffered_area_km2=expanded.area)


def membership(polygons, xy):
    return tuple(shapely.intersects_xy(polygon, *xy.T) for polygon in polygons)


def pixels(z, lon, lat):
    """Top left corner of world tile 0,0 is 0,0. East or south wins an exact tie."""
    n = 256*2**z
    x = n*(np.asarray(lon)+180)/360
    y = n*(1-np.arcsinh(np.tan(np.deg2rad(lat)))/np.pi)/2
    return np.floor(x).astype(int), np.floor(y).astype(int)


def ll(z, x, y):
    n = 256*2**z
    return (x+.5)*360/n-180, np.rad2deg(np.arctan(np.sinh(np.pi*(1-2*(y+.5)/n))))


def slope(z, x, y, ew_cm, ns_cm):
    ew = GEOD.inv(*ll(z, x-1, y), *ll(z, x+1, y))[2]
    ns = GEOD.inv(*ll(z, x, y+1), *ll(z, x, y-1))[2]
    return np.rad2deg(np.arctan(np.hypot(ew_cm/(100*ew), ns_cm/(100*ns))))


def raw(folder):
    """Read full tiles locally, recording only what is needed for the diagnostic."""
    require(digest(RECEIPT) == DIGESTS[RECEIPT], "Earlier GSI receipt")
    prior = json.loads(RECEIPT.read_bytes())["tiles"]
    sources, data = {}, {}
    for z, (xx, yy) in BOX.items():
        def tile(x, y):
            path = folder/f"dem-{z}-{x}-{y}.txt"
            url = GSI.format(z=z, x=x, y=y)
            sources[url] = digest(path)
            if z == 14:
                require(prior[url] == sources[url], f"Earlier registration used another version of {url}")
            cm = np.loadtxt(path, delimiter=",")*100
            require(cm.shape == (256, 256) and np.isfinite(cm).all() and
                    abs(cm-np.rint(cm)).max() < 1.e-6, f"Grid: {url}")
            return np.rint(cm).astype(np.int32)
        cells = np.block([[tile(x, y) for x in xx] for y in yy])
        d = np.full((*cells.shape, 3), MISSING, dtype=np.int32)
        d[1:-1, 1:-1, 0] = cells[1:-1, 1:-1]
        d[1:-1, 1:-1, 1] = cells[1:-1, 2:]-cells[1:-1, :-2]
        d[1:-1, 1:-1, 2] = cells[:-2, 1:-1]-cells[2:, 1:-1]
        data[z] = d
    return data, sources


def unpack(payload):
    lines = gzip.decompress(payload)
    require(lines.split(b"\n", 1)[0].decode() == ",".join(COLUMNS), "Terrain columns")
    rows = np.loadtxt(BytesIO(lines), skiprows=1, delimiter=",", dtype=np.int32)
    require(set(rows[:, 0]) == set(BOX) and len(np.unique(rows[:, :3], axis=0)) == len(rows),
            "Duplicate or unknown terrain cells")
    data = {}
    for z, (xx, yy) in BOX.items():
        keep = rows[rows[:, 0] == z]
        u, v = keep[:, 1]-256*xx.start, keep[:, 2]-256*yy.start
        d = np.full((256*len(yy), 256*len(xx), 3), MISSING, dtype=np.int32)
        require(((u > 0) & (v > 0) & (u < d.shape[1]-1) & (v < d.shape[0]-1)).all(), "Terrain coordinates")
        d[v, u] = keep[:, 3:]
        data[z] = d
    return data


class Surface:
    def __init__(self, tiles=None, saved=OUT/"results"):
        if tiles is not None:
            self.data, self.sources = raw(tiles)
        else:
            receipt = json.loads((saved/SOURCES).read_bytes())
            content = (saved/SAMPLES).read_bytes()
            require(sha256(content).hexdigest() == receipt["samples_sha256"], "Terrain checksum")
            self.data, self.sources = unpack(content), receipt["tiles"]
        self.used = {z: np.zeros(d.shape[:2], bool) for z, d in self.data.items()}

    def query(self, z, lon, lat):
        x, y = pixels(z, np.atleast_1d(lon), np.atleast_1d(lat))
        xx, yy = BOX[z]
        u, v = x-xx.start*256, y-yy.start*256
        d = self.data[z]
        require(((u > 0) & (v > 0) & (u < d.shape[1]-1) & (v < d.shape[0]-1)).all(),
                "Terrain coverage incomplete")
        heights = d[v, u]
        require(not (heights == MISSING).any(), "Missing terrain source cell")
        self.used[z][v, u] = True
        return heights[:, 0]*.01, slope(z, x, y, heights[:, 1], heights[:, 2])

    def pack(self):
        out = BytesIO()
        count = {}
        with gzip.GzipFile(fileobj=out, mode="wb", filename="", mtime=0) as stream:
            stream.write((",".join(COLUMNS)+"\n").encode())
            for z, (xx, yy) in BOX.items():
                v, u = np.where(self.used[z])
                count[str(z)] = len(u)
                p = np.column_stack((np.full_like(v, z), u+xx.start*256, v+yy.start*256, self.data[z][v, u]))
                np.savetxt(stream, p, fmt="%d", delimiter=",")
        data = out.getvalue()
        return data, dict(tiles=self.sources, sample_counts=count, source=INDEX,
                          samples_sha256=sha256(data).hexdigest(), units=COLUMNS,
                          attribution="Derived from elevation tiles of the Geospatial Information Authority of Japan.")
