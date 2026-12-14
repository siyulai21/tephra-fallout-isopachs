"""Digest-bound public source geometry and grids for the Pelée P5 altitude audit."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from pyproj import Transformer
import shapely as shp

from benchmarks import martinique_ign as ign
from benchmarks.pelee_may_sources import checked_file, read
from benchmarks.pelee_p5_range import FROM_IGN, POINTS, SUMMARY, TO_IGN
from benchmarks.pelee_p5_source import AUDIT, SRC, primary

PLAN = AUDIT / "TERRAIN-PLAN.md"
INPUTS = SRC / "terrain-inputs.csv"
FIXED = {
    PLAN: "0473a141334573919002b19552cc35f675fb6c2684eed4d350e3c5ec18c72e81",
    INPUTS: "9084d31e181f63b2f14e57022d8a3c16f3ecbb865483e52fd1e7aae02a1ef093",
    SUMMARY: "56a95d798e84a45c199a449c135322ebbdca9b6284f98d2233f73ded8330f308",
}
RIVER = "COURS_D_EAU"
LEVELS = (ign.HIGH, ign.LOW)
FROM_LL = Transformer.from_crs(4326, 32620, always_xy=True)
WGS_TO_LL = Transformer.from_crs(32620, 4326, always_xy=True)
RADII = (50, 175, 500)
FILL = -99999.
PROVENANCE = {
    str(i): {"CODE": str(i), "RESOLUTION": res, "ORIGINE": origin, "PRECISION": precision}
    for i, (res, origin, precision) in enumerate((
        ("NR", "NR", "NR"),
        ("1 m", "Laser topo et laser topo/bathy", "Emq < 30 cm"),
        ("5 m", "Laser topo, laser bathy et sondeur multifaisceaux", "Emq < 50 cm"),
        ("10 m", "Laser topo", "Emq < 80 cm"),
    ))
}


@dataclass(frozen=True)
class Centre:
    plate: str
    site: str
    unit: str
    mode: str
    xy: tuple[float, float]
    anchor: tuple[float, float]
    origin: tuple[float, float]
    altitude: int
    radius: int

    @property
    def key(self):
        return f"{self.plate}-{self.site}-{self.mode}"


def centres():
    """Two fixed map readings and two radial alternatives per section."""
    for path, digest in FIXED.items():
        checked_file(path, digest)
    info = json.loads(SUMMARY.read_bytes())
    checked_file(POINTS, info["derivatives"][POINTS.name])
    origin = tuple(info["reference_epsg32620"]["modern-IGN"])
    points = read(POINTS)
    ans = []
    for row in primary():
        radius = int(round(float(row["distance_km"])*1000))
        for plate in ("F2", "S1"):
            r, = [q for q in points if q["plate"] == plate and q["site"] == row["site"]
                  and q["reading"] == "anchor" and q["scope"] == "range"]
            xy = float(r["e_32620"]), float(r["n_32620"])
            ray = tuple(a+(b-a)*radius/math.dist(xy, origin) for a, b in zip(origin, xy, strict=True))
            for key, pos in (("map", xy), ("ray", ray)):
                ans.append(Centre(plate, row["site"], row["unit"], key, pos, xy, origin,
                                  int(row["altitude_m"]), radius))
    return ans


def check_inputs(work: Path):
    """Verify downloads and extracted members. Ordinary replay needs no originals."""
    members = {}
    for row in read(INPUTS):
        name = row["file"]
        matches = [f for f in work.rglob(name) if f.is_file()]
        if len(matches) != 1 or name in members:
            raise ValueError(f"Need one copy of {name} in the source folder")
        path, = matches
        digest = sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                digest.update(block)
        if path.stat().st_size != int(row["bytes"]) or digest.hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected bytes for {name}")
        members[name] = path
    return members


def shapes(files, stem, expected, code, charset):
    """Strict little-endian ESRI XY parts for two pinned IGN datasets only."""
    dbf = files[stem+".dbf"].read_bytes()
    geom = files[stem+".shp"].read_bytes()
    n, off, step = struct.unpack_from("<IHH", dbf, 4)
    fields = [(dbf[i:i+11].split(b"\0")[0].decode("ascii"), dbf[i+16])
              for i in range(32, off-1, 32)]
    if (n != expected or dbf[off-1] != 13 or sum(w for _, w in fields) != step-1 or
            struct.unpack_from("<ii", geom, 28) != (1000, code)):
        raise ValueError(f"{stem} inventory mismatch")
    pos = 100
    for i in range(n):
        rec, words = struct.unpack_from(">ii", geom, pos)
        pos += 8
        start = off+i*step
        if rec != i+1 or dbf[start] != 32:
            raise ValueError(f"{stem} unexpected sequence or deletion")
        row, start = {}, start+1
        for name, width in fields:
            row[name] = dbf[start:start+width].decode(charset).strip()
            start += width
        kind, nparts, size = struct.unpack_from("<i32xii", geom, pos)
        if kind != code or nparts < 1 or 44+4*nparts+16*size != 2*words:
            raise ValueError(f"{stem} unexpected record geometry")
        starts = np.frombuffer(geom, "<i4", count=nparts, offset=pos+44)
        if starts[0] or np.any(np.diff(starts) < 2) or starts[-1] >= size-1:
            raise ValueError(f"{stem} malformed geometry part offsets")
        coords = np.frombuffer(geom, "<f8", count=size*2, offset=pos+44+4*nparts).reshape(size, 2)
        yield rec, row, np.split(coords, starts[1:])
        pos += 2*words
    if pos != len(geom):
        raise ValueError("Trailing geometry bytes")


def rivers(files):
    """One entry per original polyline part, in source order, EPSG:5490."""
    for row_id, row, parts in shapes(files, RIVER, 2117, 3, "utf-8"):
        if row["STATUT"] != "Validé":
            raise ValueError("Unvalidated watercourse")
        for i, points in enumerate(parts, 1):
            attrs = dict(record=row_id, part=i, parts=len(parts), id=row["ID"],
                         name=row["TOPONYME"], status=row["STATUT_TOP"],
                         source=row["SOURCE"], modified=row["DATE_MAJ"])
            yield attrs, shp.LineString(points)


def source_classes(files):
    """Node touching paths. Check GEOS areas against signed raw ESRI rings."""
    groups = {code: [] for code in range(4)}
    labels = {}
    for _, row, parts in shapes(files, "source", 2848, 5, "latin1"):
        code = int(row["CODE"])
        if row != labels.setdefault(code, row):
            raise ValueError("Inconsistent source class")
        if any(not np.array_equal(p[0], p[-1]) or np.any(p % 5 != 2.5) for p in parts):
            raise ValueError("Unclosed or off-grid origin polygon")
        area = sum(np.dot(np.diff(p[:, 0]), p[:-1, 1]+p[1:, 1])/2 for p in parts)
        shape = shp.build_area(shp.node(shp.MultiLineString(parts)))
        if not shape.is_valid or shape.is_empty or area != shape.area:
            raise ValueError("Invalid origin footprint")
        groups[code].append(shape)
    if {str(k): v for k, v in labels.items()} != PROVENANCE:
        raise ValueError("Unexpected source class wording")
    # A coverage can have shared boundaries. Never assign ties to a preferred class.
    union = {c: shp.union_all(shapes) for c, shapes in groups.items()}
    gross = sum(g.area for elements in groups.values() for g in elements)
    if gross != 74 * 5000**2 or shp.union_all(list(union.values())).area != gross:
        raise ValueError("Unexpected footprint or overlap")
    for shape in union.values():
        shp.prepare(shape)
    return union


@lru_cache(maxsize=2)
def waterline(level):
    shape = ign.land(level)
    shp.prepare(shape)
    return shape.boundary


def level_distances(xy):
    """Signed line distances at EPSG:5490 points, land positive."""
    x, y = np.asarray(xy).T
    return np.column_stack([ign.shore_distance(x, y, level) for level in LEVELS])


def nearest_on(line, point):
    return tuple(shp.shortest_line(point, line).coords[-1])


def features(queries, parts):
    """Closest shores, closest channels and both possible ends of each selected part."""
    attrs, lines = zip(*parts, strict=True)
    lines = np.asarray(lines, dtype=object)
    named = np.array([bool(a["name"]) for a in attrs])
    points = np.column_stack(TO_IGN.transform(*np.array([q.xy for q in queries]).T))
    for point, query in zip(points, queries, strict=True):
        pt = shp.Point(point)
        for key, level in zip(("high", "low"), LEVELS, strict=True):
            xy = nearest_on(waterline(level), pt)
            yield query, key, {}, xy
        distance = shp.distance(pt, lines)
        for key, mask in (("river", np.ones(len(lines), bool)), ("named", named)):
            i = int(np.argmin(np.where(mask, distance, np.inf)))
            info = {**attrs[i], "length_m": round(lines[i].length, 3),
                    "ties": int(np.sum(mask & (distance <= distance[i]+1e-6)))}
            yield query, key, info, nearest_on(lines[i], pt)
            for label, index in (("first", 0), ("last", -1)):
                yield query, key+"-"+label, info, tuple(lines[i].coords[index])


def associated(queries, parts):
    rows = list(features(queries, parts))
    xy = [r[-1] for r in rows]
    projected = np.column_stack(FROM_IGN.transform(*np.array(xy).T))
    shore = level_distances(xy)
    for (q, key, info, _), pos, (high, low) in zip(rows, projected, shore, strict=True):
        endpoint = "-" in key
        mouth = endpoint and abs(high) <= 50
        yield q, key, tuple(pos), info, high, low, endpoint, mouth


def disk(xy, radius):
    """The complete inclusive IGN grid, independent of file availability."""
    x, y = xy
    step = 5
    nx = np.arange(math.ceil((x-radius)/step), math.floor((x+radius)/step)+1)
    ny = np.arange(math.floor((y+radius)/step), math.ceil((y-radius)/step)-1, -1)
    a, b = np.meshgrid(nx*step, ny*step)
    hit = np.hypot(a-x, b-y) <= radius
    return a[hit], b[hit]


def tile(x0, y0):
    return f"RGEALTI_MTQ_{x0//1000:04}_{y0//1000:04}_MNT_WGS84UTM20_MART87.asc"


def read_asc(path, x0, y0):
    """First node at (x0,y0). ASC header locates the outer lower-left corner."""
    fields = path.read_bytes().split(b"\n", 6)
    header = {k.lower(): float(v) for k, v in (f.split() for f in fields[:6])}
    if header != {b"ncols": 1000, b"nrows": 1000, b"cellsize": 5,
                  b"xllcorner": x0-2.5, b"yllcorner": y0-4997.5,
                  b"nodata_value": FILL}:
        raise ValueError(f"Misaligned 5 m tile {path.name}")
    z = np.fromstring(fields[6], dtype=np.float64, sep=" ").reshape(1000, 1000)
    if not np.all(np.isfinite(z)):
        raise ValueError("Unexpected non-finite DTM heights")
    return z


class Terrain:
    def __init__(self, files):
        self.files = files
        self.data = {}
        self.classes = source_classes(files)

    def sample(self, x, y):
        """On-grid 5 m nodes only. Keep source class even when height is absent."""
        if np.any(x % 5) or np.any(y % 5):
            raise ValueError("Off the DTM lattice")
        z = np.full(x.shape, FILL)
        west, north = (x//5000)*5000, -((-y)//5000)*5000
        for x0 in np.unique(west):
            for y0 in np.unique(north[west == x0]):
                key = tile(int(x0), int(y0))
                choose = (west == x0) & (north == y0)
                if key not in self.data:
                    self.data[key] = read_asc(self.files[key], x0, y0)
                r, c = (y0-y[choose])//5, (x[choose]-x0)//5
                z[choose] = self.data[key][r, c]
        classes = np.full(x.shape, -1, dtype=np.int8)
        for code, area in self.classes.items():
            hit = shp.intersects_xy(area, x, y)
            if np.any(classes[hit] != -1):
                raise ValueError("Overlapping provenance classes on the DTM lattice")
            classes[hit] = code
        if np.any(classes < 0):
            raise ValueError("Missing provenance class")
        return z, classes


def cog(path, field):
    """Check point semantics and origin independently for each COG."""
    with Image.open(path) as f:
        tags = f.tag_v2
        keys = tags[34735]
        geo = {k: (j, n, v) for k, j, n, v in np.reshape(keys[4:], (-1, 4))}
        if (f.mode != ("F" if field in ("DEM", "HEM") else "L") or f.size != (3600, 3600)
                or tags[33550] != (1/3600, 1/3600, 0)
                or tags[33922] != (0, 0, 0, -62, 15, 0)
                or geo[1025] != (0, 1, 2) or geo[2048] != (0, 1, 4326)
                or tags.get(42113) != ("-32767" if field == "HEM" else None)):
            raise ValueError(f"Unexpected geocoding, mask or resolution in {field}")
        return np.array(f)


def radar_nodes(xy, radius):
    """WGS84 one-arcsecond nodes. Guard with a full collar beyond the support."""
    lon, lat = WGS_TO_LL.transform(*xy)
    c, r = round(3600*(lon+62)), round(3600*(15-lat))
    ring = math.ceil(radius/25)+2
    steps = np.arange(-ring, ring+1)
    cols, rows = np.meshgrid(c+steps, r+steps)
    if cols.min() < 0 or rows.min() < 0 or cols.max() >= 3600 or rows.max() >= 3600:
        raise ValueError("Incomplete Copernicus tile")
    x, y = FROM_LL.transform(-62+cols/3600, 15-rows/3600)
    inside = np.hypot(x-xy[0], y-xy[1]) <= radius
    if inside[[0, -1]].any() or inside[:, [0, -1]].any():
        raise ValueError("Disk reaches radar window boundary")
    return x[inside], y[inside], rows[inside], cols[inside]


def nearest_five(p):
    return 5*np.floor(np.asarray(p)/5+.5).astype(int)


class Surface:
    def __init__(self, files):
        self.data = {f: cog(files[f"cop-{f}.tif"], f) for f in ("DEM", "EDM", "FLM", "WBM", "HEM")}

    def sample(self, rows, cols):
        return {k: v[rows, cols] for k, v in self.data.items()}


def on_land(x, y):
    a, b = TO_IGN.transform(x, y)
    return tuple(shp.intersects_xy(ign.land(level), a, b) for level in LEVELS)
