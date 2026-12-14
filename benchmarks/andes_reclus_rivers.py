"""Check published place names against two modern river maps and DGA points.

Post hoc support only. These comparisons cannot geolocate an individual core.
No source geometries or BOOM geographic coordinates are written to disk.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from pyproj import Transformer
import shapely
from shapely.geometry import GeometryCollection, MultiLineString, Point, shape

from benchmarks import andes_reclus_del_carlo as dc
from benchmarks import andes_reclus_terrain as terrain


SRC, OUT = terrain.SRC, terrain.OUT / "rivers"
SOURCES = "209b5ad18cc20e414788cb48db45a28212aadeab2b04d913d160613340390b16"
STATIONS = "1908b4258a128e0ca6aebc812cda30072d4aa171ce771dfd66b55ec2d6462f34"
RIVERS = {"RTB-1": "Río Tres Brazos", "RTB-2": "Río Tres Brazos", "RR-2": "Río Rubens",
          "JA": "Río Gallegos Chico"}
LINES = "Chilean lines"
INVENTORY = "DGA 2020 point"
OSM = "OSM Jan 2026"
MAPPED = {LINES: {RIVERS["RTB-1"], RIVERS["RR-2"]},
          INVENTORY: {RIVERS["RR-2"], RIVERS["JA"]}, OSM: set(RIVERS.values())}


def originals():
    src = SRC / "hydrography.csv"
    s11 = SRC / "S11-T1.csv"
    if terrain.digest(src) != SOURCES or terrain.digest(s11) != STATIONS:
        raise ValueError("Inspect changed source and update checks")
    sites = dc.read_csv(s11)
    (juni,) = [r for r in sites if r["station"] == "JA"]
    return dc.read_csv(src), (int(juni["east_m"]), int(juni["north_m"]))


def arc(path, entry):
    doc = json.loads(path.read_text())
    if doc["crs"]["properties"]["name"] != "EPSG:4326" or doc.get("exceededTransferLimit"):
        raise ValueError("Check ArcGIS CRS or response truncation")
    features = sorted(doc["features"], key=lambda f: f["id"])
    blob = json.dumps(features, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    if sha256(blob).hexdigest() != entry["features_sha256"]:
        raise ValueError(f"Changed ArcGIS features in {path}")
    return features


def unzip(path, entry):
    """Read a pinned ZIP local header and just the one complete DEFLATE member."""
    b = path.read_bytes()
    sig, _, flags, codec, _, _, crc, n, size, length, extra = struct.unpack_from("<4s5H3I2H", b)
    low, high = map(int, entry["range"].split("-"))
    offset = 30+length+extra
    if (sig != b"PK\x03\x04" or flags != 0 or codec != 8 or b[30:30+length].decode() != entry["item"]
            or len(b) != high-low+1 or offset+n != len(b) or sha256(b).hexdigest() != entry["sha256"]):
        raise ValueError(f"Expected the exact ZIP byte range for {entry['file']}")
    data = zlib.decompress(memoryview(b)[offset:], wbits=-15)
    if len(data) != size or zlib.crc32(data) != crc:
        raise ValueError("Unexpected member size or CRC")
    return data


def labels(data):
    count, start, size = struct.unpack_from("<IHH", data, 4)
    fields = [(data[k:k+11].strip(b"\0").decode(), data[k+16]) for k in range(32, start-1, 32)]
    if (len(data) != start+count*size+1 or data[-1] != 26
            or fields != [("osm_id", 12), ("code", 4), ("fclass", 28), ("width", 5), ("name", 100)]
            or (count, size) != (63098, 150)):
        raise ValueError("Changed Geofabrik DBF layout")
    rows = {}
    names = {n.encode() for n in MAPPED[OSM]}
    for i in range(count):
        line = data[start+i*size:start+(i+1)*size]
        name = line[50:].strip()
        if line[:1] != b" ":
            raise ValueError("Inactive DBF row")
        if name in names:
            rows[i+1] = (int(line[1:13]), name.decode())
    return rows, count


def waterways(data, rows, n):
    """Match by one-based record number. The selected class is SHPT_ARC."""
    if (struct.unpack_from(">I", data)[0] != 9994 or struct.unpack_from(">I", data, 24)[0]*2 != len(data)
            or struct.unpack_from("<II", data, 28) != (1000, 3)):
        raise ValueError("Check shape header")
    cursor = 100
    for expected in range(1, n+1):
        idx, words = struct.unpack_from(">II", data, cursor)
        if idx != expected or words < 2:
            raise ValueError("Check SHP and DBF alignment")
        start = cursor + 8
        cursor = start + words*2
        if idx not in rows:
            continue
        kind, k, total = struct.unpack_from("<I32xII", data, start)
        ends = list(struct.unpack_from(f"<{k}I", data, start+44)) + [total]
        offset = start + 44 + 4*k
        if (kind != 3 or k < 1 or ends[0] or min(np.diff(ends)) < 2 or offset+16*total != cursor):
            raise ValueError("Check shape payload")
        pts = np.frombuffer(data, "<f8", count=total*2, offset=offset).reshape(total, 2)
        geom = MultiLineString([pts[a:b] for a, b in zip(ends, ends[1:])])
        yield (*rows[idx], geom)
    if len(data) != cursor:
        raise ValueError("Trailing SHP records")


def hydrography(directory, entries):
    first, second, dga, ids, geoms = entries
    rivers = arc(directory/first["file"], first)
    if rivers != arc(directory/second["file"], second):
        raise ValueError("Inspect disagreement between Chilean line services")
    references = arc(directory/dga["file"], dga)
    records = defaultdict(list)
    index = []
    def add(src, code, name, geom):
        if (geom.is_empty or not geom.is_valid or name not in MAPPED[src]
                or geom.geom_type not in (("Point",) if src == INVENTORY else ("LineString", "MultiLineString"))):
            raise ValueError("Inspect named feature")
        records[(src, name)].append(geom)
        index.append(dict(map=src, feature=code, river=name,
                          parts=int(shapely.get_num_geometries(geom)),
                          vertices=int(shapely.get_num_coordinates(geom))))
    for r in rivers:
        add(LINES, r["id"], r["properties"]["Nombre"], shape(r["geometry"]))
    for r in references:
        add(INVENTORY, r["id"], r["properties"]["NOMBRE_RHC"], shape(r["geometry"]))
    rows, n = labels(unzip(directory/ids["file"], ids))
    for code, name, geometry in waterways(unzip(directory/geoms["file"], geoms), rows, n):
        add(OSM, code, name, geometry)
    all_named = {(source, feature) for source, names in MAPPED.items() for feature in names}
    if set(records) != all_named:
        raise ValueError("Missing a named channel")
    return {k: GeometryCollection(v) for k, v in records.items()}, index


def alternatives(sites, archive, juni):
    for name, river in RIVERS.items():
        if name == "JA":
            for zone in (18, 19):
                project = Transformer.from_crs(32700+zone, 4326, always_xy=True)
                yield "S11", name, f"UTM {zone}S", river, project.transform(*juni)
        else:
            for label, loc in (("table", sites), ("archive", archive)):
                yield "D18", name, label, river, loc[name]


def distance(point, mapped):
    """AEQD at the site and regional LAEA, both WGS84.

    Preserve geographic segments with intermediate vertices at ≤0.0005°.
    This approximates distance to geographic straight segments, independent
    of whether an individual stream meanders between vertices.
    """
    x, y = point
    local = Transformer.from_crs(
        4326, f"+proj=aeqd +lon_0={x} +lat_0={y} +ellps=WGS84 +units=m +type=crs", always_xy=True)
    dense = shapely.segmentize(mapped, max_segment_length=.0005)

    def measure(transform):
        curves = shapely.transform(dense, transform.transform, interleaved=False)
        metres = transform.target_crs.axis_info[0].unit_conversion_factor
        return metres * Point(*transform.transform(*point)).distance(curves)

    return measure(local), measure(dc.LAEA)


def compare(points, mapped):
    rows = []
    for study, name, label, river, xy in points:
        for (source, feature), curves in mapped.items():
            if feature != river:
                continue
            d0, d1 = distance(xy, curves)
            rows.append(dict(study=study, station=name, reading=label, river=river, mapped=source,
                             kind="point" if source == INVENTORY else "channel",
                             aeqd_m=round(float(d0), 1), laea_m=round(float(d1), 1)))
    return rows


def ledger():
    return "".join(f"{terrain.digest(p)}  {p.relative_to(terrain.ROOT)}\n" for p in (
        SRC/"hydrography.csv", SRC/"D18-sites.csv", SRC/"S11-T1.csv",
        OUT/"features.csv", OUT/"distances.csv")).encode()


def run(*, inventory=None, directory=None, write=False):
    dc.run()
    entries, juni = originals()
    if write or inventory is not None or directory is not None:
        if inventory is None or directory is None:
            raise ValueError("Supply both BOOM and hydrography")
        sites, levels, dates, _, _ = dc.original()
        archive, _ = dc.archive(inventory, levels, dates)
        mapped, index = hydrography(directory, entries)
        pts = alternatives(dc.xy(dc.printed(sites)), dc.xy(archive), juni)
        artifacts = {"features.csv": index, "distances.csv": compare(pts, mapped)}
        for file, table in artifacts.items():
            path = OUT / file
            if write:
                OUT.mkdir(exist_ok=True, parents=True)
                path.write_bytes(dc.tab(table))
            elif path.read_bytes() != dc.tab(table):
                raise ValueError(f"Changed geographic comparison {file}")
    checksum = OUT / "SHA256SUMS"
    if write:
        checksum.write_bytes(ledger())
    elif checksum.read_bytes() != ledger():
        raise ValueError("Changed inputs or outputs")
    return dc.read_csv(OUT/"distances.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, help="Hydrography data named according to the manifest")
    parser.add_argument("--inventory", type=Path, help="Pinned BOOMDataset.csv")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    table = run(**vars(args))
    print("Recomputed" if args.directory else "Verified digests for", len(table), "comparisons")
