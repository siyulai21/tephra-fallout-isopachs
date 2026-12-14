"""Read surveyed names and land–sea boundaries from IGN BD TOPO® 3.5, D972.

A modern reference surface for checking map transcriptions. Use only for
geographic checks and map rendering, keeping station positions unchanged.
The ordinary path reads just the distributed open data under data/sources.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from functools import lru_cache
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import struct

import numpy as np
from pyproj import Transformer
import shapely as shp

ROOT = Path(__file__).resolve().parents[1]
SUBJECT = "martinique-2026"
SOURCES = ROOT / "data/sources" / SUBJECT
AUDIT = ROOT / "data/audits" / SUBJECT
LINES = SOURCES / "limite-terre-mer.csv.gz"
NAMES = SOURCES / "references.csv"
ARCHIVE = "BDTOPO_3-5_TOUSTHEMES_SHP_RGAF09UTM20_D972_2026-06-15"
URL = f"https://data.geopf.fr/telechargement/download/BDTOPO/{ARCHIVE}/{ARCHIVE}.7z"
ARCHIVE_HASH = "617b3cdb5dd0f59319211d3fae370da68c435054b435a48920e4275d4eed2b7a"
CHAIN = {
    "LIMITE_TERRE_MER": (
        "03aa434dea5994b78ee13a71ec3129b9352d36a86813a06cbb5284eef0bd1e6e",
        "765ce3e913ea02ddc7a43799cdfa53bf4c6ab78a13a49fa24538fa2b298a730f",
    ),
    "TOPONYMIE": (
        "4586ac2b04bbae8f4cccd55ebfb384fb8f10ae2f892bfc738743c3e900182ddb",
        "a55039c8eff7416ef5128abe28baf72563cc3011f8fa4b735484faf0d3e0e395",
    ),
    "DETAIL_OROGRAPHIQUE": (
        "69012e0ec25c59d4d314b81e1629ff779ec558b93c3d83813911535f0e5df095",
        "38ff65c175e6061daa0c6639c6a5ee437508f7297217e91939051bd15c11b450",
    ),
}
PRJ_HASH = "5241010244bf3886941614d2e6d8a8b3060ddca5812c25da29269ebe78810811"
CPG_HASH = "3ad3031f5503a4404af825262ee8232cc04d4ea6683d42c5dd0a2f2a27ac9824"
LABELS = {
    "saint-pierre", "le prêcheur", "basse-pointe", "sainte-marie",
    "bellefontaine", "le robert", "le diamant", "sainte-anne", "fort-de-france",
    "le morne-rouge", "l'ajoupa-bouillon", "ajoupa-bouillon", "le carbet",
    "grand'rivière", "grand'rivière (bourg)", "macouba", "le lorrain", "le marigot",
    "morne la croix", "la grande savane", "grande savane", "pointe lamarre",
    "pointe-lamarre", "le fort", "étang sec", "l'étang sec", "bois lézard",
    "bois lézards", "quartier bois lézard", "gros-morne", "grand fonds", "grands fonds",
    "grand fond", "gros morne", "pointe lamare", "pnt lamarre", "rivière de la pointe lamare",
    "fond canonville", "quartier fond canonville", "rivière blanche", "rivière sèche",
    "rivière du prêcheur", "anse céron", "sainte-philomène", "le fort (quartier)",
}
HIGH, LOW = "Plus hautes eaux", "Plus basses eaux"
REF = Transformer.from_crs(4326, 5490, always_xy=True)
TO_LL = Transformer.from_crs(5490, 4326, always_xy=True)
WATERLINE_FIELDS = ("ID", "NIVEAU", "DATE_CREAT", "DATE_MAJ", "ACQU_PLANI",
                    "PREC_PLANI", "SRC_COORD", "STATUT")


def encoded_csv(rows):
    buffer = io.StringIO(newline="")
    out = csv.DictWriter(buffer, fieldnames=tuple(rows[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def packed(data):
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as file:
        file.write(data)
    return buf.getvalue()


def checked_file(path, expected):
    b = path.read_bytes()
    if sha256(b).hexdigest() != expected:
        raise ValueError(f"Unexpected IGN file {path.name}")
    return b


def _table(folder, name):
    """Strict reader for four digest-pinned release members per layer."""
    members = {}
    for ext, expected in zip(("dbf", "shp", "prj", "cpg"),
                             (*CHAIN[name], PRJ_HASH, CPG_HASH), strict=True):
        sources = list(folder.rglob(f"{name}.{ext}"))
        if len(sources) != 1:
            raise ValueError(f"Need exactly one {name}.{ext} from {ARCHIVE}")
        members[ext] = checked_file(sources[0], expected)
    dbf, geom = members["dbf"], members["shp"]
    count, header, step = struct.unpack_from("<IHH", dbf, 4)
    fields = []
    for i in range(32, header - 1, 32):
        key = dbf[i:i + 11].split(b"\0")[0].decode("ascii")
        fields.append((key, dbf[i + 16]))
    if sum(size for key, size in fields) != step - 1 or dbf[header - 1] != 13:
        raise ValueError("Malformed DBF fields")
    offset = 100
    for index in range(1, count + 1):
        rec, length = struct.unpack_from(">ii", geom, offset)
        offset += 8
        start = header + (index - 1) * step
        if rec != index or dbf[start] != 32:
            raise ValueError("Geometry and DBF sequence disagree, or deleted record")
        row, pos = {}, start + 1
        for key, size in fields:
            row[key] = dbf[pos:pos + size].decode("utf-8").strip()
            pos += size
        yield index, row, geom[offset:offset + 2 * length]
        offset += 2 * length
    if offset != len(geom):
        raise ValueError("Trailing geometry")


def _line(geom):
    code, parts, size, first = struct.unpack_from("<i32xiii", geom)
    if code != 3 or parts != 1 or first or len(geom) != 48 + size * 16:
        raise ValueError("Expected one polyline per record")
    xy = np.frombuffer(geom, dtype="<f8", offset=48).reshape(size, 2)
    if not np.array_equal(np.round(xy, 1), xy):
        raise ValueError("Additional map precision would be lost")
    return "LINESTRING (" + ", ".join(f"{x:.1f} {y:.1f}" for x, y in xy) + ")"


def extract(folder):
    lines, names = [], []
    for index, row, geo in _table(folder, "LIMITE_TERRE_MER"):
        fields = {key: row[key] for key in WATERLINE_FIELDS}
        lines.append(dict(row=index, **fields, wkt_epsg5490=_line(geo)))
    for name in ("TOPONYMIE", "DETAIL_OROGRAPHIQUE"):
        for index, r, geo in _table(folder, name):
            code, x, y = struct.unpack("<idd", geo)
            if code != 1:
                raise ValueError("Expected point")
            if name == "TOPONYMIE":
                title = r["GRAPHIE"]
                if title.lower() not in LABELS:
                    continue
            else:
                title = r["TOPONYME"]
                if (x - 697305)**2 + (y - 1638152)**2 > 1150**2:
                    continue
            names.append(dict(layer=name, row=index, ID=r["ID"], name=title,
                              NATURE=r["NATURE"], STATUT_TOP=r["STATUT_TOP"],
                              SOURCE=r.get("SOURCE", ""), ACQU_PLANI=r.get("ACQU_PLANI", ""),
                              PREC_PLANI=r.get("PREC_PLANI", ""), DATE_TOP=r.get("DATE_TOP", ""),
                              DATE_MAJ=r.get("DATE_MAJ", ""), e_5490=repr(x), n_5490=repr(y)))
    return {LINES: encoded_csv(lines), NAMES: encoded_csv(names)}


def names():
    with NAMES.open(encoding="utf-8", newline="") as f:
        return {(r["layer"], int(r["row"])): r for r in csv.DictReader(f)}


def reference_xy(layer, row):
    item = names()[(layer, row)]
    return float(item["e_5490"]), float(item["n_5490"])


def _rows():
    # A few complete shoreline polylines exceed the csv module's 128 KiB default.
    prior = csv.field_size_limit(1_000_000)
    try:
        with gzip.open(LINES, "rt", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    finally:
        csv.field_size_limit(prior)
    if (len({r["ID"] for r in rows}) != 281
            or Counter(r["NIVEAU"] for r in rows) != {HIGH: 144, LOW: 137}
            or any(r["STATUT"] != "Validé" for r in rows)):
        raise ValueError("Unexpected shoreline inventory")
    return rows


@lru_cache(maxsize=2)
def _polygonize(level):
    lines = {r["ID"]: shp.from_wkt(r["wkt_epsg5490"]) for r in _rows() if r["NIVEAU"] == level}
    polygons, cuts, dangles, invalid = shp.polygonize_full(list(lines.values()))
    if (not cuts.is_empty or not invalid.is_empty or len(dangles.geoms) != 2
            or len(polygons.geoms) != {HIGH: 116, LOW: 97}[level]):
        raise ValueError("Shoreline topology changed")
    islands = shp.MultiPolygon(list(polygons.geoms))
    if not islands.is_valid or any(len(p.interiors) for p in islands.geoms):
        raise ValueError("Invalid or nested islands")
    return islands, lines, dangles


def land(level=HIGH):
    """Projected MultiPolygon in RGAF09 / UTM 20N, in metres."""
    return _polygonize(level)[0]


def shore_distance(x, y, level=HIGH):
    """Signed distance to any shore in metres, positive on land."""
    shape = land(level)
    sign = np.where(shp.intersects_xy(shape, x, y), 1, -1)
    return sign * shp.distance(shp.points(x, y), shape.boundary)


def vector():
    """Produce the complete high-water land mask, lon/lat, RFC 7946 winding."""
    projected = shp.orient_polygons(shp.normalize(land()))
    rings = []
    for p in projected.geoms:
        x, y = shp.get_coordinates(p).T
        longitude, latitude = TO_LL.transform(x, y)
        shell = [[round(float(lon), 7), round(float(lat), 7)]
                 for lon, lat in zip(longitude, latitude, strict=True)]
        rings.append([shell])
    raw = json.dumps(dict(type="MultiPolygon", coordinates=rings),
                     allow_nan=False, separators=(",", ":")).encode("ascii") + b"\n"
    final = shp.from_geojson(raw)
    if (not final.is_valid or len(final.geoms) != 116 or
            not all(p.exterior.is_ccw for p in final.geoms)):
        raise ValueError("Invalid island mask")
    return raw


def _geometry_checks(level):
    islands, lines, unmatched = _polygonize(level)
    boundary = islands.boundary
    skipped = []
    for duplicate in unmatched.geoms:
        identifier, = [key for key, line in lines.items() if line == duplicate]
        gap = duplicate.difference(boundary)
        if gap.is_empty:
            furthest = 0.0
        else:
            xy = shp.get_coordinates(shp.segmentize(gap, 0.05))
            furthest = float(shp.distance(shp.points(xy), boundary).max())
            if furthest > 0.12:
                raise ValueError("Substantial non-ring shore segment")
        skipped.append(dict(id=identifier, length_m=round(duplicate.length, 3),
                            nonoverlap_length_m=round(gap.length, 3),
                            max_nonoverlap_sample_offset_m=round(furthest, 4)))
    return dict(source_lines=len(lines),
                source_vertices=sum(len(line.coords) for line in lines.values()),
                islands=len(islands.geoms), area_m2=round(islands.area, 2),
                mainland_m2=round(max(p.area for p in islands.geoms), 2),
                outline_m=round(boundary.length, 3),
                dangles=sorted(skipped, key=lambda r: r["id"]))


def diagnostics():
    waterlines = _rows()
    high, low = land(HIGH), land(LOW)
    protrusions = sorted((dict(area_m2=round(p.area, 3), bounds_5490=list(p.bounds))
                          for p in high.difference(low).geoms), key=lambda p: p["area_m2"])
    latest = max(r["DATE_MAJ"] or r["DATE_CREAT"] for r in waterlines)
    return dict(
        source="© IGN, BD TOPO® 3.5, D972 Martinique, edition 2026-06-15",
        terms="Licence Ouverte / Open Licence v2.0",
        archive_url=URL, archive_sha256=ARCHIVE_HASH, source_epsg=5490,
        inputs_uncompressed_sha256={
            LINES.name: sha256(gzip.decompress(LINES.read_bytes())).hexdigest(),
            NAMES.name: sha256(NAMES.read_bytes()).hexdigest()},
        fields=["LIMITE_TERRE_MER.NIVEAU", HIGH, LOW], latest_line_record=latest,
        labels=len(names()), high=_geometry_checks(HIGH), low=_geometry_checks(LOW),
        high_outside_low=protrusions, low_outside_high_m2=round(low.difference(high).area, 2),
        vector=dict(level=HIGH, crs="WGS 84", order="longitude, latitude", decimal_places=7,
                    uncompressed_sha256=sha256(vector()).hexdigest()),
    )


INPUT_DIGESTS = {
    LINES: "7102500a6797736095f99cad214eaf654a5e155a3717de29a8fd3bee033b0181",
    NAMES: "983ca4e301fbd5d9fb2d84288e928f876916bacfcf7abfdad1085da246cbc825",
}


def verify_input(folder=None, *, refresh=False):
    """Re-read the upstream layers when supplied and verify the distributed subset."""
    if folder:
        for path, b in extract(folder).items():
            if sha256(b).hexdigest() != INPUT_DIGESTS[path]:
                raise ValueError(f"Source extraction mismatch for {path.name}")
            if refresh:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(packed(b) if path == LINES else b)
    for path, expected in INPUT_DIGESTS.items():
        b = gzip.decompress(path.read_bytes()) if path == LINES else path.read_bytes()
        if sha256(b).hexdigest() != expected:
            raise ValueError(f"Changed checked-in source for {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Check downloaded .7z")
    parser.add_argument("--extracted", type=Path, help="Search this release for the source layers")
    parser.add_argument("--vector", type=Path, help="Write high-water land as .geojson.gz")
    parser.add_argument("--verify", action="store_true", help="Check saved diagnostics and any vector")
    args = parser.parse_args()
    if args.archive:
        checked_file(args.archive, ARCHIVE_HASH)
    verify_input(args.extracted, refresh=not args.verify)
    path = AUDIT / "topology.json"
    output = (json.dumps(diagnostics(), ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    if args.verify:
        if path.read_bytes() != output:
            raise ValueError("Changed topology or projection")
        if args.vector and gzip.decompress(args.vector.read_bytes()) != vector():
            raise ValueError("Changed vector")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(output)
        if args.vector:
            args.vector.parent.mkdir(parents=True, exist_ok=True)
            args.vector.write_bytes(packed(vector()))
    print("Martinique • 281 source segments, 116 high-water islands, 97 low-water islands")


if __name__ == "__main__":
    main()
