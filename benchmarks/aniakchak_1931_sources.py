"""Optional replay of third-party field checks for Aniakchak 1931.

Supply the public sources locally. Nothing fetches, edits or republishes a scan.
The offline edition builder needs only the factual tables retained here.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
from hashlib import sha256
from io import StringIO
import json
from math import dist
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.ndimage import label, map_coordinates
from shapely.geometry import LineString, Polygon

from benchmarks import aniakchak_1931_geodesy as geo
from benchmarks.european_airfall import read_csv
from benchmarks.spurr_1992_archive_sources import first_sheet, gdal, table_rows

SOURCES = geo.SOURCE / "sources.csv"
CHECKS = geo.SOURCE / "checks"


def digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for segment in iter(lambda: stream.read(1024**2), b""):
            result.update(segment)
    return result.hexdigest()


def source_paths(folder, modes):
    selected = {}
    for row in read_csv(SOURCES):
        if row["verify"] not in modes:
            continue
        path = folder / row["local_file"]
        if path.stat().st_size != int(row["bytes"]) or digest(path) != row["sha256"]:
            raise ValueError(f"Review changed edition of {row['source']}: {row['url']}")
        selected[row["source"]] = path
    return selected


def native_plates(pdf, output):
    """Recover original DCT streams without rescaling the images."""
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        for row in read_csv(geo.SOURCE / "native-plates.csv"):
            p = row["pdf_page"]
            stem = Path(tmp) / f"p{p}"
            subprocess.run(["pdfimages", "-j", "-f", p, "-l", p, str(pdf), str(stem)], check=True)
            scan, = stem.parent.glob(stem.name + "-*.jpg")
            if digest(scan) != row["image_sha256"]:
                raise ValueError(f"Recheck PDF p. {p}")
            with Image.open(scan) as im:
                if im.size != (int(row["width"]), int(row["height"])):
                    raise ValueError(f"Unexpected raster dimensions on PDF p. {p}")
                if row["figure"] == "14":
                    ink = np.asarray(im.convert("L")) < 125
                    for v in read_csv(geo.SOURCE/"fig14-lines.csv"):
                        x = int(v["x_index"])
                        a, b = int(v["first_dark_index"]), int(v["last_dark_index"])
                        if ink[a-1, x] or ink[b+1, x] or not ink[a:b+1, x].all():
                            raise ValueError(f"Review the Fig. 14 trace at x={x}")
            destination = output / f"native-{p}.jpg"
            if destination.exists():
                if digest(destination) != row["image_sha256"]:
                    raise ValueError(f"Conflicting file {destination}")
            else:
                destination.write_bytes(scan.read_bytes())


def pp1810(path):
    result = []
    with ZipFile(path) as book:
        tabs = [s.get("name") for s in ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")]
        if tabs != ["Table B1", "Table B2"]:
            raise ValueError("Recheck sheets")
        shared = ET.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in si.findall(".//{*}t")) for si in shared]
        for n, sheet in enumerate(tabs, 1):
            data = ET.fromstring(book.read(f"xl/worksheets/sheet{n}.xml"))
            for row in data.findall(".//{*}row"):
                v = {}
                for c in row.findall("{*}c"):
                    col = c.get("r").rstrip("0123456789")
                    text = c.findtext("{*}v")
                    if col not in "ABCDEFGHI" or len(col) != 1 or not text:
                        continue
                    if c.find("{*}f") is not None:
                        raise ValueError("Revisit cell formula")
                    v[col] = strings[int(text)] if c.get("t") == "s" else text
                if sheet == "Table B1" and row.get("r") == "2":
                    if (v["D"], v["E"]) != ("N Latitude (NAD83)", "W Longitude (NAD83)"):
                        raise ValueError("Recheck coordinate convention")
                if v.get("F", "").startswith("Q31") or v.get("A", "").startswith("RNANI"):
                    if sheet != "Table B1":
                        raise ValueError("Review additional table")
                    result.append(dict(worksheet_row=row.get("r"), sampleid=v["A"], year=v["B"],
                                       geologist=v["C"].strip(), lat_nad83=f"{float(v['D']):.9f}",
                                       long_nad83=f"{-float(v['E']):.9f}", unit=v["F"], type=v["G"],
                                       mentions_cm_or_m=units(v.get("H", "") + " " + v.get("I", ""))))
    if len(result) != 56:
        raise ValueError("Review PP1810 B1")
    return {"pp1810-b1.csv": geo.table(result)}


def units(text):
    """Literal size tokens for review. Could be clast sizes, depths or distances."""
    tokens = re.findall(r"[<>~]?\s*\d+(?:\.\d+)?(?:[-–]\d+(?:\.\d+)?)?\+?\s*(?:mm|cm|m)\b",
                        text, re.IGNORECASE)
    return " | ".join(" ".join(t.split()) for t in tokens)


def mp164(path):
    ids = defaultdict(list)
    for link in table_rows(path, "relationship_samples_have_references"):
        ids[link["sampleid"]].append(link["citationid"])
    samples = [r for r in table_rows(path, "table_geodiva_samples_12072017")
               if r["tephraname"] == "Aniakchak 1931" or "3658" in ids[r["sampleid"]]]
    needed = {r["stationid"] for r in samples}
    stations = {s["stationid"]: s for s in table_rows(path, "geodiva_stations_12072017")
                if s["stationid"] in needed}
    if len(samples) != 275 or len(needed) != len(stations) or len(needed) != 82:
        raise ValueError("Review MP164 joins")
    result = []
    for r in sorted(samples, key=lambda item: item["sampleid"]):
        st = stations[r["stationid"]]
        if r["samptype"] != "Tephra Fall":
            raise ValueError(r["sampleid"])
        description = r["sampdes"]
        match = re.search(r"\bUnit\s+(T[123])\b", description, re.IGNORECASE)
        result.append(dict(sampleid=r["sampleid"], stationid=st["stationid"], tephraname=r["tephraname"],
                           citationid=" ".join(sorted(ids[r["sampleid"]])), samptype2=r["samptype2"],
                           lat_nad83=st["lat_nad83"], long_nad83=st["long_nad83"],
                           unit=match.group(1) if match else "", mentions_cm_or_m=units(description),
                           mentions_thick="yes" if "thick" in description.lower() else "no"))
    return {"mp164-samples.csv": geo.table(result),
            "mp164-contours.csv": geo.table(contours(path))}


def contours(path):
    """Compare projected contour areas. Any gap is recorded before closure."""
    content = json.loads(gdal(path, "alaska_tephra_contours", "-where", "citationid = 3658",
                              "-preserve_fid", "-lco", "COORDINATE_PRECISION=4", driver="GeoJSON"))
    features = sorted(content["features"], key=lambda f: f["id"])
    if (content["crs"]["properties"]["name"] != "urn:ogc:def:crs:EPSG::3338"
            or [f["id"] for f in features] != list(range(1, 17))):
        raise ValueError("Review MP164 contour set")
    for feature in features:
        p = feature["properties"]
        geojson = feature["geometry"]
        lines = geojson["coordinates"]
        if geojson["type"] != "MultiLineString" or len(lines) != 1 + int(feature["id"] == 4):
            raise ValueError("Review MP164 topology")
        length = sum(LineString(line).length for line in lines)
        # Fig. 10's outer line has two parts with matching west and east ends.
        # Join by shortest total endpoint distance. No inferred geometry for
        # the sketchy historical lobes of Fig. 13.
        if len(lines) == 1:
            loop, = lines
            gaps = [dist(loop[0], loop[-1])]
        else:
            a, b = lines
            gaps, tail = min((([dist(a[-1], z[0]), dist(z[-1], a[0])], z)
                              for z in (b, b[::-1])), key=lambda pair: sum(pair[0]))
            loop = a + tail
        historical = p["fig_num"] == "13"
        area = ""
        if not historical:
            polygon = Polygon(loop)
            if not polygon.is_valid:
                raise ValueError(f"Invalid MP164 polygon {feature['id']}")
            area = f"{polygon.area/1e6:.6f}"
        yield dict(fid=feature["id"], citationid=p["citationid"], fig_num=p["fig_num"],
                   sub_unit=p["sub_unit"].strip(), isopach_cm=p["isopach_cm"].strip(),
                   parts=len(lines), vertices=sum(map(len, lines)), length_m=f"{length:.2f}",
                   gaps_m=" ".join(f"{g:.2f}" for g in gaps), straight_closure_km2=area)


def rdf(path):
    with ZipFile(path) as book:
        stem = "data/rdf2025-2-geochemical-data"
        rows = dict(first_sheet(book.read(stem + ".xlsx")))
        fields = dict(first_sheet(book.read(stem + "-dictionary.xlsx")))
    for k, number, description in (("E", 6, "volcano"), ("F", 7, "volcano"),
                                    ("L", 13, "sample location"), ("M", 14, "sample location")):
        if rows[1][k] != fields[number]["A"] or description not in fields[number]["B"]:
            raise ValueError(k)
    found = [(n, r) for n, r in rows.items() if r.get("G") == "Aniakchak" and r.get("S") == "Aniakchak 1931/5"]
    (number, row), = found
    out = {rows[1][k]: str(float(row[k])) if k in "EFLM" else row.get(k, "") for k in "ABDEFGHIJKLMNS"}
    if number != 4 or row["N"] != "Lava":
        raise ValueError("Review RDF 2025–2 assignment")
    return {"rdf-2025-2.csv": geo.table([dict(worksheet_row=number, **out)])}


def pr126_rows(path):
    with ZipFile(path) as archive:
        name, = [n for n in archive.namelist() if n.endswith("_data.csv")]
        content = archive.read(name).decode("cp1252")
    return [r for r in csv.DictReader(StringIO(content)) if r["row_num"].strip()]


def pr126(paths):
    groups = defaultdict(list)
    for sheet, expected in (("A", 161), ("B", 68)):
        rows = pr126_rows(paths["PR126"+sheet])
        if [int(r["row_num"]) for r in rows] != list(range(1, expected+1)):
            raise ValueError(f"PR126 {sheet} order")
        for r in rows:
            date = datetime.strptime(r.get("date_collected") or r["date_measured"], "%m/%d/%Y").date()
            k = (sheet, r["station_id"], date.isoformat(), r["lat_nad83"], r["long_nad83"])
            groups[k].append(r)
    if len(groups) != 97:
        raise ValueError("Review additional PR126 locations")
    result = []
    for (sheet, station, day, y, x), records in groups.items():
        labels = [r["sample_id"] for r in records if "1931" in (r.get("eruptive_unit", "") + r.get("description", ""))]
        result.append(dict(appendix=sheet, stationid=station, date=day, lat_nad83=y, long_nad83=x,
                           row_numbers=" ".join(r["row_num"] for r in records),
                           mentions_1931=" ".join(labels)))
    return {"pr126-survey.csv": geo.table(result)}


class Tile:
    """Use the pixel-is-area convention in these particular 3DEP GeoTIFFs."""

    def __init__(self, path, metadata):
        meta = ET.parse(metadata)
        if ("1983" not in meta.findtext(".//horizdn") or "1988" not in meta.findtext(".//altdatum")):
            raise ValueError("Review grid datums")
        self.name = path.stem
        with Image.open(path) as grid:
            dx, dy, _ = grid.tag_v2[33550]
            i, j, _, x0, y0, _ = grid.tag_v2[33922]
            keys = grid.tag_v2[34735]
            if (grid.mode != "F" or grid.size != (3612, 3612) or str(grid.tag_v2[42113]) != "-999999"
                    or keys[8:16] != (1025, 0, 1, 1, 2048, 0, 1, 4269)
                    or i or j or not np.allclose((dx, dy), 1/3600., rtol=1e-8, atol=0.)):
                raise ValueError("Unreviewed 3DEP grid")
            self.scale = np.asarray((dx, -dy))
            self.origin = np.asarray((x0, y0)) + self.scale/2
            self.data = np.asarray(grid)

    def sample(self, point):
        cr = (point - self.origin)/self.scale
        value = float(map_coordinates(self.data, cr[::-1, None], order=1, cval=-9999.)[0])
        if not (0 <= value < 2000):
            raise ValueError(f"No terrain data at {point}")
        return f"{value:.1f}"


def crater(tile, origin):
    """Independent geographic check of present topography. No 1931 depth obtained."""
    c, r = np.rint((origin - tile.origin)/tile.scale).astype(int)
    window = tile.data[r-41:r+42, c-74:c+75]
    result = []
    for level in range(480, 601, 5):
        for neighborhood in (4, 8):
            structure = None if neighborhood == 4 else np.ones((3, 3))
            regions, _ = label(window <= level, structure=structure)
            k = regions[41, 74]
            if not k:
                role = "center above level"
                xy = ["", ""]
                n = d = ""
            else:
                mask = regions == k
                n = int(mask.sum())
                if mask[[0, -1]].any() or mask[:, [0, -1]].any():
                    role = "reaches window edge"
                    xy = ["", ""]
                    d = ""
                else:
                    role = "enclosed"
                    rows, cols = np.where(mask)
                    xy = tile.origin + tile.scale*[cols.mean()+c-74, rows.mean()+r-41]
                    d = f"{geo.distance(origin, xy):.1f}"
                    xy = [f"{z:.8f}" for z in xy]
            result.append(dict(level_m=level, neighbors=neighborhood, status=role, cells=n,
                               longitude=xy[0], latitude=xy[1], offset_m=d))
    return result


def terrain(paths):
    rows = {}
    survey = geo.sections()
    plates = geo.plates()
    points = geo.positions(survey, geo.marks(), plates)
    origin = np.array(geo.vent_audit(points, plates)["accepted_lonlat"])
    basin = []
    for name in ("n57w159", "n58w159", "n57w158"):
        tile = Tile(paths[name], paths[name+"-metadata"])
        if name == "n57w159":
            basin = crater(tile, origin)
        for k, r in survey.items():
            if not r["elevation_m"]:
                continue
            point = points[k] if k != "41-BB" else geo.raw(r)
            if f"n{int(np.ceil(point[1]))}w{int(np.ceil(-point[0]))}" != name:
                continue
            rows[k] = dict(site=k, tile=name, field_elevation_m=r["elevation_m"],
                           longitude=f"{point[0]:.8f}", latitude=f"{point[1]:.8f}",
                           direct_terrain_m=tile.sample(point), transformed_terrain_m=tile.sample(geo.modern(point)))
        del tile
    if set(rows) != {k for k, r in survey.items() if r["elevation_m"]}:
        raise ValueError("Review terrain coverage")
    return {"terrain.csv": geo.table(rows[k] for k in survey if k in rows),
            "crater-basin.csv": geo.table(basin)}


def avo_positions(folder):
    found = []
    for src in read_csv(SOURCES):
        if not src["source"].startswith("AVO-"):
            continue
        page = (folder / src["local_file"]).read_text(encoding="utf-8")
        sample, = re.findall(r"<h1>Sample:\s*([^\s<]+)", page)
        (station_ref, name), = re.findall(r'href="/geochem/station/(\d+)">([^<]+)</a>', page)
        (y, x), = re.findall(r"L\.latLng\(([\d.]+),\s*(-[\d.]+)\)", page)
        found.append(dict(sampleid=sample, sample_ref=src["source"][4:],
                          stationid=name, station_ref=station_ref, lat_nad83=y, long_nad83=x))
    return {"avo-samples.csv": geo.table(found)}


def extract(paths):
    yield from pp1810(paths["PP1810B"]).items()
    yield from rdf(paths["RDF2025-2"]).items()
    yield from pr126(paths).items()
    yield from mp164(paths["MP164"]).items()
    yield from terrain(paths).items()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path, help="Base for local_file in sources.csv")
    parser.add_argument("--extract", action="store_true", help="Re-extract tabular checks")
    parser.add_argument("--native-dir", type=Path, help="Extract and verify raw scanned plates")
    parser.add_argument("--review", action="store_true", help="Check remaining static source hashes")
    parser.add_argument("--web", action="store_true", help="Compare live sample names, stations and positions")
    parser.add_argument("--write", action="store_true", help="Write selected extracts in place of checking bytes")
    args = parser.parse_args()
    modes = set()
    if args.extract:
        modes.add("extract")
    if args.native_dir:
        modes.add("plates")
    if args.review:
        modes.add("review")
    if not modes and not args.web:
        parser.error("Select --extract, --native-dir, --review or --web")
    paths = source_paths(args.folder, modes)
    if args.native_dir:
        native_plates(paths["N03"], args.native_dir)
    artifacts = dict(extract(paths)) if args.extract else {}
    if args.web:
        artifacts.update(avo_positions(args.folder))
    for name, data in artifacts.items():
        path = CHECKS / name
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise SystemExit(f"Changed source or transcribed data in {path}")
    print(f"Verified {len(paths)} static sources. {'Wrote' if args.write else 'Verified'} {len(artifacts)} extracts.")


if __name__ == "__main__":
    main()
