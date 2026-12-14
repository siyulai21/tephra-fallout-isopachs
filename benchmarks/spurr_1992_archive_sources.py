"""Extract factual archive records from two original Alaska DGGS datasets.

Optional source verification only. The registration replay and tests need no GDAL
or external downloads. Never export the article image used to identify the marks.
"""
import argparse
import csv
from datetime import date, timedelta
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
from xml.etree import ElementTree
from zipfile import ZipFile

from benchmarks.european_airfall import read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

ARCHIVE = Path(__file__).resolve().parents[1] / "data/audits/spurr-1992/archives"


def verify_bytes(name, content):
    row, = (row for row in read_csv(ARCHIVE / "sources.csv") if row["source"] == name)
    if sha256(content).hexdigest() != row["sha256"]:
        raise ValueError(f"Review new edition of {name} before re-extraction")


def records(rows):
    return csv_bytes(list(rows[0]), rows)


def first_sheet(content):
    """Read cached literals from the sole sheet in a pinned, unmodified OOXML file."""
    with ZipFile(BytesIO(content)) as book:
        workbook = ElementTree.fromstring(book.read("xl/workbook.xml"))
        properties = workbook.find("{*}workbookPr")
        if (len(workbook.findall(".//{*}sheet")) != 1 or
                properties is not None and properties.get("date1904") in ("true", "1")):
            raise ValueError("Check sheet or time origin")
        shared = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        strings = ["".join(t.text or "" for t in si.findall(".//{*}t")) for si in shared]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
        for row in sheet.findall(".//{*}row"):
            result = {}
            for cell in row.findall("{*}c"):
                value = cell.findtext("{*}v")
                if value is None:
                    continue
                if cell.find("{*}f") is not None:
                    raise ValueError("Revisit formula cells before reading")
                if cell.get("t") == "s":
                    value = strings[int(value)]
                result[cell.get("r").rstrip("0123456789")] = value
            yield int(row.get("r")), result


def whole_rock(path):
    verify_bytes("RDF2025-2", path.read_bytes())
    with ZipFile(path) as source:
        stem = "data/rdf2025-2-geochemical-data"
        fields = dict(first_sheet(source.read(stem + "-dictionary.xlsx")))
        rows = dict(first_sheet(source.read(stem + ".xlsx")))
    for key, reference, role in (("E", 6, "volcano"), ("F", 7, "volcano"),
                                 ("L", 13, "sample location"), ("M", 14, "sample location")):
        if rows[1][key] != fields[reference]["A"] or role not in fields[reference]["B"]:
            raise ValueError(f"Recheck definition of {key}")
    result = []
    for number, row in rows.items():
        if row.get("G") != "Spurr":
            continue
        # Keep field names, including the archive's unconventional F heading.
        data = {rows[1][c]: row.get(c, "") for c in "ABDEFHIJKLMNPQRS"}
        for k in "EFLM":
            field = rows[1][k]
            if data[field]:
                data[field] = str(float(data[field]))
        raw = row["J"]
        decoded = raw if raw == "1992" else (date(1899, 12, 30) + timedelta(days=int(raw))).isoformat()
        result.append(dict(worksheet_row=number, **data, date_or_year=decoded))
    if [r["worksheet_row"] for r in result] != list(range(442, 462)):
        raise ValueError("Unreviewed Spurr sample set")
    return {"rdf-whole-rock.csv": records(result)}


def gdal(path, table, *options, driver="CSV"):
    dataset = f"/vsizip/{path.resolve()}/arc_gis_pub/mp164.gdb"
    return subprocess.check_output(
        ["ogr2ogr", "-f", driver, "/vsistdout/", dataset, table, *options],
        encoding="utf-8",
    )


def table_rows(*args):
    output = gdal(*args)
    previous = csv.field_size_limit(500_000)
    try:
        return list(csv.DictReader(StringIO(output)))
    finally:
        csv.field_size_limit(previous)


def geodiva(path):
    samples = table_rows(path, "table_geodiva_samples_12072017", "-where",
                         "tephraname = 'Crater Peak 1992'")
    needed = {s["stationid"] for s in samples}
    inventory = table_rows(path, "geodiva_stations_12072017")
    stations = [s for s in inventory if s["stationid"] in needed]
    references = table_rows(path, "relationship_samples_have_references")
    if len(samples) != 21 or len(needed) != len(stations) or len(needed) != 10:
        raise ValueError("Reassess MP164 station joins")
    result = []
    for row in sorted(samples, key=lambda s: s["sampleid"]):
        sample = row["sampleid"]
        st, = (s for s in stations if s["stationid"] == row["stationid"])
        citation, = (r["citationid"] for r in references if r["sampleid"] == sample)
        if row["samptype"] != "Tephra Fall":
            raise ValueError(sample)
        result.append(dict(sampleid=sample, stationid=st["stationid"], at_num=row["at_num"],
                           citationid=citation, lat_nad83=st["lat_nad83"], long_nad83=st["long_nad83"],
                           samp_date=row["samp_date"], samptype2=row["samptype2"],
                           mentions_thickness="yes" if "thick" in row["sampdes"].lower() else "no"))
    wallace = [{k: r[k] for k in ("stationid", "lat_nad83", "long_nad83")}
               for r in inventory if r["stationid"].startswith("01KW-CP")]
    if len(wallace) != 4:
        raise ValueError("Reassess Wallace station set")
    return {"mp164-samples.csv": records(result),
            "mp164-wallace.csv": records(sorted(wallace, key=lambda row: row["stationid"]))}


def mp164(path):
    verify_bytes("MP164", path.read_bytes())
    query = ("-where", "tephraname = 'Spurr 1992' AND citationid = 128",
             "-preserve_fid", "-lco", "COORDINATE_PRECISION=4")
    data = json.loads(gdal(path, "alaska_tephra_contours", *query, driver="GeoJSON"))
    items = sorted(data["features"], key=lambda f: f["id"])
    if (data["crs"]["properties"]["name"] != "urn:ogc:def:crs:EPSG::3338" or
            [f["id"] for f in items] != [644, 645, 646]):
        raise ValueError("Check native map and IDs")
    result = []
    for f in items:
        p = f["properties"]
        if (p["fig_num"] != "4" or any(p[k].strip() for k in ("isopach_cm", "mass_gm2", "pleth_cm"))
                or f["geometry"]["type"] != "MultiLineString"):
            raise ValueError("Reassess map feature")
        line, = f["geometry"]["coordinates"]
        for label, pt in [("start", line[0]), ("end", line[-1])]:
            result.append(dict(mark=f"{f['id']}-{label}", month=p["sub_unit"], vertices=len(line),
                               easting_m=f"{pt[0]:.4f}", northing_m=f"{pt[1]:.4f}"))
    figures = table_rows(path, "table_alaska_tephra_contours_figures", "-where",
                         "REL_OBJECTID IN (644,645,646)", "-mapFieldType", "Binary=String")
    if sorted(f["REL_OBJECTID"] for f in figures) != ["644", "645", "646"]:
        raise ValueError("Check associated figures")
    for figure in figures:
        verify_bytes("Gardner-4", bytes.fromhex(figure["DATA"]))
    return {"mp164-endpoints.csv": records(result), **geodiva(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rdf", type=Path, help="DGGS Raw Data File 2025-2 ZIP")
    parser.add_argument("--mp164", type=Path, help="DGGS MP164 ZIP. Requires ogr2ogr.")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.rdf and not args.mp164:
        parser.error("Select at least one source")
    files = {}
    if args.rdf:
        files.update(whole_rock(args.rdf))
    if args.mp164:
        files.update(mp164(args.mp164))
    for name, content in files.items():
        path = ARCHIVE / name
        if args.verify:
            if path.read_bytes() != content:
                raise SystemExit(f"Different extract for {name}")
        else:
            path.write_bytes(content)


if __name__ == "__main__":
    main()
