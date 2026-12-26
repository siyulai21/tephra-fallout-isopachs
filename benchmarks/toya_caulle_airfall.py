"""Replay the Cordón Caulle Unit I survey and the Tōya ash locality audit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer

from benchmarks.european_airfall import ROOT, SOURCE, accept, hold, json_bytes, read_csv, record
from benchmarks.japanese_caldera_airfall import GEOD, features, publication_files
from benchmarks.sakurajima_satsuma import csv_bytes

CAULLE = "cordon-caulle-2011"
TOYA = "toya"
CASES = {
    CAULLE: ("unit-i", "Cordón Caulle Unit I, the primary airfall of 4–5 June 2011 (layers A–F)."),
    TOYA: ("field-review", "Tōya ash from the ca. 109 ka caldera-forming eruption, including correlated distal airborne beds."),
}
PISTOLESI = "Pistolesi et al. (2015), Table ESM1"
GSJ = "Takarada et al. (2025), GSJ LVI 5 v03"
CAULLE_COLUMNS = ["station", "UTM", "A", "B", "C", "D", "E", "F", "G", "H", "K1", "K2",
                  "K3", "K4", "K5", "K tot", "A-B", "C-D", "B-F", "C-F", "A-F"]


CAULLE_TABLE_SHA256 = "bd80ee4f6437458d59156178ab52f27cc84f2711c61babe3af869b7eab05208b"
TOYA_TABLE_SHA256 = "fa070f25a004d81decaa9673a5d66fbae41fc7eb1d8bcd5730528e01176af564"


def station_table(folder, transcription):
    receipt = json.loads((folder / "upstream.json").read_text())
    source = folder / "Pistolesi-ESM1.docx"
    if not source.exists():
        # Published transcription, checked against the unmodified publisher
        # table before the original moved to private storage.
        if sha256(transcription.read_bytes()).hexdigest() != CAULLE_TABLE_SHA256:
            raise ValueError("Pistolesi transcription has changed")
        rows = read_csv(transcription)
        if len(rows) != receipt["rows"] or list(rows[0]) != CAULLE_COLUMNS:
            raise ValueError("Unexpected Unit I transcription layout")
        return rows
    if sha256(source.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("Pistolesi Table ESM1 has changed")
    with ZipFile(source) as archive:
        doc = ElementTree.fromstring(archive.read("word/document.xml"))
    table, = doc.findall(".//{*}tbl")
    cells = [["".join(cell.itertext()).strip() for cell in line.findall("{*}tc")]
             for line in table.findall("{*}tr")]
    if len(cells) != receipt["rows"] + 2 or cells[1][2:] != CAULLE_COLUMNS[2:]:
        raise ValueError("Unexpected Unit I table layout")
    rows = [dict(zip(CAULLE_COLUMNS, values, strict=True)) for values in cells[2:]]
    if sha256(csv_bytes(CAULLE_COLUMNS, rows)).hexdigest() != CAULLE_TABLE_SHA256:
        raise ValueError("Pistolesi table and recorded transcription disagree")
    return rows


def caulle():
    transcription = station_table(SOURCE / CAULLE, ROOT / "data/audits" / CAULLE / "layer-table.csv")
    references = {"1": "Vent area", "2": "Río Gol Gol", "3": "Paso Cardenal Samoré", "4": "Lago Espejo",
                  "5": "Villa La Angostura", "6": "San Carlos de Bariloche", "7": "Ingeniero Jacobacci"}
    transforms = {zone: Transformer.from_crs(32700 + zone, 4326, always_xy=True) for zone in (18, 19)}
    rows = []
    for number, c in enumerate(transcription, 3):
        zone, _, east, north = re.fullmatch(r"(18|19)([GH]) (\d+) (\d+)", c["UTM"]).groups()
        lon, lat = transforms[int(zone)].transform(int(east), int(north))
        station, _, key_section = c["station"].partition(" (")
        key = "PC-" + station.replace(" ", "").upper()
        site = (references[key_section.rstrip(")")] + ", " if key_section else "") + "section " + station
        row = record(key, site, f"{lon:.8f}", f"{lat:.8f}", c["A-F"], "surveyed Unit I section",
                     f"{PISTOLESI}, section {c['station']}, A–F", f"Word table row {number}, {c['UTM']} (WGS84).")
        if key == "PC-038":
            if (c["A-F"], c["C-F"]) != ("-", "3"):
                raise ValueError("Section 038 partial-unit arithmetic has changed")
            accept(row, "lower_limit", "3", "C–F is 3 cm. A is zero and B is unquantified. This is a preserved component minimum.")
        elif c["A-F"] == "-":
            hold(row, "unresolved_horizon", "The A–F cell is blank-coded and no positive measured component or local detection threshold is reported.")
        elif float(c["A-F"]) == 0:
            hold(row, "unresolved_horizon", "The field table records zero for A–F. No section-specific recognition threshold or numerical upper bound is given.")
        else:
            accept(row, "measurement", c["A-F"], "Published cumulative A–F thickness. Overlapping subtotal columns contribute no additional observation.")
            if key in {"PC-GPS53", "PC-GPS159"}:
                row["decision"] += " The C–F subtotal is negative in the source. Sensitivity omits this total."
        rows.append(row)
    vent = (-72 - 8 / 60, -40 - 32 / 60)
    return rows, vent, {"layer-table.csv": csv_bytes(CAULLE_COLUMNS, transcription)}


def measured_or_bound(row, raw):
    match = re.fullmatch(r"([<>]?)(\d+(?:\.\d+)?)", raw)
    if match:
        kind = {"": "measurement", "<": "upper_limit", ">": "lower_limit"}[match[1]]
        accept(row, kind, match[2], "Local fallout thickness in the original-text attribute, in centimetres.")
    elif match := re.fullmatch(r"(\d+)-(\d+)", raw):
        accept(row, "interval", match[1], "Both published endpoints of the local thickness range.", match[2])
    elif raw == "tr":
        hold(row, "occurrence_only", "Trace occurrence. No site-specific observation threshold is reported.")
    elif raw == "?":
        hold(row, "unclear_thickness", "The compiler reports an unknown thickness.")
    else:
        raise ValueError(f"Unreviewed thickness at {row['id']}: {raw}")


def cruise_positions(folder):
    """Register the MD179 station panel and test it against three navigated cores."""
    controls = read_csv(folder / "cruise-controls.csv")
    transforms = {}
    for axis in ("lon", "lat"):
        points = [r for r in controls if r["axis"] == axis]
        transforms[axis] = np.polyfit([float(r["pixel"]) for r in points],
                                      [float(r["degrees"]) for r in points], 1)
    positions = {}
    for site in read_csv(folder / "cruise-stations.csv"):
        lon = np.polyval(transforms["lon"], float(site["x_px"]))
        lat = np.polyval(transforms["lat"], float(site["y_px"]))
        if site["longitude"]:
            error = GEOD.inv(lon, lat, float(site["longitude"]), float(site["latitude"]))[2]
            if error > 150:
                raise ValueError(f"Station and navigation disagree at {site['station']}")
        else:
            positions[site["id"]] = f"{lon:.4f}", f"{lat:.4f}"
    return positions


def toya():
    folder = SOURCE / TOYA
    decisions = {d["id"]: d for d in read_csv(folder / "field-records.csv")}
    rows = []
    for n, x, y, fields in features(TOYA, "thickness_points_Toya_Ash"):
        raw, native = fields["層厚"], fields["データ"]
        row = record(f"T{n:03}", native, x, y, raw, "GSJ Toya Ash thickness point",
                     f"{GSJ}, feature {n}. {fields['文献']}",
                     f"{native} / {x}, {y} / 層厚={raw}, display thickness={fields['thickness']}")
        measured_or_bound(row, raw)
        rows.append(row)
    if len(rows) != 62:
        raise ValueError("Unexpected GSJ Tōya point count")
    native = {r["id"]: r for r in rows}
    for key, d in decisions.items():
        if key in native:
            r = native[key]
            if r["source_value_cm"] != d["printed"]:
                raise ValueError(f"Field review disagrees with native thickness at {key}")
            r["reference"] += " / " + d["reference"]
            r["site"] = d["site"] or r["site"]
        else:
            r = record(key, d["site"], "", "", d["printed"], d["source_class"], d["reference"])
            rows.append(r)
        if d["longitude"] or d["latitude"]:
            r.update(longitude=d["longitude"], latitude=d["latitude"])
        if d["kind"]:
            accept(r, d["kind"], d["cm"], d["decision"], d["upper_cm"])
        else:
            r.update(kind="", value_cm="", upper_cm="")
            hold(r, d["reading"], d["decision"], d["same_as"])
        if key in native and not d["reading"] and not d["kind"] and not d["same_as"]:
            # A disputed printed coordinate is in the native ledger only, never a modeled probe.
            r.update(longitude="", latitude="")
    positions = cruise_positions(folder)
    for row in rows:
        if row["id"] in positions:
            row["longitude"], row["latitude"] = positions[row["id"]]
    # Use the bounding-box centre of the mapped caldera rim in the native CRS.
    name = next(k for k in json.loads((folder / "upstream.json").read_text())["members"]
                if k.endswith("/Toya_Caldera_rim.shp"))
    with ZipFile(folder / "fall-points.zip") as archive:
        rim = archive.read(name)
    if sha256(rim).hexdigest() != json.loads((folder / "upstream.json").read_text())["members"][name]:
        raise ValueError("Tōya rim geometry changed")
    w, s, e, n = struct.unpack_from("<4d", rim, 36)
    vent = Transformer.from_crs(4612, 4326, always_xy=True).transform((w + e) / 2, (s + n) / 2)
    return rows, vent, {}


def build(slug):
    rows, vent, extra = caulle() if slug == CAULLE else toya()
    edition, target = CASES[slug]
    stem = ROOT / ("data/replay" if slug == CAULLE else "data/inputs") / f"{slug}-{edition}"
    files = publication_files(slug, vent, target, rows, Path(f"{stem}-reported.csv"), Path(f"{stem}-fitting.csv"))
    files.update({ROOT / "data/audits" / slug / name: value for name, value in extra.items()})
    receipt = ROOT / "data/audits" / slug / "provenance.json"
    data = json.loads(files[receipt])
    # The original source inventory identifies the audited edition, including
    # linked originals. Verify any locally supplied copy before retaining its hash.
    hashes = data["source_sha256"]
    if slug == TOYA:
        name, digest = "Machida-Table1.pdf", TOYA_TABLE_SHA256
    else:
        name = "Pistolesi-ESM1.docx"
        digest = json.loads((SOURCE / slug / "upstream.json").read_text())["sha256"]
    if name in hashes and hashes[name] != digest:
        raise ValueError(f"Source checksum mismatch for {name}")
    hashes[name] = digest
    data["source_sha256"] = dict(sorted(hashes.items()))
    if slug == TOYA:
        data["principal_limits"] = [
            dict(evidence_id=r["id"], interpreted_upper_cm=float(r["value_cm"]),
                 derivation=r["decision"], qualifications="Conditional on local retention within the reported host or spot.")
            for r in rows if r["id"] in {"T021", "T022", "T058", "NGA-1"}
        ]
        data["preceding_release"] = {
            "revision": "fce3d34f8b41bc1d48ac0fcd7ed1f74971797b8c",
            "reported_sha256": "efdc3652815848066c7f45596c1d47b376e9dbde430224c24573ad596bbd2a66",
            "fitting_sha256": "a0e474c7e1cc58ed2febf487b18ac36315ef7d0478d2147473c93dc79a8b1c9e",
        }
    files[receipt] = json_bytes(data)
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--station-maps", action="store_true", help="Regenerate the annotated MD179 station map and close-ups.")
    args = parser.parse_args()
    if args.station_maps:
        from benchmarks.japanese_caldera_maps import review
        stations = read_csv(SOURCE / TOYA / "cruise-stations.csv")
        candidates = [(r["id"], float(r["x_px"]), float(r["y_px"]), r["station"], r["role"]) for r in stations]
        review(TOYA, "kakuwa-fig1b.png", candidates, (0, 0, 490, 630), "md179")
    if not (SOURCE / CAULLE / "Pistolesi-ESM1.docx").exists():
        print("Cordón Caulle uses the verified 96-row transcription. Original DOCX absent.")
    if not (SOURCE / TOYA / "Machida-Table1.pdf").exists():
        print("Tōya uses the field records. Original Table 1 PDF absent.")
    for case in CASES:
        for path, content in build(case).items():
            if args.verify:
                if path.read_bytes() != content:
                    raise ValueError(f"Field audit differs: {path}")
            else:
                path.write_bytes(content)
