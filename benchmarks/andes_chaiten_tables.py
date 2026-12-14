"""Optional source-to-transcript checks for the Chaitén 2008 audit.

Use local originals for which you have access. The routine verifies their hashes
before invoking pdftotext or reading the raw cells of the OOXML supplement.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re
from subprocess import check_output
from xml.etree import ElementTree
from zipfile import ZipFile

from benchmarks.european_airfall import SOURCE, read_csv
from benchmarks.sakurajima_satsuma import csv_bytes

FOLDER = SOURCE / "chaiten-2008"


def pages(path):
    text = check_output(["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"])
    return text.decode("utf-8").split("\f")


def watt(path):
    text = pages(path)
    for page in (189, 190, 191):
        pairs = re.findall(r"(\d\d-\d\d)\s+(-[\d.]+)\s+(-[\d.]+)\s+([.\d]+)", text[page - 1])
        for column, block in enumerate(("left", "right")):
            for n, (code, lat, lon, mm) in enumerate(pairs[column::2], 1):
                yield dict(locality=code, latitude=lat, longitude=lon, thickness_mm=mm,
                           page=page + 164, block=block, row=n)


def martin(table1, table2):
    lines = [line.split()[-7:] for line in pages(table1)[0].splitlines()[2:6]]
    for n, (code, lat, lon, mm) in enumerate(zip(*lines, strict=True), 1):
        yield dict(sample=code, latitude=lat, longitude=lon, thickness_mm=mm, remeasured_mm="",
                   table=1, position=n, collected="")
    lines = pages(table2)[0].splitlines()
    for n, line in enumerate((s for s in lines if "/0" in s), 1):
        code, date, lat, lon, mm, *later = line.replace("(", " (").split()
        yield dict(sample=code, latitude=lat, longitude=lon, thickness_mm=mm,
                   remeasured_mm=later[0].strip("()") if later else "", table=2, position=n, collected=date)


def sm1a(path):
    first, second, *_ = pages(path)
    for page, lines in ((1, first.splitlines()[4:26]), (2, second.splitlines()[2:44])):
        for n, line in enumerate(lines, 1):
            *name, north, east, _, _, mpa, distance = line.split()
            yield dict(page=page, row=n, sample=name[0] if name else "", northing=north,
                       easting=east, mpa_printed_g_m2=mpa, distance_km=distance)


def sm2(path):
    with ZipFile(path) as z:
        book = ElementTree.fromstring(z.read("xl/workbook.xml"))
        if book.find(".//{*}sheet").get("name") != "Convolution":
            raise ValueError("Expected first worksheet Convolution")
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
    cells = {c.get("r"): c.findtext("{*}v") for c in sheet.findall(".//{*}c")}
    for i in range(2, 66):
        prefix, letter = divmod(i, 26)
        key = (chr(64 + prefix) if prefix else "") + chr(65 + letter)
        yield dict(column=key, northing=cells[key + "21"], easting=cells[key + "22"],
                   distance_km=cells[key + "26"])


def durant(path):
    lines = [s.strip() for line in pages(path) for s in line.splitlines()
             if re.match(r"^\s*CH0805_\d+\s.*°", s)]
    for s in lines:
        # Observation and eruption dates are adjacent when there is no time.
        # Retain the printed years, including CH0805_26 and CH0805_27.
        m = re.fullmatch(r"(CH0805_\d+)\s+(?:(\d+(?:–\d+)? May 2008)\s+)?"
                         r"(?:([\d:–]+)\s+)?(\d+(?:–\d+)? May 200[89]\??)\s+"
                         r"(-?\d+\.\d+)°\s+(\d+\.\d+)°\s+(\d+\.\d+)(?:\s+(.*))?", s)
        if not m:
            raise ValueError(s)
        sample, date, time, event, lat, lon, distance, comments = m.groups("")
        yield dict(sample=sample, collected=date, time=time, eruption=event, latitude=lat,
                   longitude=lon, distance_km=distance, comments=comments)


def agriculture(path):
    for line in pages(path)[5].splitlines():
        if "Cháiten" not in line:
            continue
        ident, _, name, country, km, _, use, farmer, actual, *_ = line.replace("Lago Epolon", "Lago_Epolon").split()
        yield dict(farm=ident, locality=name.replace("_", " "), country=country,
                   distance_km=km, farm_type=use, farmer_mm=farmer, actual_mm=actual)


def soil(path):
    with ZipFile(path) as z:
        name, = z.namelist()
        pdf = z.read(name)
    lines = check_output(["pdftotext", "-layout", "-enc", "UTF-8", "-", "-"], input=pdf)
    plots = lines.decode("utf-8").split("\f")[2].splitlines()
    lines = [s.strip() for s in plots if re.match(r"^\s*\d{4}\s", s)]
    for i, line in enumerate(lines):
        site = ("El Refugio", "Roa", "Lago Rosario", "Oeste")[i // 6]
        vegetation = "pine" if i % 6 < 3 else "cypress"
        sample, cm, _, _, _, slope, altitude, km, *_ = line.replace(site, "").split()
        if not ("," in cm and km.isdigit()):
            raise ValueError(line)
        yield dict(sample=sample, site=site, vegetation=vegetation, ash_cm=cm,
                   slope_percent=slope, altitude_m=altitude, distance_km=km)


def transcripts(folder):
    files = {r["id"]: r for r in read_csv(FOLDER / "originals.csv")}

    def source(key):
        r = files[key]
        path = folder / r["local_name"]
        if sha256(path.read_bytes()).hexdigest() != r["sha256"]:
            raise ValueError(f"Different edition of {key}")
        return path

    groups = {
        "Durant-2.csv": (durant(source("D")), 34),
        "Craig-farms.csv": (agriculture(source("AG")), 13),
        "Forest-profiles.csv": (soil(source("SOIL")), 24),
        "Watt-G.csv": (watt(source("W")), 196),
        "Martin-S1-S2.csv": (martin(source("M1"), source("M2")), 57),
        "Alfano-SM1.A.csv": (sm1a(source("A16-S1")), 64),
        "Alfano-SM2.csv": (sm2(source("A16-S2")), 64),
    }
    for name, (values, total) in groups.items():
        rows = list(values)
        if len(rows) != total:
            raise ValueError(f"Unexpected {name} source row count")
        yield FOLDER / name, csv_bytes(list(rows[0]), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("originals", type=Path, help="Local directory with private copies as named in originals.csv")
    args = parser.parse_args()
    for output, payload in transcripts(args.originals):
        if output.read_bytes() != payload:
            raise ValueError(f"Different transcription: {output.name}")
        print(output.name, "matches")
