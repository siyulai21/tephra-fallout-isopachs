"""Optional source replay of the four probable Aniakchak T1 sample links."""

import argparse
from collections import Counter
import csv
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

DATA = Path(__file__).resolve().parents[1] / "data"
SOURCES = DATA / "sources/aniakchak-1931-t1/sources.csv"
TABLE = DATA / "audits/aniakchak-1931/reconstruction/basal.csv"
OXIDES = "volcanoes_of_alaska/pr126/data/pr126-appendix_f_FeTi_oxides_data.csv"
F_HASH = "9d17049e72be00a3b4ec4a1ed9202cf831be4e68d80add149c01fa7fe21bb94f"


def checked(path, expected):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"Check the source edition of {path.name}")
    return BytesIO(raw)


def survey(workbook):
    """Use the original stored workbook values, including cached oxide results."""
    with SOURCES.open(newline="") as stream:
        digest = next(r["sha256"] for r in csv.DictReader(stream) if r["source"] == "PP1810B")
    with ZipFile(checked(workbook, digest)) as book:
        strings = ["".join(v.itertext()) for v in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows, years, units = [], {}, Counter()
    for row in sheet.findall(".//{*}row"):
        n = row.get("r")
        v = {c.get("r").rstrip("0123456789"): strings[int(raw)] if c.get("t") == "s" else raw
             for c in row if (raw := c.findtext("{*}v")) is not None}
        if not v.get("F", "").startswith("Q31"):
            continue
        units[v["F"]] += 1
        if v["F"] not in ("Q31t", "Q31t?") or not 65 <= Decimal(v["J"]) <= 69:
            continue
        basal = "basal" in (v.get("H", "") + " " + v.get("I", "")).lower().split()
        rows.append([n, v["A"], v["F"], format(Decimal(v["J"]), ".2f"), format(Decimal(v["R"]), ".3f"),
                     v["AB"], v["AC"], "yes" if basal else "no", "PP1810B-" + n if basal else ""])
        if basal:
            years[v["A"].lower()] = int(v["B"])
    with TABLE.open(newline="") as stream:
        saved = list(csv.reader(stream))[1:]
    if units != {"Q31t": 36, "Q31t?": 6, "Q31l": 14} or len(rows) != 11 or rows != saved or len(years) != 4:
        raise ValueError("Recheck the B1 selection, names and elemental values")
    return years


def verify(workbook, appendix):
    years = survey(workbook)
    with ZipFile(checked(appendix, F_HASH)) as source:
        rows = list(enumerate(csv.DictReader(StringIO(source.read(OXIDES).decode("cp1252"))), 2))
    for name, start, stop in (("97ANB-45f", 176, 187), ("98ANB-65a", 188, 200)):
        sample = {i: r for i, r in rows if r["sample_id"] == name}
        year = years[name.replace("-", "").lower()]
        dates = {datetime.strptime(r["emp_analysis_date"], "%m/%d/%Y").date() for r in sample.values()}
        if sorted(sample) != list(range(start, stop + 1)) or max(dates).year >= year:
            raise ValueError(f"Revisit published dates and sample IDs for {name}")
        print(name, "analysis", *sorted(dates), "before collection year", year)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="PP1810 Appendix B")
    parser.add_argument("appendix", type=Path, help="PR126 Appendix F zip")
    args = parser.parse_args()
    verify(args.workbook, args.appendix)
