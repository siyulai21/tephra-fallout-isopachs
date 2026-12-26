"""Literal Calbuco S3 and companion readings. Contains data supplied by UKRI.

Read only the frozen sources. Nothing in the workbooks or ZIP is executed.
The compiler and the accepted survey are comparison inputs, never promoted data.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
STUDY = Path("comparisons/wrapped-angular-covariance/calibration/calbuco-2015")
FROZEN = "479240bc6a9e87ee67720184470edac6363d5cc6"
REFERENCE = "0ef741655d4c8aaa22c4eac8b5e1ed29d64ee564"
MANIFEST = ROOT / STUDY / "sources/manifest.json"
S3 = "s3.xlsx"
MAP = "locations-grains.xlsx"
ACCEPTED = Path("data/inputs/calbuco-2015-two-pulses-observations.csv")
PRIOR = Path("data/audits/calbuco-2015/localities.csv")
PAIRS = PRIOR.with_name("near-pairs.csv")
MINGARI = Path("data/sources/calbuco-2015/calbuco2015.zip")
RT2 = MINGARI.with_name("Reckziegel-T2.csv")
EXTERNAL = {
    S3: "d106d94b7f884633eb30db05f94d8c81fbab525d344196f167e54987da4d079b",
    MAP: "a5e7b36092b52015578ca42f85199eb16a490c891ded03b1760f0821399ed1bc",
}
PIN = {
    MINGARI: "9b271e1a114167fca6e41bac14cc088b1783913b7a22f13e092041399bc619ac",
    PRIOR: "02588cf17f91df77302fe0b698dadf2bb6ab4c519defe9e8f8aa561d4a75faef",
    ACCEPTED: "2ff3db38a8990ee30e47d4ffaf07261c30d164395f04deae9857fc4d2f75217b",
    PAIRS: "24a2c43127966614bdcbe653f6f62bbe0445c71adfd6b441e41691a391d618af",
    RT2: "7c7133001ea8ad87f611ea54b352ef87afe84654ff8113c587c50a175a1100d1",
}
POST_DATA = "calbuco2015-master/POST_DATA/"
MEMBERS = {
    "grl54177.csv": "2feaaf88ec66a1213a53296e337691ac2a14b38564cc9b63f663c17ccf3fac73",
    "reckziegel.csv": "d43578477e2b4becb3f71f557352fa384bd4bc372f0a84e8f8c6914566ad0cfd",
    "deposit.csv": "9efd31db9131bd8421067c1970511ac39c7063b3fe3c1d0e16cb8d52c693af59",
    "clustering.py": "ca7a8e655763488d2087ab9b6b8cd48891dd9b328d0b5aab4b8fdf4d6f6c4897",
}
SS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
RID = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
S3_SHEET = "Van Eaton et al. Table S3"
MAP_SHEET = "CalbucoMapLocs"
GRAIN_SHEET = "CalbucoMapDistalGS"
Row = dict[str, str]


def require(test, label):
    if not test:
        raise ValueError(label)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def catalogue() -> None:
    info = json.loads(MANIFEST.read_bytes())
    require(info["accession"] == "114389" and
            info["acknowledgement"] == "Contains data supplied by UKRI." and
            {x["file"]: x["sha256"] for x in info["files"]} == EXTERNAL, "BGS identity")


def pinned(root: Path, name: Path) -> bytes:
    # PIN records the historical checkout. The replay copy must have exactly the same bytes.
    path = root / name
    if name == ACCEPTED and not path.exists():
        path = root / "data/replay" / name.name
    data = path.read_bytes()
    require(digest(data) == PIN[name], f"Different input {name}, need revision {FROZEN}")
    return data


def index(rows: list[Row], key: str) -> dict[str, Row]:
    out = {row[key].strip(): row for row in rows}
    require("" not in out and len(out) == len(rows), f"Blank or repeated {key}")
    return out


def dms(text: str, cached: str):
    """Check ten EJ- DMS formulas by parsing their numbers, ignoring every other formula."""
    match = re.fullmatch(r"-\((\d+)\+(\d+)/60(?:\+(\d+(?:\.\d+)?)/60/60)?\)", text)
    require(match, "Unexpected DMS")
    degrees, minutes, seconds = (Decimal(x or "0") for x in match.groups())
    # Talca gives 25 minutes 60 seconds. Carry seconds rather than discarding them.
    require(0 <= minutes < 60 and 0 <= seconds <= 60, "DMS domain")
    value = -(degrees + minutes / 60 + seconds / 3600)
    require(abs(value - Decimal(cached)) < Decimal("1e-12"), "DMS cache mismatch")


def sheets(data: bytes, wanted: dict[str, tuple[int, str]]) -> dict[str, list[Row]]:
    """Read exact XML strings and numeric lexemes. Audit all data rows, including blanks."""
    parsed = {}
    with ZipFile(io.BytesIO(data)) as z:
        strings = ["".join(node.text or "" for node in item.iter(SS + "t"))
                   for item in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        links = {rel.get("Id"): rel.get("Target")
                 for rel in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
        info = ET.fromstring(z.read("xl/workbook.xml")).find(SS + "sheets")
        require([sheet.get("name") for sheet in info] == list(wanted), "Sheet roster")
        for sheet in info:
            name = sheet.get("name")
            length, cols = wanted[name]
            body = ET.fromstring(z.read("xl/" + links[sheet.get(RID)])).find(SS + "sheetData")
            rows = []
            for j, row in enumerate(body, 1):
                require(row.get("r") == str(j) and not row.get("hidden"), "Row roster")
                values = {}
                for cell in row:
                    match = re.fullmatch(r"([A-Z]+)" + str(j), cell.get("r"))
                    require(match, "Cell address")
                    col = match.group(1)
                    if col not in cols or len(col) != 1:
                        continue
                    require(col not in values and cell.get("t") in ("s", None), "Cell coding")
                    value = cell.findtext(SS + "v", "")
                    values[col] = strings[int(value)] if cell.get("t") == "s" else value
                    formula = cell.find(SS + "f")
                    calculated = name == MAP_SHEET and j >= 144 and col in "BC"
                    require((formula is not None) == calculated, "Formula outside DMS")
                    if calculated:
                        dms(formula.text, values[col])
                rows.append({"row": str(j), **{c: values.get(c, "") for c in cols}})
            require(len(rows) == length, "Row count")
            parsed[name] = rows
    return parsed


def workbooks(directory: Path) -> tuple[list[Row], list[Row], list[Row]]:
    """Read approved external files and match both identities before XML parsing."""
    data = {name: (directory / name).read_bytes() for name in EXTERNAL}
    require({name: digest(b) for name, b in data.items()} == EXTERNAL, "Different BGS inputs")
    source = sheets(data[S3], {S3_SHEET: (166, "ABCDE")})[S3_SHEET]
    other = sheets(data[MAP], {MAP_SHEET: (148, "ABCDEFGHIJM"),
                                       GRAIN_SHEET: (62, "ABCDEFGHK")})
    locs, grains = other[MAP_SHEET], other[GRAIN_SHEET]
    require([source[2][k] for k in "ABCDE"] ==
            ["Locality", "Latitude", "Longitude", "Thickness (cm)", "Measurement date"],
            "S3 headings")
    require([locs[0][k] for k in "DEF"] == ["orig. total th (mm)", "pres. total th (mm)",
                                            "preserved total th (mm)"], "Location units")
    require([grains[0][k] for k in "DEF"] ==
            ["original total ash thickness (mm)", "preserved total thickness (mm)",
             "preserved total thickness (mm)"], "Grain-sheet units")
    for rows in (source[3:], locs[1:], grains[1:]):
        index(rows, "A")
    locations = index(locs[1:], "A")
    for grain in grains[1:]:
        loc = locations[grain["A"].strip()]
        require(all(loc[a] == grain[b] for a, b in zip("ABCDEFIJM", "ABCDEFGHK")),
                "A grain-sheet row has distinct station, location, thickness or remarks")
    return source[3:], locs[1:], grains[1:]


def csv_rows(data: bytes) -> list[Row]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8"), newline=""))
    require(len(set(reader.fieldnames)) == len(reader.fieldnames) and
            "row" not in reader.fieldnames, "CSV headings")
    result = []
    for j, row in enumerate(reader, 2):
        require(None not in row and None not in row.values(), "Malformed CSV")
        result.append({"row": str(j), **row})
    return result


@dataclass(frozen=True)
class Legacy:
    feed: list[Row]
    reck: list[Row]
    deposit: list[Row]
    localities: list[Row]
    accepted: list[Row]
    close: list[Row]
    table2: list[Row]


def previous(root: Path = ROOT) -> Legacy:
    with ZipFile(io.BytesIO(pinned(root, MINGARI))) as z:
        members = {p: z.read(POST_DATA + p) for p in MEMBERS}
    require({p: digest(data) for p, data in members.items()} == MEMBERS, "Zenodo members")
    feed, reck, dep = (csv_rows(members[p]) for p in
                       ("grl54177.csv", "reckziegel.csv", "deposit.csv"))
    local, accepted, close, rt2 = (csv_rows(pinned(root, p)) for p in (PRIOR, ACCEPTED, PAIRS, RT2))
    require([len(x) for x in (feed, reck, dep, local, accepted, rt2)] ==
            [163, 45, 208, 335, 205, 24], "Legacy roster")
    # deposit.csv omits IDs. Check the complete sequence against both feeds.
    for j, (a, b) in enumerate(zip(feed + reck, dep)):
        require(b["dataset"] == ("assimila" if j < len(feed) else "valida") and
                all(Decimal(a[k]) == Decimal(b[k]) for k in ("latitude", "longitude")),
                "Deposit position or source")
        mean = (Decimal(a["thickness_min"]) + Decimal(a["thickness_max"])) / 2
        require(abs(mean - Decimal(b["thickness"])) < Decimal("1e-12"), "Deposit midpoint")
    return Legacy(feed, reck, dep, local, accepted, close, rt2)
