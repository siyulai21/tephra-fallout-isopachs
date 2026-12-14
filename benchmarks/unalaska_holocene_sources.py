"""Exact, offline XLSX extraction for Larsen et al. (2026), DOI 10.14509/32059.

This parser is intentionally restricted to the 12 workbooks in the named ZIP.
The archive digest is checked before attempting to read any members.
"""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/sources/unalaska-holocene"
AUDIT = ROOT / "data/audits/unalaska-holocene"
URL = "https://dggs.alaska.gov/webpubs/data/rdf2026_012_strat-empa-data-makushin-volcano.zip"
ARCHIVE = "bdb160d2c1da75c32e385664ba8150cd0c17fc8ebc980081b822a125453adf5f"
MANIFEST = "395909e7598fbf6effc60435ab6745753c58c7b1158e109a51de949c2af1249d"
WORKBOOKS = {
    "Stations": ("Stations", 164),
    "Samples": ("Samples", 528),
    "Layers": ("Layers", 2344),
    "EPMA": ("EPMA_Points", 2288),
    "EPMA-Standards": ("Standards", 638),
    "Analytical-Conditions": ("EPMA_Conditions", 17),
}
DOCUMENT = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def csv_bytes(rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n", quoting=csv.QUOTE_ALL)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def read(name, folder=SOURCE):
    with (folder / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def coordinates(address):
    """Return native 1-based Excel row and column for a plain cell reference."""
    match = re.fullmatch(r"([A-Z]+)([1-9]\d*)", address)
    require(match, f"unexpected cell reference {address}")
    col = 0
    for c in match[1]:
        col = 26 * col + ord(c) - ord("A") + 1
    return int(match[2]), col


def shared_strings(f):
    result = []
    for t in ET.fromstring(f.read("xl/sharedStrings.xml")):
        require(len(t) == 1 and t[0].tag.endswith("}t"), "non-text shared string")
        value = t[0].text or ""
        require(not re.search(r"_x[0-9a-fA-F]{4}_", value), "unhandled Excel escape")
        result.append(value)
    return result


def table(xml, strings):
    """Return nonempty records. Missing and empty cells project to empty text."""
    require(xml.find(".//{*}f") is None, "unexpected formula")
    require(xml.find(".//{*}mergeCell") is None, "merged range")
    previous = 0
    rows = []
    header = []
    for row in xml.find("{*}sheetData"):
        number = int(row.get("r"))
        require(number > previous and not row.get("hidden"), f"unexpected row {number}")
        previous = number
        values = {}
        for c in row:
            require(c.tag.endswith("}c"), "unexpected row markup")
            i, j = coordinates(c.get("r"))
            require(i == number and j not in values, f"repeated or misplaced cell {c.get('r')}")
            k = c.get("t")
            raw = c.findtext("{*}v", "")
            if k == "s":
                require(raw.isdigit() and int(raw) < len(strings), "bad string index")
                value = strings[int(raw)]
            else:
                require(k in {None, "b"}, f"unhandled value type {k}")
                require(k != "b" or raw in {"0", "1"}, "invalid Boolean")
                value = raw
            values[j] = value
        if not any(values.values()):
            continue
        if number == 1:
            header = [values.get(j, "") for j in range(1, max(values)+1)]
            require(all(header) and len(set(header + ["row"])) == len(header)+1,
                    "repeated, empty or reserved header")
            continue
        require(header and all(j <= len(header) or not x for j, x in values.items()),
                f"missing header or extra value in row {number}")
        record = {"row": str(number)}
        for j, name in enumerate(header, 1):
            record[name] = values.get(j, "")
        rows.append(record)
    require(rows, "empty sheet")
    return rows


def workbook(content, sheet):
    with ZipFile(io.BytesIO(content)) as f:
        main = ET.fromstring(f.read("xl/workbook.xml"))
        sheets = main.find("{*}sheets")
        require(len(sheets) == 1 and sheets[0].get("name") == sheet, "sheet mismatch")
        properties = main.find("{*}workbookPr")
        require(properties is None or not properties.get("date1904"), "date system changed")
        rels = ET.fromstring(f.read("xl/_rels/workbook.xml.rels"))
        targets = [x.get("Target") for x in rels if x.get("Id") == sheets[0].get(DOCUMENT+"id")]
        require(targets == ["worksheets/sheet1.xml"], "unexpected sheet relationship")
        xml = ET.fromstring(f.read("xl/worksheets/sheet1.xml"))
        records = table(xml, shared_strings(f))
        properties = ET.fromstring(f.read("docProps/core.xml"))
        modified = properties.findtext("{*}modified")
        require(modified, "missing modification time")
        return records, modified


def extract(path):
    raw = path.read_bytes()
    require(digest(raw) == ARCHIVE, "unexpected DGGS edition")
    editions, files = [], {}
    with ZipFile(io.BytesIO(raw)) as z:
        for key, (sheet, count) in WORKBOOKS.items():
            for is_dictionary in (False, True):
                tail = "-Data-Dictionary" if is_dictionary else ""
                name = f"data/rdf2026-12-Makushin-{key}{tail}.xlsx"
                label = "Sheet1" if is_dictionary else sheet
                data = z.read(name)
                original, modified = workbook(data, label)
                if not is_dictionary:
                    require(len(original) == count, f"unexpected data count in {name}")
                output = key.lower() + ("-dictionary" if is_dictionary else "") + ".csv"
                files[output] = csv_bytes(original)
                editions.append(dict(
                    file=output, member=name, member_sha256=digest(data), sheet=label,
                    xml_modified=modified, zip_timestamp="%04d-%02d-%02dT%02d:%02d:%02d" %
                    z.getinfo(name).date_time, n_records=len(original), first=original[0]["row"],
                    last=original[-1]["row"], n_fields=len(original[0])-1,
                ))
        require(sorted(x for x in z.namelist() if x.endswith(".xlsx")) ==
                sorted(x["member"] for x in editions), "unprocessed workbooks")
    files["editions.csv"] = csv_bytes(editions)
    files["extracts.sha256"] = "".join(
        f"{digest(data)}  {key}\n" for key, data in sorted(files.items())
    ).encode()
    return files


def verify(folder=SOURCE):
    data = (folder / "extracts.sha256").read_bytes()
    require(digest(data) == MANIFEST, "unexpected source manifest")
    for line in data.decode().splitlines():
        expected, filename = line.split("  ")
        require(digest((folder / filename).read_bytes()) == expected, f"changed {filename}")


def compare(files, folder=SOURCE, *, write=False):
    for key, data in files.items():
        path = folder / key
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        else:
            require(path.read_bytes() == data, f"changed {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="original DGGS ZIP for full source replay")
    parser.add_argument("--write", action="store_true", help="regenerate source extracts")
    args = parser.parse_args()
    if args.write and not args.archive:
        parser.error("--write requires --archive")
    if args.archive:
        files = extract(args.archive)
        require(digest(files["extracts.sha256"]) == MANIFEST, "unexpected derived edition")
        compare(files, write=args.write)
    verify()
    for key in WORKBOOKS:
        print(f"{len(read(key.lower()))} {key} records")


if __name__ == "__main__":
    main()
