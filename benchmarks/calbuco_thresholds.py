"""Reconcile Calbuco thickness qualifiers without installing a spreadsheet library.

Contains data supplied by UKRI. The other source is the Mingari et al. archive,
doi:10.5281/zenodo.7259531. Run from the historical edition in the study plan.
"""

import argparse
from csv import DictReader
import json
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, StringIO
from math import cos, hypot, radians
from pathlib import Path
import re
from xml.etree.ElementTree import fromstring
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
STUDY = Path("comparisons/wrapped-angular-covariance/calibration/calbuco-2015")
MANIFEST = STUDY / "sources/manifest.json"
MINGARI = Path("data/sources/calbuco-2015/calbuco2015.zip")
ACCEPTED = Path("data/replay/calbuco-2015-two-pulses-observations.csv")
DIGESTS = {
    MANIFEST: "4fa2bc8d2939ad2abf154701995f0df0eb26adc3a41abf920d96c354f225b538",
    MINGARI: "9b271e1a114167fca6e41bac14cc088b1783913b7a22f13e092041399bc619ac",
    ACCEPTED: "2ff3db38a8990ee30e47d4ffaf07261c30d164395f04deae9857fc4d2f75217b",
}
OMITTED = {"CAL026", "Cz.18", "CAL002", "Chile_n.a.10", "Chile_n.a.11", "LB230415-1", "Chile_n.a.14"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source(root, path):
    data = (root / path).read_bytes()
    require(sha256(data).hexdigest() == DIGESTS[path], f"Expected the frozen version of {path}")
    return data


def sections(raw):
    """Read the one known, authenticated OOXML worksheet and its shared strings."""
    with ZipFile(BytesIO(raw)) as f:
        values = ["".join(item.itertext()) for item in fromstring(f.read("xl/sharedStrings.xml"))]
        sheet = fromstring(f.read("xl/worksheets/sheet1.xml"))
    cells = {}
    for c in sheet.iterfind(".//{*}c"):
        value = c.findtext("{*}v")
        if not value:
            continue
        cells[c.get("r")] = values[int(value)] if c.get("t") == "s" else value
    require(cells["D3"] == "Thickness (cm)" and cells["A3"] == "Locality", "Wrong S3 columns")
    require({k for k in cells if k.startswith("D")} == {f"D{i}" for i in range(3, 167)}, "Wrong S3 shape")
    return [tuple(cells[f"{a}{i}"].strip() for a in "ABCD") for i in range(4, 167)]


def thickness(text):
    """A leading sign and a pair of endpoints must both survive parsing."""
    m = re.fullmatch(r"([<>]?)([0-9]+(?:\.[0-9]+)?)(?:-([0-9]+(?:\.[0-9]+)?))?", text)
    require(m is not None, "Unrecognized thickness " + text)
    sign, low, high = m.groups()
    a = Decimal(low)
    b = Decimal(high) if high is not None else a
    require(a >= 0 and (high is None or a < b) and (not sign or a > 0), "Invalid range " + text)
    return sign, a, b


def distance(lat, lon, record):
    # Local tangent-plane approximation for screening the nearest coordinate.
    east = (float(lon) - float(record["longitude"])) * cos(radians(float(lat)))
    return 111190 * hypot(east, float(lat) - float(record["latitude"]))


# Only discrepancies. Keep the observations in the source workbook external.
EXCEPTIONS = {
    11: ("Cz.9", ">"),
    19: ("Cz.17", "<"),
    20: ("Cz.18", "<"),
    21: ("Cz.19", "<"),
    22: ("Cz.n.a.1", "<"),
    23: ("Cz.n.a.2", ">"),
    27: ("CAL002", "<"),
    32: ("CAL022", "<"),
    38: ("CAL028", ">"),
    39: ("CAL029", ">"),
    40: ("CAL030", ">"),
    48: ("CAL039", ">"),
    53: ("CAL044", ">"),
    61: ("CAL052", ""),
}


def reconcile(rows, feed, accepted):
    index = {r["EvidenceID"][2:]: r for r in accepted if r["EvidenceID"].startswith("V-")}
    labels = {r["label"] for r in feed}
    require(len(feed) == len(labels) == 163, "Expected 163 distinct labels")
    require(set(index) == labels - OMITTED and len(accepted) == 205, "Different field edition")
    if rows is not None:
        require(len(rows) == len(feed), "Unexpected station count")
    checks = []
    for i, line in enumerate(feed, 4):
        name = line["label"]
        low, high = map(Decimal, (line["thickness_min"], line["thickness_max"]))
        lo, hi = low, high
        sign = ""
        value = None
        mismatch = False
        here = other = None
        if i in EXCEPTIONS:
            label, sign = EXCEPTIONS[i]
            require(label == name, "Discrepancy locator " + name)
            mismatch = name == "CAL052"
            if mismatch:
                require((low, high) == (Decimal("0.1"), Decimal("0.2")), name)
                hi = low
            value = sign + format(lo.normalize(), "f")
            if lo != hi:
                value += "-" + format(hi.normalize(), "f")
        if rows is not None:
            source_name, lat, lon, observed = rows[i - 4]
            require(source_name == name, f"S3 / feed label mismatch at {i}")
            here = distance(lat, lon, line)
            other = min(distance(lat, lon, f) for f in feed if f["label"] != name)
            require(here < 1 and other > 15, f"Ambiguous coordinate for {name}")
            require(thickness(observed) == (sign, lo, hi), "S3 disagrees with discrepancy audit at " + name)
        kind = "omitted"
        if name in index:
            row = index[name]
            require(
                (Decimal(row["Lat"]), Decimal(row["Lon"]))
                == (Decimal(line["latitude"]), Decimal(line["longitude"])),
                name,
            )
            kind = row["Kind"]
            if low == high:
                require(kind == "measurement" and Decimal(row["Thickness"]) == low, name)
            else:
                require(
                    kind == "interval"
                    and (Decimal(row["Lower_cm"]), Decimal(row["Upper_cm"])) == (low, high),
                    name,
                )
        checks.append(
            dict(
                row=i,
                site=name,
                value=value,
                kind=kind,
                sign=sign,
                range=lo != hi,
                mismatch=mismatch,
                distance=here,
                next=other,
            )
        )
    return checks


def check(root=ROOT, *, workbooks=None):
    with ZipFile(BytesIO(source(root, MINGARI))) as z:
        data = z.read("calbuco2015-master/POST_DATA/grl54177.csv")
    feed = list(DictReader(StringIO(data.decode("utf-8-sig"))))
    accepted = list(DictReader(StringIO(source(root, ACCEPTED).decode("utf-8-sig"))))
    catalog = json.loads(source(root, MANIFEST))
    rows = None
    if workbooks is not None:
        (entry,) = (f for f in catalog["files"] if f["file"] == "s3.xlsx")
        raw = (workbooks / "s3.xlsx").read_bytes()
        require(
            len(raw) == entry["bytes"] and sha256(raw).hexdigest() == entry["sha256"],
            "Different Table S3 bytes",
        )
        rows = sections(raw)
    return reconcile(rows, feed, accepted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbooks", type=Path, help="External directory containing the authorized s3.xlsx")
    args = parser.parse_args()
    rows = check(workbooks=args.workbooks)
    print("163 stations · Mingari feed and historical input")
    if args.workbooks is None:
        print(
            "Archived discrepancies only. No workbook read. Use --workbooks DIR for a fresh source comparison."
        )
    else:
        print(
            f"Table S3 · approximate position check in m · maximum offset {max(x['distance'] for x in rows):.2f}, nearest other {min(x['next'] for x in rows):.2f}"
        )
    print("Row  Locality    S3 cm     Legacy use")
    for r in rows:
        if r["sign"] or r["mismatch"]:
            note = "  feed range 0.1–0.2" if r["mismatch"] else ""
            print(f"{r['row']:>3}  {r['site']:<11} {r['value']:<9} {r['kind']}{note}")
    print("Keep the three signed ranges ambiguous. This check does not select a replacement observation.")


if __name__ == "__main__":
    main()
