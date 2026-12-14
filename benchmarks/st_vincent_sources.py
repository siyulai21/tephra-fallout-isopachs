"""Recover the St Vincent 2021 field tables and compare the public inversion archive.

Only the CC BY data excerpts and numerical checks enter Git. No external code runs.
A refresh is explicit and requires a caller-specified cache outside the repository.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from hashlib import sha1, sha256
import io
import json
from math import hypot
from pathlib import Path
import re
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SLUG = "soufriere-st-vincent-2021"
SRC = ROOT / "data/sources" / SLUG
AUDIT = ROOT / "data/audits" / SLUG
PIN = "3574b95773dfc0ed335daa455ebf196f02a98cf7ebf255e0bd1c6f27b5009530"
COMMIT = "3c0440a0d51e5c91cf70599e8d321bd03d3552e0"
VENT = (696856, 1474557)
TABLE = ("sample", "E_m", "N_m", "U1_cm", "U1_kg_m2", "U2_cm", "U2_kg_m2")


def csv_rows(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def json_bytes(obj):
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def manifest():
    source = SRC / "upstream.csv"
    if sha256(source.read_bytes()).hexdigest() != PIN:
        raise ValueError("Upstream edition changed")
    with source.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def upstream(cache, groups, fetch=False):
    """Use immutable input hashes even for supporting papers available at mutable URLs."""
    cache = cache.expanduser().resolve()
    if cache.is_relative_to(ROOT):
        raise ValueError("Keep the upstream cache outside the repository")
    result = {}
    for row in manifest():
        if row["group"] not in groups:
            continue
        name = row["file"]
        path = cache / name
        if not path.resolve().is_relative_to(cache):
            raise ValueError(f"Unexpected path for {name}")
        if not path.exists() and fetch:
            req = Request(row["url"], headers={"User-Agent": "tephra-fallout-isopachs/source-check"})
            with urlopen(req, timeout=90) as response:
                payload = response.read(int(row["bytes"]) + 1)
        else:
            payload = path.read_bytes()
        if len(payload) != int(row["bytes"]) or sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError(f"Upstream size or digest changed for {name}")
        if row["group"] == "inversion":
            blob = sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
            if blob != row["identifier"] or COMMIT not in row["url"]:
                raise ValueError(f"Git blob mismatch, {name}")
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(payload)
        result[name] = payload
    return result


def check_table(rows):
    if len(rows) != 79 or len({(r["E_m"], r["N_m"]) for r in rows}) != 79:
        raise ValueError("Table S1 requires 79 distinct coordinate pairs")
    for i, row in enumerate(rows, 1):
        tag = "**" if i >= 78 else "*" if 42 <= i <= 52 else ""
        if row["sample"] != f"{i}{tag}":
            raise ValueError(f"Check S1 row identifier {i}")
        for unit in ("U1", "U2"):
            cm, mass = row[f"{unit}_cm"], row[f"{unit}_kg_m2"]
            if unit == "U2" and i in (78, 79):
                if cm != "-" or mass != {78: "0.007", 79: "0.021"}[i]:
                    raise ValueError(f"Check Barbados loading at S1 row {i}")
            elif Decimal(cm) < 0 or Decimal(cm) * 15 != Decimal(mass):
                raise ValueError(f"Check dependent loading at S1 row {i}, {unit}")
    return rows


def docx(payload):
    with ZipFile(io.BytesIO(payload)) as z:
        doc = ET.fromstring(z.read("word/document.xml"))
        tables = doc.findall(".//{*}tbl")
        if [len(t.findall("{*}tr")) for t in tables] != [81, 10]:
            raise ValueError("Expected survey S1 and inversion bounds S2")
        table = [["".join(v.text or "" for v in cell.findall(".//{*}t"))
                  for cell in row.findall("{*}tc")] for row in tables[0].findall("{*}tr")]
        if table[:2] != [["U1 unit", "U2 unit"], ["Sample #", "Easting (m)", "Northing (m)"] +
                         ["Thickness (cm)", "Mass load (kg m-2)"] * 2]:
            raise ValueError("Check S1 header or source units")
        rows = [dict(zip(TABLE, values, strict=True)) for values in table[2:]]
        # The image of the NASA plume and other unrelated materials stay in the cache.
        return check_table(rows), z.read("word/media/image2.png")


def petrology(payload):
    """Extract Frey Table S1 only. Keep cells as serialized including sign and spaces."""
    with ZipFile(io.BytesIO(payload)) as z:
        strings = ["".join(v.text or "" for v in s.findall(".//{*}t"))
                   for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    values = {}
    for c in sheet.findall(".//{*}c"):
        if c.find("{*}f") is not None:
            raise ValueError("Unexpected formula in Frey S1")
        entry = c.findtext("{*}v", "")
        if entry:
            values[c.attrib["r"]] = strings[int(entry)] if c.get("t") == "s" else entry
    if [values[a] for a in ("A2", "E3", "F3", "H2")] != [
            "Sample Name", "N (˚)", "W (˚)", "Total Deposit Thickness (cm)"]:
        raise ValueError("Check coordinate and total column labels in Frey S1")
    fields = ("sample", "phase", "zone", "place", "N_deg", "W_deg_signed", "analysis", "total_cm")
    return [dict(row=i, **dict(zip(fields, (values.get(f"{c}{i}", "") for c in "ABCDEFGH"),
                                  strict=True))) for i in range(4, 19)]


def observations(path, content):
    """Read reference measurements. In particular, discard modelled values in .rei."""
    text = content.decode("utf-8-sig").strip()
    if path.endswith(".rei"):
        lines = text.splitlines()
        if lines[3].split()[:4] != ["Name", "Group", "Measured", "Modelled"]:
            raise ValueError(f"Unknown residual file layout in {path}")
        for row in lines[4:]:
            name, group, mass, *_ = row.split()
            match = re.fullmatch(r"mass_east:([\d.]+)_north:([\d.]+)", name)
            if group != "obgnme" or not match:
                raise ValueError("Unexpected PEST group or coordinates")
            yield float(match[1]), float(match[2]), Decimal(mass)
    elif path.endswith(".csv"):
        keys = ("east", "north", "obsval") if ".obs_data." in path else ("easting", "northing", "mass load")
        for r in csv.DictReader(io.StringIO(text)):
            e, n, mass = (r[k] for k in keys)
            yield float(e), float(n), Decimal(mass)
    else:
        lines = text.splitlines()
        for row in lines[int(text.startswith("Easting(m)")):]:
            x, y, height, *mass = row.split()
            if float(height) or len(mass) != int(not path.endswith("grid.txt")):
                raise ValueError(f"Unexpected reference columns in {path}")
            yield float(x), float(y), Decimal(mass[0]) if mass else None


def check_inversion(data, rows):
    """Match each location independently of row order with a uniqueness check."""
    mask = list(observations("24_locs_u1.txt", data["svg/U1/24_locs_u1.txt"]))
    if len(mask) != 24 or any(t for x, y, t in mask):
        raise ValueError("Check synthetic locations")
    sites = [(float(r["E_m"]), float(r["N_m"]), i) for i, r in enumerate(rows, 1)]
    sites.extend((x, y, -i) for i, (x, y, _) in enumerate(mask, 1))
    summary = []
    vents = {}
    for name, payload in sorted(data.items()):
        if not name.startswith("svg/"):
            continue
        path = name[4:]
        if path.endswith(("vent.xy", ".conf", "tephra2.in")):
            if path.endswith("vent.xy"):
                pos = tuple(map(int, payload.split()))
            else:
                headers = dict(re.findall(r"(?m)^VENT_(EASTING|NORTHING|ELEVATION)\s+(\d+)", payload.decode()))
                pos = tuple(int(headers[k]) for k in ("EASTING", "NORTHING", "ELEVATION"))
            if pos[:2] != VENT or (len(pos) == 3 and pos[2] != 780):
                raise ValueError(f"Recheck inversion origin in {path}")
            vents[path] = pos
            continue
        unit = "U1" if path.startswith("U1") or path.endswith("svg_p1.xyz") else "U2"
        matched = {}
        ratios = {}
        for e, n, load in observations(path, payload):
            # The printed integer pairs mix rounding and truncation. Tolerate <1 m per axis.
            near = [(i, hypot(x - e, y - n)) for x, y, i in sites
                    if abs(x - e) < 1 and abs(y - n) < 1]
            if len(near) != 1 or near[0][0] in matched:
                raise ValueError(f"Ambiguous or unmatched coordinate {e, n} in {path}")
            i, distance = near[0]
            matched[i] = distance
            if load is None:
                continue
            table_load = Decimal(rows[i - 1][f"{unit}_kg_m2"]) if i > 0 else Decimal(0)
            if table_load != load:
                ratios[i] = load / table_load
        expected = {i for i, r in enumerate(rows, 1) if Decimal(r[f"{unit}_kg_m2"]) > 0}
        alternate = path.endswith("svg_u2_data.csv")
        if "plus_24_0values" in path and alternate:
            expected -= {78, 79}
        if path.endswith("24_locs_u1.txt"):
            expected = set()
        synthetic = {i for i in matched if i < 0}
        if {i for i in matched if i > 0} != expected or synthetic not in (set(), set(range(-24, 0))):
            raise ValueError(f"Survey or synthetic membership differs in {path}")
        exceptions = dict.fromkeys(range(71, 78), Decimal("0.1")) if alternate else {}
        if ratios != exceptions:
            raise ValueError(f"Revisit departures from S1 in {path}")
        summary.append(dict(path=path, unit=unit, survey_sites=len(expected), synthetic_sites=len(synthetic),
                            max_grid_offset_m=round(max(matched.values()), 4),
                            crosscheck="position only" if path.endswith("grid.txt") else
                            "U2 load / 10 at S1 rows 71–77" if alternate else "matched positions and loads"))
    return dict(git_commit=COMMIT, vent_easting_northing_elevation_m=vents, files=summary)


def excerpts(data):
    rows, figure = docx(data["esp21.docx"])
    return {
        "constantinescu-s1.csv": csv_rows(rows),
        "constantinescu-s2.png": figure,
        "frey-s1.csv": csv_rows(petrology(data["petro-tab.xlsx"])),
        "inversion-check.json": json_bytes(check_inversion(data, rows)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--fetch", action="store_true", help="Retrieve missing public inputs after cache selection")
    p.add_argument("--papers", action="store_true", help="Also verify the pinned map, terrain and paper editions")
    p.add_argument("--write", action="store_true", help="Replace generated extracts. The default checks cached extracts.")
    args = p.parse_args()
    groups = {"source", "inversion"}
    if args.papers:
        groups |= {"map", "terrain", "paper"}
    files = excerpts(upstream(args.cache, groups, args.fetch))
    for name, payload in files.items():
        path = SRC / name
        if args.write:
            path.write_bytes(payload)
        if path.read_bytes() != payload:
            raise ValueError(f"Changed extract at {name}")
    print(f"St Vincent 2021, {len(files)} extracts verified")


if __name__ == "__main__":
    main()
