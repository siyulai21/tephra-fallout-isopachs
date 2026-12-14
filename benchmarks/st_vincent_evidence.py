"""Compare St Vincent stratigraphic columns and overlapping samples without duplicating them."""
from __future__ import annotations

import argparse
import csv
from math import dist
from decimal import Decimal
from pathlib import Path
from statistics import median
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import io

from pyproj import Geod

from benchmarks.st_vincent_crater import LL, XY
from benchmarks.st_vincent_panels import read, survey
from benchmarks.st_vincent_sources import AUDIT, VENT, csv_rows, json_bytes, upstream

GEOD = Geod(ellps="WGS84")


# Preserve the projection recorded for the registered survey edition.
# A last-bit PROJ difference should never change the receipt or the masks.
def registered_origin(vent):
    origin = (-61.1825065148869, 13.33187371018423)
    if not (dist(XY.transform(*origin), vent) <= 1e-6 and
            GEOD.inv(*origin, *LL.transform(*vent))[2] <= 1e-6):
        raise ValueError("Registered St Vincent origin and projected coordinates disagree")
    return origin


ORIGIN = registered_origin(VENT)
PAIRS = {43: 36, 44: 37, 46: 40, 47: 41}


def audit(name):
    with (AUDIT / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def positions(table):
    return [LL.transform(int(r["E_m"]), int(r["N_m"])) for r in table]


def near(table):
    """Inventory all pairs within 250 m, including pairs with different sampling roles."""
    xy = positions(table)
    out = []
    for i, (a, x) in enumerate(zip(table, xy)):
        for j, (b, y) in enumerate(zip(table[:i], xy)):
            d = GEOD.inv(*x, *y)[2]
            if d > 250:
                continue
            collapse = PAIRS.get(i + 1) == j + 1
            out.append(dict(first=b["sample"], second=a["sample"], distance_m=f"{d:.1f}",
                            first_U1_cm=b["U1_cm"], second_U1_cm=a["U1_cm"],
                            first_U2_cm=b["U2_cm"], second_U2_cm=a["U2_cm"],
                            handling="possible repeat, retain first" if collapse else "distinct candidates"))
    return out


def marks_by_id():
    result = {}
    for r in read("cole-figure10.csv"):
        if r["mark"] in result:
            raise ValueError("Repeated figure mark")
        result[r["mark"]] = r
    return result


def sections(table):
    """Axis picks in source pixels. Nominal vertical scale for a schematic comparison only."""
    marks = marks_by_id()
    rows = []
    for r in read("cole-sections.csv"):
        k = int(r["possible_S1"])
        source = table[k - 1]
        px_to_mm = 50 / (int(r["scale_zero"]) - int(r["scale_top"]))

        def span(a, b):
            return "" if not r[b] else f"{(float(r[a]) - float(r[b])) * px_to_mm:.1f}"

        def fig(panel):
            return marks[f"C10{panel}-S{k:02d}"]["reread_mm"]

        rows.append(dict(
            section=r["section"], locality=r["location"], possible_S1=k, other_S1=r["other_S1"],
            mm_per_px=f"{px_to_mm:.4f}", U1_drawn_mm=span("base", "U1_top"),
            U2_drawn_mm=span("U2_base", "U2_top"), top_mm=span("base", "top"),
            outer_top_mm=span("base", "outer_top"),
            S1_U1_cm=source["U1_cm"], S1_U2_cm=source["U2_cm"],
            fig10a_mm=fig("a"), fig10b_mm=fig("b"), fig10e_mm=fig("e"), comment=r["comment"]))
    return rows


def other_surveys(table):
    """Keep literal fields with independent record IDs. Distance alone never joins thicknesses."""
    xy = positions(table)
    rows = []
    mapping = {
        "Rabacca river mouth": "Partial sequence through 10 April. No stated bed depth.",
        "Barrouallie": "Two subsamples from a single 1 cm wall-top deposit. No separate U1 depth.",
        "Troumaca": "Conflicting descriptions of a wall-top 3.5 cm deposit or lower part.",
        "Richmond Vale Academy": "Compare S1-3. Repeated unit depths pertain to subsamples of the same unit.",
        "Ratho Mill": "Timed samples. Compare unnumbered Calliaqua mark. No depth.",
        "Northern house": "Compare S1-78. Separate point and inventory unverified.",
        "Worthing": "Compare S1-79. 12 April postdates U2. No alias established.",
        "Summit Crater": "Dome material, excluded.",
        "Jacob's Well": "A common 70 cm total across subsamples. Includes U1 near S1-70 with printed U1 zero.",
        "Sandy Bay School": "A common 14 cm total across phases. Compare S1-15.",
        "Old Sandy Bay": "10 cm total at U2 sampling site. Compare S1-11.",
        "Rabacca": "U5 subsamples. Total marked N/A.",
    }
    for work, records in (("Horwell Table 1", read("horwell-table1.csv")),
                          ("Frey S1", read("frey-s1.csv"))):
        for r in records:
            x = float(r["W_deg_signed"]), float(r["N_deg"])
            neighbours = sorted((GEOD.inv(*x, *y)[2], i) for i, y in enumerate(xy, 1))
            d, k = neighbours[0]
            site = r.get("location", r.get("place"))
            e, n = XY.transform(*x)
            rows.append(dict(
                work=work, id=r.get("row", r["sample"]), sample=r["sample"], site=site,
                phase=r.get("phase", r.get("unit")), collected=r.get("collected", ""),
                longitude=r["W_deg_signed"].strip(), latitude=r["N_deg"], E_m=f"{e:.1f}", N_m=f"{n:.1f}",
                nearest_S1=k, separation_m=f"{d:.1f}", next_S1=neighbours[1][1],
                next_m=f"{neighbours[1][0]:.1f}", U1_nearest_cm=table[k-1]["U1_cm"],
                U2_nearest_cm=table[k-1]["U2_cm"], reported_unit_mm=r.get("unit_total_mm", ""),
                reported_total_cm=r.get("total_cm", ""), handling=mapping[site]))
    return rows


def map_disputes(table):
    """List all literal single-site numerical disagreements, including weak assignments."""
    out = []
    for r in read("cole-figure10.csv"):
        panel, code = r["mark"].split("-")
        if panel not in ("C10a", "C10b") or not code.startswith("S"):
            continue
        token = r["reread_mm"].rstrip("?")
        if not token:
            continue
        if token == "-":
            continue
        val = Decimal(token)
        k = int(r["possible_S1"])
        unit = "U1" if panel == "C10a" else "U2"
        cm = table[k - 1][unit + "_cm"]
        if val == Decimal(cm) * 10:
            continue
        out.append(dict(mark=r["mark"], sample=table[k - 1]["sample"], unit=unit, S1_cm=cm,
                        first_mm=r["initial_mm"], reread_mm=r["reread_mm"], status=r["status"],
                        map_cm=val / 10, issue=r["qualification"]))
    return out


def density_sheet(payload):
    """Read Cole's cached numerical summary. Clast data cannot calibrate bulk beds."""
    with ZipFile(io.BytesIO(payload)) as z:
        sheets = ET.fromstring(z.read("xl/workbook.xml")).findall(".//{*}sheet")
        if len(sheets) != 3 or sheets[-1].attrib["name"].strip().lower() != "bulk density summary":
            raise ValueError("Check Cole sheet identity")
        s = ET.fromstring(z.read("xl/worksheets/sheet3.xml"))
    cells = {c.attrib["r"]: c for c in s.findall(".//{*}c")}
    data = {}
    for unit, col, summary, end in zip(("U1", "U2", "U3", "U5"), "BCDE", "JKLM",
                                       (38, 38, 73, 138), strict=True):
        values = []
        for index in range(3, end + 1):
            c = cells.get(f"{col}{index}")
            if c is None or c.get("t", "n") != "n":
                continue
            v = c.findtext("{*}v")
            if v and float(v) > 0:
                values.append(float(v))
        for i, (function, expected) in enumerate(zip(("AVERAGE", "MEDIAN", "MIN", "MAX"),
                (sum(values) / len(values), median(values), min(values), max(values)), strict=True)):
            cell = cells[f"{col}{end + 1 + i}"]
            if (cell.findtext("{*}f") != f"{function}({col}3:{col}{end})"
                    or abs(float(cell.findtext("{*}v")) - expected) > 1e-8
                    or abs(float(cells[f"{summary}{2+i}"].findtext("{*}v")) - expected) > 1e-8):
                raise ValueError(f"Check {unit} clast summary {function}")
        data[unit] = dict(range=f"{col}3:{col}{end}", n=len(values),
                          mean=round(sum(values) / len(values), 6), median=round(median(values), 6),
                          minimum=round(min(values), 6), maximum=round(max(values), 6))
    return dict(source="Cole, clast density supplement, bulk density summary, sheet 3",
                quantity="Clast bulk density (g/cm³), not loose-bed bulk density", summary=data)


def build():
    table = survey()
    pairs = near(table)
    if sum(r["handling"].startswith("possible repeat") for r in pairs) != len(PAIRS):
        raise ValueError("A possible duplicate is no longer a near neighbour")
    return {"near-pairs.csv": csv_rows(pairs),
            "section-comparison.csv": csv_rows(sections(table)),
            "survey-overlap.csv": csv_rows(other_surveys(table)),
            "map-disputes.csv": csv_rows(map_disputes(table))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="Check the supplementary clast data and field papers")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    files = build()
    if args.cache:
        files["clast-density.json"] = json_bytes(density_sheet(upstream(args.cache, {"paper"})["seq21.xlsx"]))
    for name, payload in files.items():
        if args.write:
            (AUDIT / name).write_bytes(payload)
        if (AUDIT / name).read_bytes() != payload:
            raise ValueError(f"Check field evidence in {name}")
    print("Verified St Vincent comparisons")


if __name__ == "__main__":
    main()
