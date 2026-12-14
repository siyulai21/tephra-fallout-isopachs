"""Compare published total-deposit contour areas and matched raster exceedance areas.

The seven pairs come from Bonadonna et al. (2022), Zenodo 7241538. All
component-only and modeled volumes are outside the observations. The original
workbook is optional. Its two relevant XML parts travel with this audit.
"""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from benchmarks.tajogaite_sources import ROOT, check, extracts
from src.empirical_isopach.visualization.deposit_integrals import within_cells


URL = "https://zenodo.org/api/records/7241538/files/Bonadonna-etal-2022-DATA.xlsx/content"
ORIGINAL = "9626834912fdebc5c51111dce8179ae4581f62475589b89973619b4409a2ea8f"
SOURCE = ROOT / "data/audits/tajogaite-2021/figures/bonadonna-thinning.zip"
PIN = "b07840e1b014211dae58d9363808042e062b050d1896183daec53bf165c3836c"
PARTS = ["xl/sharedStrings.xml", "xl/worksheets/sheet3.xml"]
LEVELS = (1, 5, 10, 20, 50, 100, 200)  # cm


def verify_original(path):
    """Reject a changed source even if the extracted rows happen to agree."""
    with ZipFile(check(path, ORIGINAL)) as book:
        sheets = ET.fromstring(book.read("xl/workbook.xml")).findall(".//{*}sheet")
        if sheets[2].attrib["name"] != "Deposit thinning":
            raise ValueError("Check workbook sheet names")
    if extracts(path.parent, path.name, PARTS) != SOURCE.read_bytes():
        raise ValueError("The source extract differs from the specified workbook")


def published():
    with ZipFile(check(SOURCE, PIN)) as book:
        texts = ["".join(x.itertext()).strip() for x in ET.fromstring(book.read(PARTS[0]))]
        sheet = ET.fromstring(book.read(PARTS[1]))
    cells = {}
    for item in sheet.findall(".//{*}c"):
        value = item.findtext("{*}v")
        cells[item.attrib["r"]] = texts[int(value)] if item.get("t") == "s" else value
    if [cells[k] for k in ("A1", "A2", "B2")] != ["TOTAL DEPOSIT", "Sqrt(A) (km)", "Thickness (cm)"]:
        raise ValueError("Check contour units")
    pairs = [(int(cells["B"+str(i)]), float(cells["A"+str(i)])) for i in range(9, 2, -1)]
    if tuple(x[0] for x in pairs) != LEVELS or not np.all(np.diff([x[1] for x in pairs]) < 0):
        raise ValueError("Check the total-deposit levels")
    return pairs


def areas(values, weights):
    """Ground area above each contour in km². Include equality at the threshold."""
    bins = np.searchsorted(LEVELS, values, side="right")
    grouped = np.bincount(bins, weights, minlength=len(LEVELS)+1)
    return grouped[::-1].cumsum()[::-1][1:] * 4e-6


def compare(field, dense, common):
    """Keep common ground coverage, whole Earth and author outlines separate."""
    total = within_cells(field, LEVELS)[1]
    inner = within_cells(dense, LEVELS)[1]
    rows = []
    for i, (level, root) in enumerate(published()):
        row = dict(level_cm=level, workbook_row=9-i, sqrt_area_km=root,
                   published_km2=round(root**2, 6), median_km2=round(float(total[i]), 6),
                   refinement_local_km2=round(float(inner[i]), 6))
        for k in ("idw", "median", "refinement"):
            row["common_"+k+"_km2"] = round(float(common[k][i]), 6)
        rows.append(row)
    return rows


def verify(rows):
    if len(rows) != len(LEVELS):
        raise ValueError("Incomplete contour comparison")
    for i, (level, root) in enumerate(published()):
        row = rows[i]
        if (row["level_cm"] != level or row["workbook_row"] != 9-i or
                row["sqrt_area_km"] != root or row["published_km2"] != round(root**2, 6)):
            raise ValueError("Published contour differs from archived workbook")
        if (row["common_median_km2"] > row["median_km2"] + .001
                or row["common_refinement_km2"] > row["refinement_local_km2"] + .001):
            raise ValueError("The island subtotal exceeds the mapped area")
    for k in rows[0]:
        if k.endswith("_km2"):
            a = np.array([r[k] for r in rows])
            if not (np.isfinite(a).all() and a[-1] >= 0 and (np.diff(a) <= 0).all()):
                raise ValueError("Inconsistent cumulative area")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, help="Optional local copy of " + URL)
    args = parser.parse_args()
    if args.workbook:
        verify_original(args.workbook)
    for height, value in published():
        print(f"{height:>3} cm   {value**2:.6f} km²")
