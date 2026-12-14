"""Audit loose ash specimens and density units without creating field depths.

Use --cache outside the repository for byte-level workbook and PDF replay.
The released links and arithmetic can be checked without upstream files.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date, timedelta
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import subprocess
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from pyproj import Geod

from benchmarks.st_vincent_sources import AUDIT, ROOT, json_bytes


DEST = AUDIT / "specimens"
LP = ROOT / "data/audits/tajogaite-2021"
ICE = ROOT / "data/audits/grimsvotn-2011/dugmore-census.csv"
GEOD = Geod(ellps="WGS84")
SOURCES = "57864507ab57d0730c0ec6d006832ce47d60045d79b6c123c105a11d87ce33ac"
OBSERVATIONS = "6be877d44541aa7283602919e089f73f26ed8910e4f0a88d0b0edff233b75827"
CHECKS = "4f904fc55566b7943ebfaebfbce1514a12b144a434904edabe703175649d6c1b"
# (elemental atomic weight, cations, oxygen) in Elliott et al. SI Table S4 order.
OXIDES = {
    "Si": (28.085, 1, 2), "Al": (26.982, 2, 3), "K": (39.098, 2, 1), "Ca": (40.078, 1, 1),
    "Ti": (47.867, 1, 2), "Mn": (54.938, 1, 1), "Fe": (55.845, 1, 1), "Na": (22.990, 2, 1),
    "Mg": (24.305, 1, 1), "P": (30.974, 2, 5), "Cr": (51.996, 2, 3), "Ni": (58.693, 1, 1),
    "S": (32.06, 1, 2)}
O = 15.999
BEDS = (LP / "localities.csv", LP / "las-manchas/section.csv", AUDIT / "barbados-coast.csv", ICE)
MANUAL = {"sources.csv": SOURCES, "observations.csv": OBSERVATIONS}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def inputs():
    for name, expected in MANUAL.items():
        if sha256((DEST / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Review original transcription of {name}")
    table, rows = (read(DEST / name) for name in MANUAL)
    known = {r["id"] for r in table}
    if (len(known) != len(table) or len({r["id"] for r in rows}) != len(rows) or
            any(set(r["source"].split("|"))-known for r in rows)):
        raise ValueError("Duplicate or missing source identity")
    return table, rows


def angle(field):
    parts = field.split()
    if len(parts) == 1 and 0 <= float(parts[0]) < 180:
        return float(field)
    if len(parts) == 2 and 0 <= int(parts[0]) < 180 and 0 <= float(parts[1]) < 60:
        return int(parts[0]) + float(parts[1])/60
    raise ValueError("Invalid angle")


def coordinates(rows):
    if any(bool(r["west"]) != bool(r["north"]) for r in rows):
        raise ValueError("Incomplete position")
    return {r["id"]: (-angle(r["west"]), angle(r["north"])) for r in rows if r["west"]}


def metres(p, q):
    return GEOD.inv(*p, *q)[2]


def nearest(p, positions):
    d, key = min((metres(p, xy), k) for k, xy in positions.items())
    return dict(id=key, m=round(d, 2))


def tape(controls=None):
    """Photographic tape coordinate. Neither units nor depositional contacts are calibrated."""
    if controls is None:
        controls = [(0, 272), (7, 174), (10, 113), (11, 94), (12, 71), (13, 45), (14, 19)]
    z, y = np.asarray(controls).T
    m = np.column_stack([np.ones(len(y)), z, -z*y])
    estimates = []
    for j in range(-1, len(controls)):
        keep = np.arange(len(y)) != j
        (a, b, c), _, rank, _ = np.linalg.lstsq(m[keep], y[keep], rcond=None)
        if rank != 3 or b-a*c >= 0 or np.min(1+c*z) <= 0:
            raise ValueError("Review tape calibration")
        estimated_y = (a+b*z)/(1+c*z)
        at = lambda yp: round(float((a-yp)/(c*yp-b)), 3)
        estimates.append(dict(drop_mark=controls[j][0] if j >= 0 else None, at_y64=at(64), at_y68=at(68),
                              max_abs_kept_px=round(float(max(abs(estimated_y[keep]-y[keep]))), 2),
                              hook_y=round(float(a), 2)))
    return dict(division_y_px=controls, estimates=estimates)


def links(rows):
    points = coordinates(rows)
    archive = {r["id"]: (float(r["longitude"]), float(r["latitude"]))
               for r in read(BEDS[0]) if r["longitude"] and r["latitude"]}
    fitted = {r["id"]: archive[r["id"]] for r in read(BEDS[0]) if r["accepted_id"] == r["id"]}
    if len(fitted) != 282:
        raise ValueError("Expected the 282 unique fitted sites")
    lm, = read(BEDS[1])
    reference = (float(lm["Vent Lon"]), float(lm["Vent Lat"]))
    key_sites = {k: archive[k] for k in ("LP2", "LP9", "LP61", "LP66", "T2", "R13")}
    key_sites["LM"] = float(lm["Lon"]), float(lm["Lat"])
    bb = {r["sample"]: (float(r["longitude"]), float(r["latitude"])) for r in read(BEDS[2])}
    distance = lambda origin, targets: {k: round(metres(origin, v), 2) for k, v in targets.items()}
    st = {k: distance(points[k], bb) for k in ("Filter25", "Historical", "RPB")}
    lp = {}
    for k in ("CV-East", "CV-West", "CV-South", "H15", "H9"):
        p = points[k]
        lp[k] = dict(archive=nearest(p, archive), fitted=nearest(p, fitted),
                     distances_m=distance(p, {**key_sites, "vent": reference, "table_FG": (-17.895, 28.6603)}))
    records = Counter((r["event"], r["source"]) for r in read(ICE))
    if (records["Ey2010", "S2"], records["Ey2010", "S4"]) != (5, 16):
        raise ValueError("Changed Iceland census")
    return dict(inputs={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest() for p in BEDS},
                source_longitude_latitude={k: [round(x, 9) for x in xy] for k, xy in points.items()},
                barbados_m=st, printed_to_historical_m=round(metres(points["Filter25"], points["Historical"]), 2),
                historical_to_RPB_m=round(metres(points["Historical"], points["RPB"]), 2),
                west_to_H15_m=round(metres(points["CV-West"], points["H15"]), 2),
                located_LP_archive=len(archive), fitted_LP=len(fitted), palma=lp, exposure_only=tape())


def oxide_mass(element, by_mass):
    """Relative mass per atom or per unit mass of the element in the specified oxide."""
    weight, cations, oxygens = OXIDES[element]
    mass = weight + oxygens*O/cations
    return mass/weight if by_mass else mass


def conversion(means, by_mass):
    """Oxide-basis calculation plus a deliberately conservative ±0.05 rounding envelope."""
    weights = {k: oxide_mass(k, by_mass) for k in OXIDES}
    if any(means[k] < 0 for k in weights):
        raise ValueError("Negative concentration")

    def silica(step):
        each = {k: w*max(0., means[k]+(step if k == "Si" else -step)) for k, w in weights.items()}
        return each["Si"]/sum(each.values())

    fraction = silica(0.)
    iron = means["Fe"]*(1. if by_mass else OXIDES["Fe"][0])/sum(w*means[k] for k, w in weights.items())
    return dict(silica=round(fraction, 6), rounding_range=[round(silica(h), 6) for h in (-.05, .05)],
                Fe_percent=round(100*iron, 3), regression_g_cm3=round(4-2.3*fraction, 5))


def xrf(pdf):
    """Do not publish SI tables. Extract only the numerical check from the pinned supplement."""
    def text(page):
        cmd = ["pdftotext", "-enc", "UTF-8", "-layout", "-f", str(page), "-l", str(page), "-", "-"]
        return subprocess.run(cmd, input=pdf, stdout=subprocess.PIPE, check=True).stdout.decode()

    bulk = text(15)
    if not all(token in bulk for token in ("Table S2", "atomic percent", "olivine")):
        raise ValueError("Review XRF table identity")
    matches = re.findall(r"^\s*([A-Z][a-z]?)" + r"\s+([\d.]+)\s*±\s*[\d.]+"*3 + r"\s*$", bulk, re.M)
    totals = {r[0]: tuple(map(float, r[1:])) for r in matches}
    if len(matches) != 18 or set(totals) != set(OXIDES) | {"Cu", "Zn", "Sr", "Zr", "Rh"}:
        raise ValueError("Incomplete composition or unexpected oxide list")
    names = re.findall(r"^\s*([A-Z][a-z]?)\s+([A-Z][a-z]?\d?O\d?)\s*$", text(17), re.M)
    expected = [(k, f"{k}{c if c > 1 else ''}O{o if o > 1 else ''}") for k, (_, c, o) in OXIDES.items()]
    if names != expected:
        raise ValueError("Confirm Table S4 stoichiometry")
    out = {}
    for i, (key, reference) in enumerate(zip(("La Soufrière", "CV-West", "CV-South"), (.56, .43, .45), strict=True)):
        values = {k: v[i] for k, v in totals.items()}
        out[key] = dict(quoted=reference, percent_sum=round(sum(values.values()), 1),
                        excluded_positive=sorted(k for k in values if k not in OXIDES and values[k] > 0),
                        atomic=conversion(values, False), mass=conversion(values, True))
    return out


def sheet(raw):
    """Use original Excel values and format IDs without executing workbook formulas."""
    with ZipFile(io.BytesIO(raw)) as book:
        root = ET.fromstring(book.read("xl/workbook.xml"))
        if root.find("{*}workbookPr") is not None and root.find("{*}workbookPr").get("date1904") in ("true", "1"):
            raise ValueError("Unexpected workbook epoch")
        texts = ["".join(t.text or "" for t in s.findall(".//{*}t"))
                 for s in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        styles = ET.fromstring(book.read("xl/styles.xml")).find("{*}cellXfs")
        sheet1 = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
    data, fmt = {}, {}
    for cell in sheet1.findall(".//{*}c"):
        v, key = cell.findtext("{*}v", ""), cell.get("r")
        if v:
            data[key] = texts[int(v)] if cell.get("t") == "s" else v
            fmt[key] = styles[int(cell.get("s", 0))].get("numFmtId", "0")
    return data, fmt


def books(payloads, positions):
    cells, formats = sheet(payloads["HSI"])
    if [cells[c+"3"] for c in "IJMNO"] != [
            "Sample eruption date", "Year", "Sampling lat", "Sampling long", "Distance to vent (km)"]:
        raise ValueError("Review Hornby column definitions")
    result = {}
    for i, key in ((34, "HE2"), (35, "HG11"), (39, "H15"), (40, "H2"), (41, "H9")):
        v = lambda c: cells.get(c+str(i), "")
        day, fmt = v("I"), int(formats[f"I{i}"])
        date_value = (date(1899, 12, 30) + timedelta(days=int(day))).isoformat() if fmt == 16 else day
        if v("M") or v("N"):
            if metres((float(v("N")), float(v("M"))), positions[key]) > .01:
                raise ValueError(f"Sample position differs at {key}")
        elif key in positions:
            raise ValueError(f"Unreported sampling position at {key}")
        result[key] = dict(row=i, code=v("C"), year=int(v("J")), I=day, interpreted_excel=date_value,
                           format_id=fmt, FG=(float(v("G")), float(v("F"))), distance_km=float(v("O")))
    sample, _ = sheet(payloads["OS"])
    indices = Counter(int(sample[f"A{i}"]) for i in range(3, 25))
    if set(indices) != set(range(1, 9)):
        raise ValueError("Changed BET coverage")
    return dict(hornby=result, olsson_ids=sorted(indices), olsson_4_5_km=[float(sample[i]) for i in ("E6", "E7")])


def ice(cache, positions, checks):
    """Compare the same-century Iceland specimens with prior preservation study footprints."""
    from benchmarks.iceland_slopes import observations

    records = observations(cache)
    if [(r.key, r.table, r.row) for r in records] != [
            (r["code"], int(r["source"][1:]), int(r["line"])) for r in read(ICE)]:
        raise ValueError("Review Iceland inventory")
    result = {}
    for event, key in (("Ey2010", "HE2"), ("G2011", "HG11")):
        refs = [r for r in records if r.event == event and r.located]
        points = [tuple(map(float, xy)) for r in refs for xy in (r.start, r.end) if xy]
        radius = [metres(checks["hornby"][key]["FG"], xy) for xy in points]
        result[event] = dict(located=len(refs), locations_with_endpoints=len(points),
                             radius_from_FG_km=[round(f(radius)/1000, 3) for f in (min, max)])
        if event == "Ey2010":
            result[event]["minimum_filter_km"] = round(min(metres(positions["IS-Filter"], xy)
                                                              for xy in points)/1000, 3)
    return result


def marker(name, raw):
    """Web pages and DataCite retrieval metrics can change without changing the relevant assertion."""
    if name in ("G24", "ED"):
        a = json.loads(raw)["data"]["attributes"]
        descriptors = " ".join(d["description"] for d in a["descriptions"])
        if name == "G24":
            return a["doi"] == "10.17604/k869-9c71" and "13.16504N, 59.43207W" in descriptors
        return a["doi"] == "10.17604/x1n6-r149" and "Sample Total and Soluble Iron Concentrations.csv" in descriptors
    plain = " ".join(re.sub("<[^>]+>", " ", raw.decode()).split())
    if name == "NOAA":
        return all(s in plain for s in ("Ragged Point", "13.1650", "59.432"))
    if name == "GI":
        return all(s in plain for s in ("12:30 PM GMT", "55 km east", "2-mm thick", "10 km northwest", "April 27"))
    return False


def upstream(table, cache, fetch):
    cache = cache.expanduser().resolve()
    if cache.is_relative_to(ROOT):
        raise ValueError("Keep original sources outside the repository")
    cache.mkdir(parents=True, exist_ok=True)
    result = {}
    for r in table:
        p = cache / r["file"]
        if p.resolve().parent != cache:
            raise ValueError("Unexpected source path")
        if fetch and not p.exists():
            req = Request(r["url"], headers={"User-Agent": "tephra-fallout-isopachs/source-check"})
            with urlopen(req, timeout=75) as response:
                raw = response.read(max(int(r["bytes"])+1, 2**20))
        else:
            raw = p.read_bytes()
        matches = int(r["bytes"]) == len(raw) and sha256(raw).hexdigest() == r["sha256"]
        if r["check"] == "marker":
            if not marker(r["id"], raw):
                raise ValueError(f"Review web text at {r['id']}")
            if not matches:
                print(f"Dynamic web bytes changed at {r['id']}. Checked markers only.")
        elif not matches:
            raise ValueError(f"Changed archived source {r['file']}")
        if not p.exists():
            p.write_bytes(raw)
        result[r["id"]] = raw
    return result


def source_checks(table, rows, cache, fetch=False):
    originals = upstream(table, cache, fetch)
    sites = coordinates(rows)
    checked = books(originals, sites)
    checked["iceland"] = ice(cache, sites, checked)
    checked["relative_composition"] = xrf(originals["ESI"])
    checked["LP11_images"] = [dict(object=n, offset=i, count=size,
                                   compressed_sha256=sha256(originals["ESI"][i:i+size]).hexdigest())
                              for n, i, size in ((72, 1340467, 341283), (73, 1681950, 295746))]
    return checked


def verify_summary(checked):
    for item in checked["relative_composition"].values():
        q = item["quoted"]
        if (round(item["mass"]["silica"], 2) != q or item["atomic"]["rounding_range"][1] >= q-.005 or
                any(abs(4 - 2.3*item[k]["silica"] - item[k]["regression_g_cm3"]) > 7.e-6
                    for k in ("mass", "atomic"))):
            raise ValueError("Check reported composition and density interpretation")
    if checked["olsson_ids"] != list(range(1, 9)) or checked["iceland"]["Ey2010"]["located"] != 21:
        raise ValueError("Changed sample inventory")


def run(cache=None, fetch=False, write=False):
    if (fetch or write) and not cache:
        raise ValueError("Supply an external cache for source reconstruction")
    table, rows = inputs()
    path = DEST / "source-checks.json"
    checked = source_checks(table, rows, cache.expanduser(), fetch) if cache else json.loads(path.read_bytes())
    verify_summary(checked)
    if sha256(json_bytes(checked)).hexdigest() != CHECKS:
        raise ValueError("Review changed source-level findings")
    for filename, obj in ((path, checked), (DEST / "links.json", links(rows))):
        raw = json_bytes(obj)
        if write:
            filename.write_bytes(raw)
        elif filename.read_bytes() != raw:
            raise ValueError(f"Check {filename.name}")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    run(**vars(opts))
    print("Verified original sources and geographic links." if opts.cache else
          "Verified compact source checks and geographic links.")


if __name__ == "__main__":
    main()
