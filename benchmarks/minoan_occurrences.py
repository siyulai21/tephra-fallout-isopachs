"""Verify the Minoan field ledger, original-source crosswalks and released fitting input."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer

from benchmarks.minoan import source_rows
from benchmarks.phase_sources import phase_bytes, phase_row, reported_bed
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.fitting import fitting_bytes

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "data/audits/Minoan/occurrence-review"


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def same_source_value(left, right):
    if left in ("", None) or right in ("", None):
        return left in ("", None) and right in ("", None)
    try:
        return np.isclose(float(left), float(right), rtol=0, atol=1.e-10)
    except (TypeError, ValueError):
        return str(left).strip() == str(right).strip()


def verify_publisher_workbook(path, crosswalk):
    receipt = next(x for x in rows(AUDIT / "source-receipts.csv") if x["source_file"] == "duman2.xlsx")
    assert digest(path) == receipt["sha256"]
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as z:
        strings = ["".join(e.text or "" for e in node.findall(".//s:t", ns))
                   for node in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    fields = ("latitude_as_published", "longitude_as_published", "compiled_site", None,
              "source_cm_or_status", "source_attribution", "environment")
    seen = set()
    for row in sheet.findall(".//s:sheetData/s:row", ns):
        values = {}
        for cell in row.findall("s:c", ns):
            value = cell.findtext("s:v", namespaces=ns)
            if value is not None:
                values[cell.attrib["r"].rstrip("0123456789")] = (
                    strings[int(value)] if cell.attrib.get("t") == "s" else value)
        if values.get("D") != "Minoan":
            continue
        index = int(row.attrib["r"])
        for column, key in zip("ABCDEFG", fields, strict=True):
            if key:
                assert same_source_value(crosswalk[index][key], values.get(column)), (index, key)
        seen.add(index)
    assert seen == set(crosswalk)


def urbanski_sites():
    """Register Fig. 3.1 to the same GSHHG extrema as the Bond audit (UTM 35N)."""
    controls = rows(AUDIT / "bond-1976/registration-controls.csv")
    project = Transformer.from_crs(4326, 32635, always_xy=True)
    ll = Transformer.from_crs(32635, 4326, always_xy=True)
    points = [(230, 40), (422, 607), (147, 519), (99, 133), (132, 323), (550, 314)]
    xy = np.array([project.transform(float(r["longitude"]), float(r["latitude"]))
                   for r in controls if r["role"] == "fit"])
    design = np.column_stack((points, np.ones(len(points))))
    transform = np.linalg.lstsq(design, xy, rcond=None)[0]
    assert np.max(np.linalg.norm(design @ transform - xy, axis=1)) < 300
    # Cape Therma (349,479) could repeat T13-MEG. No independent likelihood.
    for point, site, cm, kind in [((384, 337), "Phira Quarry", "500", "measurement"),
                                  ((380, 411), "Cape Athinios", "400", "lower_limit")]:
        lon, lat = ll.transform(*((*point, 1) @ transform))
        yield site, f"{lon:.3f}", f"{lat:.3f}", cm, kind


def phase_register(accepted, karstens, picks, pulses):
    """Separate logged POS513 facies and retain field qualifiers on their own targets."""
    source = {r["evidence_id"]: r for r in karstens if int(r["map_id"]) <= 37}
    symbols = {r["id"]: r["symbol"] for r in picks}
    records = []
    partial = {"K23-101"}  # Pelekita cave, erosion
    complete = {"BEV-375", "D26-130"}  # Belevi unit E and Letoon L-XII
    vent = accepted[0]["Vent Lon"], accepted[0]["Vent Lat"]
    for r in accepted:
        key, ref = r["EvidenceID"], r["Refs"]
        assert (r["Vent Lon"], r["Vent Lat"]) == vent
        if key in symbols or key in {"W20-PHIRA", "T13-MEG", "AKR-CITY"}:
            # A measurement of A is a minimum only on the wider published target.
            partial.add(key)
            if symbols.get(key) == "ordinary" or key in {"W20-PHIRA", "T13-MEG"}:
                r = dict(r, Kind="measurement", Thickness=r["Limit_cm"], Limit_cm="")
            records.append(reported_bed(r, vent, ref, "A"))
        elif key in source and key != "K23-008":  # station 15 replicate envelope
            log = source[key]
            a, cia = log["original_plinian_cm"], log["original_coignimbrite_cm"]
            assert int(a) + int(cia or 0) == int(r["Thickness"] or r["Limit_cm"])
            if r["Kind"] == "lower_limit":
                # The open recovery qualifies the sum, with no allocation of the loss.
                units = "A+CIA" if cia else "A"
                records.append(reported_bed(r, vent, f"{ref}, recovered P {a} cm" +
                                            (f" and CD {cia} cm" if cia else ""), units))
                continue
            if key != "K23-024":  # S3 diffuse upper interval vs workbook at POS513-41
                complete.add(key)
            for unit, value in (("A", a), ("CIA", cia)):
                if value:
                    records.append(phase_row(f"{key}-{unit}", key, r["Site"], r["Lon"], r["Lat"],
                                             vent, unit, value, f"{ref}, {unit} only"))
        else:
            # Karstens et al. pp. 3–4: older distal points were assigned to lobes.
            records.append(reported_bed(r, vent, ref))
    for n, (site, lon, lat, cm, kind) in enumerate(urbanski_sites(), 1):
        key = f"U03-{n}"
        partial.add(key)
        ref = (f"Urbanski (2003), Kiel d1227, Figs. 3.1–3, locality {n} (approx.), "
               "A-1-1a/b, last height below break" + (", A-1-2 SE1a–j" if n == 1 else ""))
        records.append(phase_row(key, key, site, lon, lat, vent, "A", cm, ref, kind=kind))
    for r in pulses:
        if not r["facies"].startswith("Precursory fall"):
            continue
        key, lo, hi = r["id"], r["lower_cm"], r["upper_cm"]
        partial.add(key)
        ref = (f'Evans (2020), Fig. {r["figure"]}, {r["basis"]}, marker '
               f'({r["source_x_px"]}, {r["source_y_px"]}) px, pulse-markers.csv {key}')
        records.append(phase_row(key, key, f"Akrotiri peninsula {key}", r["longitude"], r["latitude"],
                                 vent, "P" + r["pulse"], lo, ref,
                                 **({} if lo == hi else dict(kind="interval", upper=hi))))
    return phase_bytes(records, complete=complete, partial=partial)


def verify(publisher_workbook=None):
    registry = next(r for r in datasets() if r["slug"] == "minoan")
    audit = json.loads((AUDIT / "provenance.json").read_text())
    assert ROOT / "data" / registry["audit"] == AUDIT / "provenance.json"
    for name, value in audit["files"].items():
        assert digest(AUDIT / name) == value, name
    source = ROOT / "data" / registry["reported_file"]
    fit = registry["path"]
    totals = audit["cases"]["principal"]
    assert digest(source) == totals["sha256"] and digest(fit) == totals["fitting_sha256"]
    assert fit.read_bytes() == fitting_bytes(source)
    sites = rows(AUDIT / "localities.csv")
    ledger = {r["id"]: r for r in sites}
    assert len(ledger) == len(sites) == 249
    accepted = rows(source)
    assert len(accepted) == len({r["EvidenceID"] for r in accepted}) == 168
    assert Counter(r["Kind"] for r in accepted) == dict(measurement=89, lower_limit=63, upper_limit=4, interval=12)
    for i, record in enumerate(accepted, 2):
        site = ledger[record["EvidenceID"]]
        assert site["accepted_csv_row"] == str(i)
        for upstream, downstream in [("latitude", "Lat"), ("longitude", "Lon"),
                                     ("source_kind", "Kind"), ("thickness_cm", "Thickness"),
                                     ("limit_cm", "Limit_cm"), ("lower_cm", "Lower_cm"), ("upper_cm", "Upper_cm")]:
            assert site[upstream] == record[downstream], (site["id"], upstream)
    for site in sites:
        assert all(site[k] for k in ("site", "horizon", "source_url", "primary_reference",
                                    "position_basis", "evidence", "quality", "dependence_group"))
    excluded = {s["id"] for s in sites if not s["accepted_csv_row"]}
    inventory = json.loads((AUDIT / "archive-sites.json").read_text())
    assert {s["id"] for s in inventory["sites"]} == excluded and len(excluded) == 81
    original = source_rows()
    karstens = rows(AUDIT / "karstens-crosswalk.csv")
    assert len(karstens) == len(original) == 105
    for row, raw in zip(karstens, original, strict=True):
        assert int(row["map_id"]) == raw["map_id"] and row["evidence_id"] in ledger
        for key, field in [("xlsx_row", "xlsx_row"), ("original_latitude", "latitude"),
                           ("original_longitude", "longitude"), ("original_total_cm", "total_cm"),
                           ("original_flow_cm", "turbidite_cm"), ("original_plinian_cm", "plinian_cm"),
                           ("original_coignimbrite_cm", "co_ignimbrite_cm")]:
            assert same_source_value(row[key], raw[field]), (row["map_id"], key)
    duman = {int(x["excel_row"]): x for x in rows(AUDIT / "duman-crosswalk.csv")}
    assert set(duman) == set(range(2, 208)) and all(x["evidence_id"] in ledger for x in duman.values())
    negative = [x for x in duman.values() if x["source_cm_or_status"] == "Absent"]
    assert len(negative) == 32 and len({x["evidence_id"] for x in negative}) == 31
    assert all(x["evidence_id"] in excluded for x in negative)
    if publisher_workbook:
        verify_publisher_workbook(publisher_workbook, duman)
    gazetteer = rows(AUDIT / "dunn-gazetteer.csv")
    assert [int(x["dunn_no"]) for x in gazetteer] == list(range(1, 93))
    assert all(x["place"] and x["decision"] for x in gazetteer)
    picks = rows(AUDIT / "bond-1976/readings.csv")
    assert len(picks) == len({p["id"] for p in picks}) == 48
    assert Counter(p["symbol"] for p in picks) == {"ordinary": 42, "open star (erosion)": 4, "filled star (slippage)": 2}
    for p in picks:
        site = ledger[p["id"]]
        assert duman[int(p["duman_si3_excel_row"])]["evidence_id"] == p["id"]
        assert float(p["coordinate_difference_m"]) <= 330
        if "slippage" in p["symbol"]:
            assert site["source_kind"] == "component_only"
        else:
            assert site["source_kind"] == "lower_limit" and site["limit_cm"] == p["figure_cm"]
    precursor = AUDIT / "precursor"
    pulses = rows(precursor / "pulse-markers.csv")
    phases = phase_register(accepted, karstens, picks, pulses)
    assert (ROOT / "data" / registry["phases_file"]).read_bytes() == phases
    assert sha256(phases).hexdigest() == audit["phases_sha256"]
    grain = rows(precursor / "sample-register.csv")
    assert len(pulses) == len({r["id"] for r in pulses}) == 181
    assert len(grain) == len({r["sample"] for r in grain}) == 74
    assert Counter(r["pulse"] for r in grain) == {"1": 10, "2": 21, "3": 17, "4": 26}
    for r in pulses:
        assert (precursor / r["detail_sheet"]).is_file() and r["id"] not in ledger
        if r["visible_ring_colours"] == "red":
            assert r["lower_cm"] == r["upper_cm"] == ""
        else:
            assert 0 < float(r["lower_cm"]) <= float(r["upper_cm"]) <= 4.9
    for r in rows(AUDIT / "iodp398-field-units.csv"):
        assert "IODP-" + r["hole"][1:] in excluded
    for code, minute in [("K23-088", 53.00), ("K23-089", 53.09)]:
        assert abs(float(ledger[code]["longitude"]) - (30 + minute / 60)) < 1e-7
        assert ledger[code]["thickness_cm"] == "0.1"
    assert ledger["BEV-269"]["thickness_cm"] == "3" and ledger["BEV-375"]["thickness_cm"] == "7"
    assert ledger["K23-008"]["lower_cm"] == "2" and ledger["K23-008"]["upper_cm"] == "4"
    assert ledger["K23-087"]["limit_cm"] == "1" and ledger["AKR-CITY"]["limit_cm"] == "120"
    assert np.isclose(float(ledger["T13-MEG"]["latitude"]), 36 + 22 / 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publisher-workbook", type=Path, help="Optional original Duman Supplementary Table 3 workbook")
    verify(parser.parse_args().publisher_workbook)
    print("Verified Minoan field rows, survey crosswalks, archive and fitting input.")
