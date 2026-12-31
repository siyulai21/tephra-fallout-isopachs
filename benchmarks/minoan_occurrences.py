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

from benchmarks.minoan import source_rows
from benchmarks.phase_sources import baseline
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


def verify(publisher_workbook=None):
    current = next(r for r in datasets() if r["slug"] == "minoan")
    registry = baseline(current)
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
    # Apply station corrections after replaying the unmodified compiler crosswalk.
    marine = json.loads((ROOT / "data" / current["audit"]).read_text())
    positions = AUDIT / "marine-stations.csv"
    assert digest(positions) == marine["source_sha256"][str(positions.relative_to(ROOT / "data"))]
    shifts = {r["id"]: r for r in rows(positions)}
    assert set(shifts) == {"K23-056", "K23-057", "K23-058", "K23-059"}
    survey = ROOT / "data" / current["reported_file"]
    assert digest(survey) == marine["cases"]["principal"]["sha256"]
    assert digest(current["path"]) == marine["fitting_sha256"]
    assert current["path"].read_bytes() == fitting_bytes(survey)
    # The station and precursor edits precede the sedimentological reassessment.
    overlay = next(r for r in current["previous_inputs"] if "pre-aegean" in r["file"])
    principal = rows(ROOT / "data" / overlay["reported_file"])
    changes = {r["EvidenceID"]: r for r in rows(AUDIT / "aegean.csv")}
    assert changes.keys() == {"K23-041", "K23-049", "K23-050", "K23-057"}
    # Replay the four sedimentological decisions first, then the ship's fixes.
    aegean = next(r for r in current["previous_inputs"] if "pre-poseidon" in r["file"])
    latest = {r["EvidenceID"]: r for r in rows(ROOT / "data" / aegean["reported_file"])}
    casts = rows(AUDIT / "poseidon.csv")
    assert Counter(r["Device"] for r in casts) == {"GC": 57, "BC": 3}
    assert len({r["Event"] for r in casts}) == 60 and sum(int(r["SampleRows"]) for r in casts) == 159
    fixes = {r["RelocatedSection"]: r for r in casts if r["RelocatedSection"]}
    assert fixes.keys() == {"K23-019", "K23-032"}
    source = (ROOT / "data/sources/minoan/pangaea_937486.tsv").read_text()
    stations = {r["EvidenceID"]: r for r in rows(AUDIT / "field-20261229/stations.csv")}
    assert stations.keys() == {"K23-060", "K23-061", "K23-062", "K23-063", "K23-087"}
    teos, = rows(AUDIT / "teos.csv")
    assert teos["Core"] == "Teos-2018-02" and teos["EvidenceID"] == "D26-129"
    split_log = AUDIT / "vema.csv"
    assert digest(split_log) == marine["source_sha256"][str(split_log.relative_to(ROOT / "data"))]
    vema = {r["EvidenceID"]: r for r in rows(split_log)}
    assert vema.keys() == shifts.keys()
    for row, before in zip(rows(survey), latest.values(), strict=True):
        key = before["EvidenceID"]
        if key in vema:
            split = vema[key]
            for field in ("Lon", "Lat", "Kind", "Thickness", "Limit_cm"):
                assert before[field] == split["Prior_" + field]
            assert row == {field: split[field] for field in before}
            continue
        if key in stations:
            station = stations[key]
            assert (before["Lon"], before["Lat"]) == (station["prior_lon"], station["prior_lat"])
            assert row["Refs"].startswith(before["Refs"] + " | ")
            expected = dict(before, Lon=station["lon"], Lat=station["lat"], Refs=row["Refs"])
            if key == "K23-060":
                assert before["Thickness"] == "22" and station["cm"] == "22.4"
                expected.update(Thickness=station["cm"], Thickness_basis=row["Thickness_basis"])
                assert "0.940 to 0.716 m" in row["Thickness_basis"]
                assert round((0.940 - 0.716) * 100, 1) == float(row["Thickness"])
            assert row == expected
            continue
        if key == teos["EvidenceID"]:
            from pyproj import Transformer

            assert (before["Lon"], before["Lat"]) == (teos["Prior_lon"], teos["Prior_lat"])
            assert row == {k: teos[k] for k in before}
            assert row == dict(before, **{k: teos[k] for k in ("Lon", "Lat", "Site", "Refs", "Thickness_basis")})
            assert row["Thickness"] == "10" and teos["Depth_window_cm"] == "580–600"
            east, north = Transformer.from_crs(4326, 32635, always_xy=True).transform(
                float(row["Lon"]), float(row["Lat"]))
            for prefix, side in (("NW", 1), ("SW", -1)):
                dx = float(teos[prefix + "_east_m"]) - east
                dy = float(teos[prefix + "_north_m"]) - north
                assert dx < 0 and dy * side > 0
                assert abs(np.hypot(dx, dy) - float(teos[prefix + "_offset_m"])) < 8  # rounded to 0.0001°
            continue
        if key not in fixes:
            assert row == before
            continue
        fix = fixes[key]
        event = fix["Event"]
        coords = f"{event} * LATITUDE: {fix['DeployLat']} * LONGITUDE: {fix['DeployLon']}"
        assert coords in source and event in row["Refs"]
        assert (float(before["Lon"]), float(before["Lat"])) == (float(fix["TableLon"]), float(fix["TableLat"]))
        assert row == dict(before, Lon=fix["DeployLon"], Lat=fix["DeployLat"], Refs=row["Refs"])
    assert len(latest) == len(rows(survey)) == len(principal) - 1
    for original_row in principal:
        key = original_row["EvidenceID"]
        if key not in changes:
            assert latest[key] == original_row
            continue
        core = changes[key]
        assert (original_row["Site"], original_row["Thickness"]) == (core["Core"], core["Prior_cm"])
        if key == "K23-049":
            assert key not in latest
            continue
        expected = dict(original_row, Refs=latest[key]["Refs"], Thickness_basis=latest[key]["Thickness_basis"])
        if core["Plinian_cm"]:
            scale = (float(core["Scale_base_cm"]) - float(core["Scale_top_cm"])) / (
                float(core["Axis_base_px"]) - float(core["Axis_top_px"]))
            span = float(core["Bed_base_px"]) - float(core["Bed_top_px"])
            assert round(span * scale) == int(core["Plinian_cm"])
            expected.update(Kind="lower_limit", Limit_cm=core["Plinian_cm"], Thickness="")
        assert latest[key] == expected and "Sparks & Huang" in latest[key]["Refs"]
    extra, = principal[len(accepted):]
    assert (extra["EvidenceID"], extra["Kind"], extra["Limit_cm"]) == ("EV-S36", "lower_limit", "3.5")
    for prior, new in zip(accepted, principal[:len(accepted)], strict=True):
        move = shifts.get(prior["EvidenceID"])
        if move:
            assert (prior["Lat"], prior["Lon"]) == (move["old_latitude"], move["old_longitude"])
            prior = dict(prior, Lat=move["latitude"], Lon=move["longitude"],
                         Refs=prior["Refs"] + " | Position from " + move["source"] + ".")
        assert new == prior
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
    for name, value in marine["source_sha256"].items():
        assert digest(ROOT / "data" / name) == value
    overlay = rows(precursor / "overlay.csv")
    selected = [r for r in overlay if r["decision"] != "hold"]
    assert [r["marker"] for r in selected] == ["EV-P1-36", "EV-P2-37", "EV-P3-39", "EV-P4-56"]
    assert {r["decision"] for r in selected} == {extra["EvidenceID"]}
    assert (extra["Lon"], extra["Lat"]) == (selected[0]["source_lon"], selected[0]["source_lat"])
    pulses = rows(precursor / "pulse-markers.csv")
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
