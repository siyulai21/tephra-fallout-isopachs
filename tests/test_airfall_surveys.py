"""Cross-check the survey registers, preserved field events and corrected sections."""
from collections import Counter
from hashlib import sha256
import json

import pytest

from benchmarks.european_airfall import ROOT, read_csv
from benchmarks.mocho_airfall import CASES as MOCHO, survey
from src.empirical_isopach.core.catalog import datasets

SURVEYS = {
    # Reviewed, measurements, minima, intervals, ceilings, located archive probes
    "askja-1875": (153, 134, 1, 1, 0, 2),
    "el-chichon-1982": (69, 63, 0, 0, 0, 6),
    "fuji-1707": (96, 69, 0, 0, 0, 27),
    "hudson-1991": (299, 122, 0, 1, 0, 79),
    "kikai-akahoya": (372, 159, 18, 10, 0, 184),
    "mocho-enco": (63, 41, 1, 0, 0, 18),
    "mocho-huilo": (49, 35, 0, 1, 1, 12),
    "mocho-neltume": (105, 57, 3, 3, 0, 39),
    "mocho-pirehueico": (45, 26, 1, 3, 0, 14),
    "mount-st-helens-1980": (294, 180, 20, 6, 0, 7),
    "taupo-232": (198, 137, 0, 6, 4, 51),
    "vesuvius-pollena-472": (573, 37, 86, 0, 0, 60),
}


@pytest.mark.parametrize("slug", SURVEYS)
def test_complete_register_and_fitting_events(slug):
    record = next(r for r in datasets() if r["slug"] == slug)
    data = ROOT / "data"
    audit = (data / record["audit"]).parent
    ledger = read_csv(audit / "localities.csv")
    reported = read_csv(data / record["reported_file"])
    fitting = read_csv(data / record["file"])
    receipt = json.loads((data / record["audit"]).read_text())
    events = Counter(r["Kind"] for r in reported)
    sites = json.loads((data / record["archive_evidence"]).read_text())["sites"]
    assert (len(ledger), events["measurement"], events["lower_limit"], events["interval"],
            events["upper_limit"], len(sites)) == SURVEYS[slug]
    assert receipt["reported_events"] == events
    assert receipt["fitting_sha256"] == sha256((data / record["file"]).read_bytes()).hexdigest()
    assert receipt["cases"]["principal"]["sha256"] == sha256((data / record["reported_file"]).read_bytes()).hexdigest()
    assert len({r["id"] for r in ledger}) == len(ledger)
    assert len({(float(r["Lon"]), float(r["Lat"])) for r in reported}) == len(reported)
    assert [r["id"] for r in ledger if r["kind"]] == [r["EvidenceID"] for r in reported]
    assert {r["id"] for r in sites} <= {r["id"] for r in ledger if not r["kind"]}
    for entry, model in zip(reported, fitting, strict=True):
        for key in ("EvidenceID", "Site", "Lon", "Lat", "Reference", "Lower_cm", "Upper_cm"):
            assert model[key] == entry[key]
        if entry["Kind"] == "lower_limit":
            assert model["Kind"] == "measurement"
            assert model["Thickness"] == model["Reported_lower_limit_cm"] == entry["Limit_cm"]
        else:
            for key in ("Kind", "Thickness", "Limit_cm"):
                assert model[key] == entry[key]


def test_mocho_appendix_and_duplicate_outcrops():
    rows = [row for unit, start, end, count, _ in MOCHO.values() for row in survey(unit, start, end, count)]
    assert len(rows) == 214
    assert sum(bool(row["thesis_outcrop"]) for row in rows) == 204
    outcrops = {row["id"]: row for row in rows}
    for other, same in [("110", "145"), ("121", "169"), ("147", "127")]:
        a, b = outcrops["SD6-" + other], outcrops["SD6-" + same]
        assert a["site"] == b["site"]
        assert a["longitude"] == b["longitude"] and a["latitude"] == b["latitude"]
    assert not outcrops["SD6-107"]["kind"]
    assert outcrops["SD6-107"]["source_value_cm"] == "1400"
    section = outcrops["SD6-109"]
    assert section["source_value_cm"] == "145"
    assert (section["kind"], int(section["value_cm"]), int(section["upper_cm"])) == (
        "interval", 60 + 62 + 80 + 18, 60 + 62 + 80 + 18 + 10 + 9
    )


def test_field_correlations_limits_and_units():
    sites = {r["id"]: r for entry in datasets() if entry["slug"] in SURVEYS
             for r in read_csv((ROOT / "data" / entry["audit"]).parent / "localities.csv")}
    assert (sites["ASK-D-008"]["kind"], sites["ASK-D-008"]["value_cm"]) == ("lower_limit", "216")
    assert not sites["ASK-D-009"]["kind"] and not sites["ASK-D-010"]["kind"]
    assert sites["ECB-009"]["value_cm"] == "0.15"
    assert sites["HO-A-072"]["value_cm"] == "0.2"
    assert sites["MSH-CAREY1"]["value_cm"] == "20.0"
    assert sites["H91-LJe14B-E1"]["value_cm"] == "0.5"
    assert sites["DV472-028"]["kind"] == "lower_limit"
    assert sites["DV472-307"]["value_cm"] == "12"
    assert sites["RNC-123"]["kind"] == "upper_limit"
    assert sites["RNC-165"]["upper_cm"] == "2"
    assert sites["KA-2022102602"]["value_cm"] == "14"
    assert sites["KA-2022102201"]["upper_cm"] == "232"
    assert sites["MC4-CT1"]["kind"] == "lower_limit"
    assert sites["MC5-CT13"]["value_cm"] == "10.2"
    assert not sites["MC9-CT17"]["kind"] and not sites["MC15-CT53"]["kind"]


def test_askja_rim_sections_and_atlas_credits():
    from benchmarks.principal_input_sources import provenance_reader

    rows = read_csv(ROOT / "data/inputs/askja-1875-sparks-layer-d-reported.csv")
    entries = {r["EvidenceID"]: r for r in rows}
    _, lookup = provenance_reader("askja-1875")
    x1, meara = entries["ASK-X1"], entries["ASK-0761"]
    assert (x1["Kind"], x1["Lower_cm"], x1["Upper_cm"]) == ("interval", "179", "200")
    assert (meara["Kind"], meara["Thickness"]) == ("measurement", "290")
    for row, author in ((x1, "Carey"), (meara, "Meara"), (entries["ASK-D-011"], "Sparks")):
        assert -16.74 < float(row["Lon"]) < -16.69 and 65.03 < float(row["Lat"]) < 65.06
        assert author in lookup(row, rows.index(row)+2)[2]


def test_hudson_pooled_range_and_late_non_recovery_are_not_fit_events():
    entries = {r["id"]: r for r in read_csv(ROOT / "data/audits/hudson-1991/localities.csv")}
    marks = [entries[f"H91-S{i:02d}"] for i in range(1, 23)]
    assert {r["id"] for r in marks if r["reading"] == "unclear_thickness"} == {
        "H91-S01", "H91-S07", "H91-S11"}
    assert all(r["longitude"] and r["latitude"] and not r["kind"] and not r["source_value_cm"]
               for r in marks)
    assert entries["H91-G01"]["source_value_cm"] == "2.2–6"
    assert entries["H91-LA91"]["value_cm"] == "8"
    assert entries["H91-LA20"]["accepted_id"] == "H91-LA91"
    pm = entries["H91-PM"]
    assert (pm["kind"], pm["value_cm"], pm["upper_cm"]) == ("interval", "3", "4")
    support = read_csv(ROOT / "data/audits/hudson-1991/outer-evidence.csv")
    reach = {float(r["level_cm"]): r for r in support}
    assert reach[2]["id"] == "H91-PM" and reach[2]["observed_cm"] == "3–4"
    assert reach[4]["id"] == "H91-LA91"
    for key in ("H91-PMH", "H91-PME"):
        assert entries[key]["accepted_id"] == "H91-PM" and not entries[key]["kind"]
    for code in ("G01", "LA20", "R01", "R02", "CV2", "CV3", "FR1", "FR2", "FR3", "FR4"):
        assert not entries["H91-"+code]["kind"]


def test_hudson_repeat_codes_and_missing_drives():
    source = ROOT / "data/sources/hudson-1991/lake_core_measurements.csv"
    assert sha256(source.read_bytes()).hexdigest() == "065c25b49c7d3842880420cbe9bc1be6cacfd6023bb4a2a7037bcf9c2750b00a"
    rows = [r for r in read_csv(source) if r["Core_ID"].strip()]
    lake = {r["Core_ID"].replace(" ", ""): r for r in rows}
    assert len(lake) == len(rows) == 40
    base = {k for k in lake if not k.endswith("a")}
    repeats = {k[:-1] for k in lake if k.endswith("a")}
    zero = {k for k in base if all(lake[k][f"Thickness {j} (mm)"] == "0" for j in range(1, 5))}
    assert len(base) == 36 and zero == repeats == {"LS05", "LLP03", "LM01", "LM06"}
    date = "Date of collection (dd/mm/yyyy)"
    for k in repeats:
        assert lake[k][date] == lake[k + "a"][date]
        assert float(lake[k + "a"]["Mean thickness (mm)"]) > 0
