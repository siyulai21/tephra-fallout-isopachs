"""Offline controls on the historical 1902–03 evidence packet."""
from copy import deepcopy
import csv
from datetime import date
from hashlib import sha256
import json
from math import acos, cos, radians, sin

import pytest

from benchmarks import st_vincent_1902 as study


def audit(name):
    with (study.OUT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_complete_replay_and_scan_edition():
    outputs = study.render()
    for name, data in outputs.items():
        assert (study.OUT / name).read_bytes() == data, name
    notes = json.loads(outputs["checks.json"])
    assert notes["records"] == dict(catches=37, chronology=33, readings=171,
                                     published=19, series=7, sieves=21)
    assert (notes["source_files"], notes["source_bytes"]) == (66, 102948416)
    sources = study.manifest()
    assert len({r["sha256"] for r in sources.values()}) == 66
    assert all(r["url"].startswith("https://") and "?" not in r["url"] for r in sources.values())
    assert sha256((study.SRC / "upstream.csv").read_bytes()).hexdigest() == (
        "31eddd64e5eeba22f76fa25639138420678d5fe0cd9af67cb1c27f1a85c44c0e")


def test_chains_are_observations_of_distinct_kinds():
    r = study.keyed(study.table("readings"))
    assert r["R02"]["low"] == r["R07"]["low"] == "3"
    assert [r[k]["kind"] for k in ("R02", "R07", "V04")] == ["depth", "size", "mass"]
    assert r["S05"]["place"] == "Rosebank" and r["S05"]["episode"] == "Sep"
    assert "Hastings" in study.keyed(study.table("series"), "series")["ORH"]["site"]
    assert r["O03"]["relation"] == "words" and r["O04"]["relation"] == "mean"
    assert r["O05"]["role"] == "group"
    assert r["F11"]["relation"] == "words" and r["F12"]["support"] == "Crust only"
    assert r["G12"]["role"] == "preserved" and r["G08"]["role"] == "mixed"
    q = {(row["id"], row["basis"]): row for row in audit("quantities")}
    assert ("F11", "fixed") not in q and ("V06", "fixed") not in q
    assert q["M21", "fixed"]["value_or_lower"] == ""
    assert float(q["M21", "fixed"]["upper"]) == 304.8
    assert float(q["M05", "fixed"]["value_or_lower"]) == 63.5
    assert float(q["M05", "fixed"]["upper"]) == 101.6
    assert float(q["R12", "fixed"]["value_or_lower"]) == 171.45
    assert q["R13", "fixed"]["role"] == "mixed"
    assert {q["V04", b]["unit"] for b in ("metric", "long", "short")} == {"kg"}


def test_publication_and_calendar_are_separate():
    t = study.keyed(study.table("chronology"))
    assert [t[k]["start_date"] for k in ("T16", "T17", "T19", "T22")] == [
        "1902-10-13", "1902-10-14", "1902-10-15", "1902-10-16"]
    assert date.fromisoformat(t["T22"]["start_date"]).isoweekday() == 4
    assert [row["id"] for row in audit("calendar") if row["status"] == "conflict"] == ["T15"]
    assert t["T33"]["start_date"] == "1903-04-25"


def test_original_catches_and_exposures():
    sums = {(r["series"], r["basis"]): r for r in audit("totals")}
    r = [x for x in audit("intervals") if x["series"] == "OSM"]
    assert [int(x["minutes"]) for x in r] == [80] + [60] * 10 + [540]
    grams = [11.60, 27.53, 38.1, 13.52, 4.0, 2.0, 1.02, .42, 1.12, .80, .22, 1.22]
    assert [float(x["kg_m2"]) * 1000 * .09290304 for x in r] == pytest.approx(grams)
    assert float(sums["OSM", "fixed"]["kg_m2"]) == pytest.approx(1.093075103)
    assert float(sums["RCO", "fixed"]["kg_m2"]) == pytest.approx(
        (103.5 + 76.9 + 50.5 + 67.8 + 44.4) / 1000 / (.0254 * 18)**2)
    assert float(sums["RCH", "fixed"]["kg_m2"]) == pytest.approx(
        (3 + 5/16 + 5 + 12/16 + 2 + 12/16 + 13/16) * .45359237 / (2 * 2.5 * 2 * .9144**2))
    assert [sums[k, "fixed"]["first_catch_rank"] for k in ["RCO", "RCH", "RSM"]] == ["1", "2", "3"]
    assert [int(x["minutes"]) for x in audit("intervals") if x["series"] == "RCH"] == [75, 55, 65, 90]
    assert [int(x["minutes"]) for x in audit("intervals") if x["series"] == "RSM"] == [60] * 6 + [205]
    last = audit("diagram")[-1]
    assert float(last["if_mean_hourly_px"]) == pytest.approx(833 * .58 / 11.49 * 60 / 205)
    assert float(last["if_amount_px"]) == pytest.approx(833 * .58 / 11.49)
    assert all(float(sums["ORH", b]["sum_in_unit"]) == 4.79 for b in ("long", "metric", "short"))


def test_published_tons_and_variants_are_not_extra_catches():
    rr = {(r["id"], r["basis"]): r for r in audit("reconciliation")}
    for b, kg in [("short", 907.18474), ("long", 1016.0469088), ("metric", 1000)]:
        expected = 101.55 * 43560 / (1000 * kg)
        assert float(rr["C02", b]["printed_minus_derived"]) == pytest.approx(3.94 - expected)
        assert float(rr["C09", b]["part_fraction"]) == .65
        assert rr["C09", b]["printed_minus_derived"] == ""
        assert float(rr["C10", b]["printed_minus_derived"]) == -.10
        assert rr["C17", b]["printed"] == rr["C18", b]["printed"]
        assert rr["C18", b]["reprints"] == "C17"
    assert ("C16", "metric") not in rr
    assert float(rr["C14", "fixed"]["printed_minus_derived"]) == 0
    assert float(rr["C12", "fixed"]["derived_or_parent"]) == pytest.approx(30.7 * 43560 / 453.59237)
    assert int(float(rr["C12", "fixed"]["printed"])) == 2240 * 1.3


def test_same_mass_different_depth_and_calendar_convention():
    ratio = {(r["load"], r["depth"], r["basis"]): float(r["conditional_min_kg_m3"])
             for r in audit("conditional-ratios")}
    for b in ("long", "metric", "short"):
        assert ratio["B17", "B19", b] * 2 == pytest.approx(ratio["B17", "B16", b])
    notes = json.loads((study.OUT / "checks.json").read_text(encoding="utf-8"))
    assert notes["context_only"]["offset_seconds_75W_to_B15_local_mean_solar"] == 61 * 60 + 32
    assert float(notes["scaling"]["B04_times_166_ton"]) == 1699840
    assert notes["grain_sizes"]["AN1"]["strictly_descending_bins"]
    assert not notes["grain_sizes"]["WB3"]["strictly_descending_bins"]
    assert float(notes["grain_sizes"]["WB3"]["first_five_sum_percent"]) == pytest.approx(100 - 22.63)


def test_geographic_control_via_law_of_cosines():
    records = {r["id"]: r for r in audit("ship-positions")}
    lat = radians(14.75)
    for k, longitude in (("V08", 57), ("V09", 51)):
        d = radians(61 + 10/60 - longitude)
        km = 6371.0088 * acos(sin(lat)*sin(radians(14)) + cos(lat)*cos(radians(14))*cos(d))
        assert abs(float(records[k]["km_to_MW_St_Pierre"]) - km) < .00051


@pytest.mark.parametrize("key,field,value", [
    ("S01", "low", "2"), ("M05", "high", "1"), ("R02", "unit", "ton"),
    ("R03", "links", "R03"), ("R03", "links", "missing"), ("V04", "low", "0"),
])
def test_reject_numerical_or_link_corruption(key, field, value):
    reports = study.keyed(study.table("readings"))
    reports[key][field] = value
    with pytest.raises(ValueError):
        study.converted(reports)


def test_reject_broken_catch_and_page_links(tmp_path):
    original = study.table("catches")
    for field, val in [("end", "1902-10-16 10:40"), ("amount", "12"), ("unit", "lb")]:
        catches = deepcopy(original)
        catches[0][field] = val
        with pytest.raises(ValueError):
            study.catches(catches)
    data = {name: study.table(name) for name in study.COLS if name != "upstream"}
    data["readings"][0]["page"] = "999"
    with pytest.raises(ValueError, match="missing page"):
        study.check_locators(study.manifest(), data)
    with pytest.raises(ValueError, match="missing or changed"):
        study.verify_originals(tmp_path)
