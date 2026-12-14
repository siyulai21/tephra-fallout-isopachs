"""Provenance, registration and negative evidence for supplementary Crater Peak records."""
from collections import Counter
import json
from math import atan2, degrees, hypot

from PIL import Image
import pytest
from pyproj import Geod

from benchmarks import spurr_1992_archive as archive
from benchmarks.european_airfall import read_csv


def ledger(name):
    return read_csv(archive.ARCHIVE / f"{name}.csv")


def test_offline_replay_and_georeference():
    artifacts = archive.build()
    assert set(artifacts) == {"alignment.json", "endpoint-tests.csv", "placements.csv",
                              "photo-comparisons.csv", "wallace-checks.csv"}
    for name, content in artifacts.items():
        assert content == (archive.ARCHIVE / name).read_bytes()
    fit = json.loads(artifacts["alignment.json"])
    assert fit["assignments"] == 720
    assert fit["matched_rms_m"] < 110 < 4000 < fit["runner_up_rms_m"]
    assert 6050 < fit["affine_crater_gap_m"] < fit["crater_gap_m"] < 6200
    assert fit["summit_gap_m"] > 5500
    held = ledger("endpoint-tests")
    assert len(held) == 6
    assert max(float(row["held_pair_m"]) for row in held) < 320
    assert min(float(row["held_pair_crater_offset_m"]) for row in held) > 5900


def test_s_is_not_a_coordinate_from_the_photo_caption():
    rows = ledger("placements")
    lookup = {(r["mark"], r["case"]): r for r in rows}
    assert len(rows) == len(lookup) == 18
    s = lookup["S", "vent-bar"]
    # Native image centres, positive x right and positive y down.
    east, north = 331.5-213, 410.5-299.75
    angle = degrees(atan2(east, north))
    metres = hypot(east, north)*5000/(625-515)
    assert float(s["bearing_deg"]) == pytest.approx(angle, abs=.01)
    assert int(s["vent_m"]) == pytest.approx(metres, abs=.5)
    loc = float(s["lon"]), float(s["lat"])
    assert Geod(ellps="WGS84").inv(-152.243293308, 61.266291333, *loc)[2] == pytest.approx(metres, abs=.02)
    assert 170 < int(s["photo_arc_gap_m"]) < 180
    assert s["nearest_plate"] == "CP92-S-03" and s["nearest"] == "CP92-S-05"
    assert int(lookup["S", "mp164-check"]["photo_arc_gap_m"]) > 3500
    for case in ("vent-summits", "peak-summits", "peak-bar", "vent-bar"):
        r = lookup["S", case]
        a = lookup["A", case]
        assert int(r["photo_arc_gap_m"]) < int(r["mark_test_m"]) < int(r["nearest_m"])
        assert int(a["photo_arc_gap_m"]) > int(a["mark_test_m"])
    s3 = {r["position"]: r for r in ledger("photo-comparisons") if r["id"] == "CP92-S-03"}
    assert int(s3["plate"]["photo_arc_gap_m"]) < 750 < 2300 < int(s3["adopted"]["photo_arc_gap_m"])


def test_archive_units_and_missing_sample_coordinates():
    glass = ledger("mp164-samples")
    assert len(glass) == 21 and len({r["stationid"] for r in glass}) == 10
    bulk = [r for r in glass if r["sampleid"].startswith("19B_")]
    assert len({r["stationid"] for r in bulk}) == len(bulk) == 4
    assert len({(r["lat_nad83"], r["long_nad83"]) for r in bulk}) == 1
    layer, = [r for r in glass if r["mentions_thickness"] == "yes"]
    assert (layer["sampleid"], layer["stationid"], layer["at_num"]) == ("01KW-CP2-1", "01KW-CP5", "AT-210")
    whole = ledger("rdf-whole-rock")
    assert len(whole) == len({r["UniqueSampleID"] for r in whole}) == 20
    assert all((r["Volc_lat_nad83"], r["Volc_long_lat_nad83"]) == ("61.2989", "-152.2539") for r in whole)
    assert sum(bool(r["Latitude_nad83"] and r["Longitude_nad83"]) for r in whole) == 6
    fall = [r for r in whole if r["Sample_Type"] == "Tephra Fall"]
    assert Counter(r["Eruption"] for r in fall) == {"Crater Peak 1992/8": 3, "Crater Peak 1992/9": 3}
    assert all(not (r["Latitude_nad83"] or r["Longitude_nad83"]) for r in fall)
    assert all(r["date_or_year"] == "1992" for r in fall)


def test_one_cp5_bed_with_inconsistent_range():
    rows = [r for r in ledger("placements") if r["case"] == "CP5-annual"]
    assert len(rows) == 3 and len({(r["lon"], r["lat"]) for r in rows}) == 1
    a, = [r for r in rows if r["mark"] == "A"]
    assert (a["nearest"], a["nearest_m"]) == ("CP92-A-04", "493")
    checks = {r["case"]: r for r in ledger("wallace-checks") if r["stationid"] == "01KW-CP5"}
    assert float(checks["if-NAD83"]["mp164_gap_m"]) < 3
    assert float(checks["if-NAD27"]["mp164_gap_m"]) > 130
    assert all(int(r["minus_printed_m"]) > 1300 and int(r["min_250m_ft"]) > 2500 for r in checks.values())
    with Image.open(archive.ARCHIVE / "sections.png") as im:
        assert im.width >= 1800 and im.height >= 1100
        im.verify()
