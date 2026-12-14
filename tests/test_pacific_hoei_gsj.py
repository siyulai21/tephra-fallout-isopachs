"""Preserve GSJ facies, original cross-tabulated cells and the volume convention."""
from collections import Counter
from hashlib import sha256
import json

from benchmarks.european_airfall import read_csv
from benchmarks import pacific_hoei_gsj as gsj


def read(name):
    return read_csv(gsj.OUTPUT/(name+".csv"))


def test_log_replay():
    files = gsj.build()
    for path, data in files.items():
        assert path.read_bytes() == data
    r = json.loads(files[gsj.OUTPUT/"provenance.json"])
    assert r["tables_sha256"] == {p.name: sha256(b).hexdigest() for p, b in files.items() if p.suffix == ".csv"}
    assert r["chemistry_rows"] == 0


def test_log_and_facies_completeness():
    rows, sites = read("observations"), read("sites")
    assert len(sites) == 62
    assert Counter(p["working_use"] for p in sites) == {
        "candidate": 9, "alternative": 7, "soil": 2, "occurrence": 9, "sequence": 6, "unlisted": 29,
    }
    assert sum(bool(p["surviving_hoei_cm"]) for p in sites) == 31
    assert Counter((p["book"], p["unit_record"]) for p in rows) == {
        ("732_3", "True"): 63, ("732_3", "False"): 2, ("601", "True"): 44, ("601", "False"): 1,
    }
    assert sum(bool(p["older_code"]) for p in sites) == 22
    assert sum(bool(p["older_first"]) for p in sites) == 16
    assert {p["site_id"] for p in sites if p["working_use"] == "soil"} == {"011202-3", "191212-2"}
    assert all(p["trial_cm"] == "" for p in sites if p["working_use"] not in {"candidate", "alternative"})
    p = {row["site_id"]: row for row in sites}
    assert p["031030-4"]["older_code"] == "031029-4"
    assert p["191211-2"]["worksheet"] == "191211-02"
    assert p["011202-1"]["overburden_cm"] == "10"
    assert p["011202-1"]["surviving_hoei_cm"] == "62"
    assert p["201005-1"]["locator"] == "E5"
    assert p["200329-2"]["trial_cm"] == ""
    distal = next(r for r in rows if r["site_id"] == "200330-3" and r["row"] == "6")
    assert (distal["maximum_clast_cm"], distal["bed_cm"]) == ("3.2", "2")


def test_single_cumulative_conflict_leaves_basal_depth_unchanged():
    disagreements = [p for p in read("sites") if p["depth_increment_cm"] != p["bed_sum_cm"]]
    (site,) = disagreements
    assert (site["site_id"], site["depth_increment_cm"], site["bed_sum_cm"], site["trial_cm"]) == (
        "031029-2", "190", "180", "10",
    )
    cells = {(p["book"], p["cell"]): p for p in read("kamitakatsuka-check")}
    assert len(cells) == 14
    for book, row in [("732_3", 7), ("601", 8)]:
        assert not cells[book, f"A{row}"]["formula"]
        assert int(cells[book, f"A{row}"]["value"]) - int(cells[book, f"A{row-1}"]["value"]) == 25
        assert int(cells[book, f"B{row}"]["value"]) == 15
        assert int(cells[book, f"A{row+1}"]["value"]) - int(cells[book, f"A{row}"]["value"]) == 10
        assert int(cells[book, f"B{row+1}"]["value"]) == 10


def test_raster_boundaries_and_overlying_black_thickness():
    plots = read("section-scales")
    assert len(plots) == 7
    assert {p["site_id"]: int(p["difference_cm"]) for p in plots if p["difference_cm"]} == {
        "011130-1": 16, "031101-1": 17, "090913-2": 10,
    }
    assert [(p["year"], round(float(p["white_graphic_cm"]))) for p in plots if p["site_id"] == "090913-2"] == [
        ("2011", 12), ("2020", 9),
    ]
    assert all(p["white_clast_cm"] != p["difference_cm"] for p in plots if p["difference_cm"])
    m = next(p for p in read("neighbours") if p["site_id"] == "031031-4" and
             p["survey"] == "KML" and p["rank"] == "1")
    assert (m["trial_cm"], m["raw_a"], m["raw_b"]) == ("7", "25", "25")
    assert round(float(m["offset_m"])) == 56


def test_coordinates_and_generalized_broken_columns():
    positions = {r["loc"]: r for r in read("location-checks")}
    assert set(positions) == {"2", "3", "6", "7", "11", "12", "13"}
    assert {j for j, r in positions.items() if r["hoei_fig4"] == "whole"} == {"13"}
    assert float(positions["11"]["latitude"]) == 35.3625
    assert float(positions["6"]["separation_m"]) > 830
    assert float(positions["12"]["separation_m"]) < 13


def test_hoeis_legros_minimum_and_holmium():
    areas = read("whole-volume")
    assert [int(row["contour_cm"]) for row in areas] == [8, 16, 32, 64, 128]
    assert [round(float(row["minimum_bulk_km3"]), 12) for row in areas] == [
        float(row["recomputed_km3"]) for row in areas
    ]
    assert max(areas, key=lambda r: float(r["minimum_bulk_km3"]))["contour_cm"] == "16"
    assert [(r["column"], r["row"], r["entry"]) for r in read("other-tables") if r["book"] == "702_3"] == [
        ("AQ", "3", "Ho"), ("AQ", "112", "Ho"),
    ]
