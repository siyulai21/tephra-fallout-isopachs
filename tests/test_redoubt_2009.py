"""Offline checks for the Redoubt 2009 source audit. No fitted field is required."""
from collections import Counter
from datetime import datetime, timedelta
import json
from math import asin, cos, radians, sin, sqrt

import pytest

from benchmarks import redoubt_2009 as rd


def test_offline_products_match_and_editions_are_identifiable():
    for name, content in rd.generate().items():
        assert (rd.ROOT / name).read_bytes() == content, name
    receipts = rd.table("sources")
    keys = {row["id"] for row in receipts}
    assert len(keys) == len(receipts)
    assert all(r["source"] in keys for r in rd.table("external") + rd.table("anchors"))
    assert all(len(bytes.fromhex(row["sha256"])) == 32 for row in receipts)
    images = rd.table("photographs")
    assert len({r["image"] for r in images}) == len(images) == 36
    assert sum(bool(r["camera_clock"]) for r in images) == 29
    for row in images:
        assert len(bytes.fromhex(row["caption_sha256"])) == 32
        assert bool(row["camera_clock"]) == bool(row["original_url"]) == bool(row["original_sha256"])
        if row["original_url"]:
            assert len(bytes.fromhex(row["original_sha256"])) == 32


def test_observation_ledger_and_collocated_loading_groups():
    samples = rd.inventory()
    assert len(rd.table("samples")) == len({r["sample"] for r in samples.values()}) == 405
    assert {n for n, r in samples.items() if r["text_at_limit"] == "1"} == {22, 30, 397}
    assert {n for n, r in samples.items() if r["visit"] != r["collection"]} == {150}
    positions = {int(r["location"]) for r in rd.table("positions")}
    assert len(positions) == 54
    for n in (1, 2, 405):
        assert samples[n]["station"] == samples[n]["sample"] == f"community-{n}"
        assert n not in positions
    stats, overlaps = rd.coverage(samples)
    by_package = {r["package"]: r for r in stats}
    assert [(p, by_package[p]["loads"], by_package[p]["load_locations"],
             by_package[p]["note_locations"]) for p in ("5", "6", "19", "8, 19", "all")] == [
        ("5", 37, 25, 11), ("6", 19, 19, 0), ("19", 23, 22, 3),
        ("8, 19", 10, 10, 1), ("all", 215, 141, 20),
    ]
    assert (by_package["all"]["stations"], by_package["all"]["locations"]) == (157, 154)
    assert by_package["all"]["final_unit_blank"] == 199
    assert by_package["ua"]["samples"] == 12
    remote = [r for r in samples.values()
              if r["package"] == "5" and r["km_band"] in ("C", "D") and r["mass_g_m2"]]
    assert (len(remote), len({r["location"] for r in remote})) == (25, 17)
    cross = {(r["first"], r["second"]): r["locations"].split() for r in overlaps}
    assert cross["5", "6"] == ["200"]
    assert len(cross["19", "7-8"]) == 6
    assert len(rd.table("repeat-review")) == 18
    samples[7]["mass_g_m2"] = "1"
    with pytest.raises(ValueError, match="multi-sample"):
        rd.coverage(samples)


def test_length_screen_units_and_preservation():
    samples = rd.inventory()
    flags = [n for n, r in samples.items() if r["length_hit"] == "1"]
    noted = {n for r in rd.table("depths") for n in rd.ids(r)}
    clasts = {n for r in rd.table("other-lengths") for n in rd.ids(r)}
    assert (len(flags), len(noted), len(clasts)) == (70, 42, 28)
    assert noted.isdisjoint(clasts)
    readings = rd.log_check(samples)
    assert len({r["key"] for r in readings}) == 26
    assert [r["key"] for r in readings if r["support"] == "possible-bed"] == ["D02"]
    by_key = {r["key"]: r for r in readings}
    assert [(by_key[k]["ratio_low"], by_key[k]["ratio_high"]) for k in
            ("D02", "D05a", "D05b", "D11", "D12", "D16", "D24", "D25")] == [
        (94, 141), ("", ""), ("", ""), (83.2, ""), (169.17, ""),
        (3040.7, 3040.7), (3, 6), ("", ""),
    ]
    assert [r["loading_row"] for r in readings if r["key"] == "D20"] == ["180", "182", "184"]
    assert samples[371]["location"] == samples[373]["location"]
    assert (by_key["D24"]["second_mm"], by_key["D25"]["first_mm"]) == (2, 102)
    samples[7]["length_hit"] = "0"
    with pytest.raises(ValueError, match="Unreviewed note"):
        rd.log_check(samples)


def test_clocks_and_same_image_disagreement():
    events = rd.table("chronology")
    assert [r["event"] for r in events if r["event"] != "reanalysis"] == list(map(str, range(20)))
    assert len(events) == 31
    for row in events:
        assert datetime.fromisoformat(row["utc"]) == datetime.fromisoformat(row["akdt"]) + timedelta(hours=8)
    event6, = [r for r in events if r["event"] == "6"]
    assert event6["utc"] == "2009-03-24 03:40"
    times = rd.chronology()
    assert times["camera_date_differs"] == ["17738", "19476"]
    assert 194 < min(times["hut_minutes_before_6_if_local"].values()) < 195
    assert times["seldovia_camera_gap_s"] == 6
    assert times["rdwb_camera_gap_s"] == 72
    assert times["homer_camera_gap_s"] == 644
    pair = [r for r in rd.table("external") if r["group"] == "anchorage"]
    assert {(r["locator"], r["qualifier"]) for r in pair} == {("19476", "below"), ("Fig. 24E", "stated")}


def test_independent_map_checks_and_shared_samples():
    locations, aliquots, report = rd.geography(rd.inventory())
    by_site = {int(r["location"]): rd.position(r) for r in rd.table("positions")}
    # Spherical Haversine distances check sign, axis order and conversions independently.
    lon, lat = map(radians, rd.references()["1413853"])
    for row in locations:
        if row["check"] != "survey":
            continue
        x, y = map(radians, by_site[int(row["target"].removeprefix("row-"))])
        a = sin((y-lat)/2)**2 + cos(lat)*cos(y)*sin((x-lon)/2)**2
        assert row["metres"] == pytest.approx(2*6371008.8*asin(sqrt(a)), rel=.005)
    assert report["young_nearest_same_day"] == "row-103"
    assert report["young_gap_m"] > 2*report["young_corner_radius_m"]
    assert Counter(r["dbf"] for r in aliquots) == {3: 3, 32: 2, 38: 2, 40: 1}
    assert max(r["gap_m"] for r in aliquots) < .41
    road = json.loads((rd.ROOT / "road-check.json").read_bytes())
    assert (road["dbf"], road["water_id"], road["road_m"]) == (69, "11034860713772", 42490)
    geo = json.loads((rd.ROOT / "geometry.json").read_bytes())
    assert geo["checked_points"] == 405 and geo["max_shp_attribute_gap_m"] < .061
    assert geo["seldovia_m_161_to_164"] == 7913


def test_terrain_and_station_controls():
    checks = rd.sensor_check()
    assert len(checks) == 15
    assert all(r["abs_error_if_m_m"] < r["abs_error_if_ft_m"] for r in checks)
    assert sum(int(r["printed_ft"]) == float(r["channel_m"]) for r in checks) == 11
    west, = [r for r in checks if r["station"] == "RDW"]
    assert west["closest_channel"] == "RD02" and west["closest_m"] == 0
    assert west["channel_distance_m"] > 5800


def test_visible_band_threshold_sensitivity():
    results = rd.hut_widths()
    assert len(results) == 9
    assert {r["scale_px_cm"] for r in results} == {164.571}
    widths = [r["projected_cm"] for r in results]
    assert (min(widths), max(widths)) == (2.53, 3.08)
    for x in (1400, 1800, 2200):
        group = [r for r in results if r["x"] == x]
        assert [r["fraction"] for r in group] == [.35, .5, .65]
        assert group[0]["upper_y"] > group[1]["upper_y"] > group[2]["upper_y"]
        assert group[0]["lower_y"] < group[1]["lower_y"] < group[2]["lower_y"]
