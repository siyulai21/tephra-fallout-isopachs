"""Regression tests for an aggregate search through a chemistry compilation."""
from decimal import Decimal as D

import pytest

from benchmarks import andes_boom as inventory
from benchmarks import andes_boom_mocho as field


def test_original_thickness_vocabulary():
    c = inventory.reading
    assert c("") == ("blank",)
    assert c("cryptotephra") == ("cryptotephra",)
    assert c("2.50") == ("number", D("2.50"))
    assert c("~34") == ("approximate", 34)
    assert c(">450") == ("lower_bound", 450)
    assert c(" 1-2") == ("range", 1, 2)
    for uncertain in ("0", "-9999", "ND", "1-0", "<2", ">3-4", "3 mm"):
        with pytest.raises(ValueError):
            c(uncertain)


def test_precision_and_position_flags_do_not_merge_sections():
    pairs = [("-70.00", "-42.00"), ("-70.000", "-42.000"), ("-70.00001", "-42"),
             ("-70.001", "-42.002"), ("-70.50", "-42.33")]
    rows = [dict(pos=tuple(map(D, pt)), source=f"p{i}", value=inventory.reading(str(i+1)),
                 kind="Outcrop", code="Position_Issue" if i == 4 else "") for i, pt in enumerate(pairs)]
    tab = inventory.summarize(("v", "e"), rows, {})
    assert tab["quantitative"] == 5 and tab["position_flagged"] == 1
    assert tab["points_before_flags"] == 4 and tab["points"] == 3
    assert tab["points_repeated"] == tab["points_multi_reference"] == tab["points_multi_value"] == 1
    assert tab["points_coarse"] == 2 and tab["pairs_le_10m"] == 1
    assert tab["pairs_touching_round_boxes"] >= 2


def test_initial_bearings_cover_wrapped_gap():
    origin = (-72.0, -41.0)
    points = [dict(pos=inventory.GEOD.fwd(*origin, b, 10000)[:2]) for b in (355, 4, 100, 200)]
    assert inventory.coverage(origin, points) == dict(largest_gap_deg=155.0, min_km=10., max_km=10.)
    assert inventory.coverage(origin, points[:1])["largest_gap_deg"] == 360.
    assert inventory.coverage(origin, [])["largest_gap_deg"] == ""


def test_hashed_aggregate_counts_and_suppression(tmp_path):
    x = inventory.verify()
    assert x["rows"] == 16767 and x["quantitative"] == 3059
    assert x["labelled_event_rows"] == 2056
    assert x["position_flagged"] == 29
    assert x["raw_event_coordinates"] == 179 and x["event_coordinates"] == 174
    bad = tmp_path/"alternative.csv"
    bad.write_text("Volcano,Event\n")
    with pytest.raises(ValueError, match="edition"):
        list(inventory.records(bad))


def test_named_anchors_in_the_existing_surveys():
    records = field.verify()
    assert sum(r["analysis_records"] for r in records.values()) == 545
    assert sum(r["linked_sd6_rows"] for r in records.values()) == 27
    assert records["Neltume"]["different_thickness_rows"] == [32, 41]
    assert records["Neltume"]["flagged_location_rows"] == [34]
    assert records["Neltume"]["over_km_from_sd6"]["25"]["nearest_sd6"] == 250
    assert records["Huilo"]["over_km_from_sd6"]["144"]["nearest_sd6"] == 145
    assert records["Enco"]["over_km_from_sd6"]["189"]["regional_sd6_gaps_m"] == [2.21]
