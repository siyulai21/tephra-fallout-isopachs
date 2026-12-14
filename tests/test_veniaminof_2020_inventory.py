from collections import Counter

import pytest

from benchmarks import veniaminof_2020_inventory as ven


def source(table):
    return ven.records((ven.SOURCE / f"{table}.csv").read_bytes())


def audit(table):
    return ven.records((ven.AUDIT / f"{table}.csv").read_bytes())


def by_key():
    return {r["package"]: r for r in audit("packages")}


def test_whole_archive_reduction_and_location_counts():
    ven.verify_sources(ven.SOURCE)
    ven.compare(ven.AUDIT, ven.inventory())
    rows = source("specimens")
    assert len(rows) == 61
    assert len({r["StationID"] for r in rows}) == 36
    assert len({(r["Latitude"], r["Longitude"]) for r in rows}) == 34
    assert Counter(r["SampleType"] for r in rows) == {
        "Tephra Fall": 56, "Pyroclastic Flow": 5,
    }
    packages = audit("packages")
    assert len(packages) == 49
    assert Counter(r["form"] for r in packages) == {
        "value": 27, "range": 9, "minimum": 1, "variable-maximum": 1, "none": 11
    }
    locs = {(r["latitude_nad83"], r["longitude_nad83"]) for r in packages if r["form"] != "none"}
    assert len(locs) == 28
    assert all(r["form"] == "none" for r in packages if r["material"] == "Pyroclastic Flow")


def test_every_dimension_points_to_source_and_has_one_role():
    rows, marks = source("specimens"), audit("dimensions")
    assert len({m["record"] for m in marks}) == 52
    assert len({m["record"] for m in marks if m["role"] == "bed"}) == 50
    assert Counter(m["role"] for m in marks) == {"clast": 40, "context": 4, "part": 62, "bed": 51}
    for mark in marks:
        text = rows[int(mark["record"])-1]["SampleDescription"]
        assert text[int(mark["offset"]):].startswith(mark["literal"])
    assert Counter(m["role"] for m in marks if m["repeats_depth"]) == {"bed": 13, "part": 32}
    assert [m["literal"] for m in marks if m["detail"] == "axes"] == ["2 x 1.5 x 1.5 cm"]
    assert [m["literal"] for m in marks if m["detail"] == "parting-maximum"] == ["8 mm"]
    assert [m["role"] for m in marks if m["record"] == "55"] == ["bed", "context"]


def test_not_all_portions_sum_and_bounds_are_not_edits():
    p = by_key()
    assert p["R04"]["records"] == "4|5|6" and p["R04"]["reported_cm"] == "48"
    assert p["R09"]["reported_cm"] == "59" and not p["R09"]["sum_low_cm"]
    assert p["R26"]["partition_check"] == "shortfall" and p["R26"]["sum_low_cm"] == "52"
    assert p["R31"]["records"] == "31|32|33|34|35" and p["R31"]["sum_low_cm"] == "44"
    assert p["R31"]["partition_check"] == "excess" and p["R31"]["reported_cm"] == "37"
    assert p["R38"]["upper_cm"] == "15" and p["R38"]["sum_high_cm"] == "14"
    assert p["R44"]["qualification"] == "reworked-top" and "lower-clean=20–25" in p["R44"]["portions"]
    assert p["R58"]["reported_cm"] == "10–15" and not p["R58"]["lower_cm"] + p["R58"]["upper_cm"]
    assert p["R60"]["lower_cm"] == "15" and not p["R60"]["upper_cm"]


def test_named_eruption_candidates_do_not_include_overlying_or_underlying_beds():
    p = by_key()
    assert [k for k, r in p.items() if r["form"] != "none" and r["connection"] == "CFE2"] == [
        "R15", "R17", "R26", "R38",
    ]
    assert p["R16"]["connection"] == "CFE2-upper"
    assert p["R07"]["connection"] == p["R12"]["connection"] == "CFE2?"
    assert p["R20"]["connection"] == "post-CFE2"
    assert p["R30"]["connection"] == "below-CFE2-flow"
    assert p["R48"]["qualification"] == "mixed?"


def test_laboratory_key_and_station_links_are_distinct():
    links = {r["record_26"]: r for r in audit("cross-release")}
    assert links["41"]["default_position"] == "1"
    assert links["42"]["same_station_20"] == "16" and not links["42"]["same_sample_and_lab_key_20"]
    assert links["44"]["same_station_20"] == "50|51|52|53|54"
    assert links["44"]["same_sample_and_lab_key_20"] == "51"
    analytic = {(r["method"], r["code"]): r for r in audit("analytical-links")}
    assert len(analytic) == 11
    assert analytic["Laser", "AT-422"]["n_rows"] == "47"
    assert analytic["EPMA", "AT-420"]["same_lab_key_record_20"] == "16"
    assert analytic["EPMA", "AT-3872"]["analytical_label"] == "young dacite"
    assert analytic["EPMA", "AT-3872"]["same_lab_key_record_20"] == "50"
    assert not analytic["EPMA", "AT-3873"]["same_lab_key_record_20"]
    assert analytic["EPMA", "AT-3874"]["register_label"] == "Young dacite"
    assert analytic["EPMA", "AT-3874"]["analytical_label"] == "1ka "
    assert analytic["EPMA", "AT-3874"]["glass_SiO2_median"] == "65.07565"


def test_parser_fails_on_shifted_measurements_and_nonempty_spacers():
    with pytest.raises(ValueError, match="unmatched dimensions"):
        list(ven.dimensions({"record": "23", "SampleDescription": "2 cm bed of 3 cm clasts"}))
    assert ven.records(b"a,,b,\n1,,2,\n") == [{"a": "1", "b": "2"}]
    with pytest.raises(ValueError, match="unnamed"):
        ven.records(b"a,,b,\n1,4,2,\n")
    with pytest.raises(ValueError, match="duplicate"):
        ven.records(b"a,b,b\n1,2,3\n")
