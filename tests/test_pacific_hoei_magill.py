"""Keep the phase, whole-sequence and historical indicators distinguishable."""
from collections import Counter
from hashlib import sha256
import json

import pytest

from benchmarks.european_airfall import read_csv
from benchmarks.pacific_hoei_magill import (
    PHASES, REVIEW, SOURCES, build, map_residual, tick, vector_stream,
)


def test_publisher_graphics_replay():
    files = build()
    assert {p.name for p in files} == {
        "phase-marks.csv", "phase-counts.csv", "alignment-trials.csv",
        "whole-sequence.csv", "ordinal-trials.csv", "granularity.csv", "provenance.json",
    }
    for p, data in files.items():
        assert p.read_bytes() == data
    info = json.loads(files[REVIEW / "provenance.json"])
    assert info["sources_sha256"] == SOURCES
    assert info["figure5"]["checked_pairs"] == 119
    assert info["figure6"]["measured_pairs"] == 101
    assert info["tables_sha256"] == {
        p.name: sha256(data).hexdigest() for p, data in files.items() if p.suffix == ".csv"
    }


def test_conversion_and_ordinal_controls():
    marks = read_csv(REVIEW / "phase-marks.csv")
    counts = read_csv(REVIEW / "phase-counts.csv")
    assert len(marks) == 353
    assert "".join(r["phase"] for r in counts) == PHASES
    assert Counter(r["phase"] for r in marks) == {r["phase"]: int(r["publication_count"]) for r in counts}
    assert sum(int(r["measured_glyphs"]) for r in counts) == 352
    assert sum(int(r["kml_cm_matches"]) for r in counts) == 270
    assert sum(int(r["kml_loading_matches"]) for r in counts) == 1
    assert sum(int(r["kml_both_match"]) for r in counts) == 1
    assert all(abs(float(r["residual_east_m"])) <= 132 and abs(float(r["residual_north_m"])) < 131.3
               for r in marks)
    assert all(bool(r["fig5_x"]) == (r["phase"] in "ACHP") for r in marks)
    assert sum(r["phase"] == "J" and not r["point_label"] and bool(r["measured_x"]) for r in marks) == 14
    assert [(r["phase"], r["loc_id"]) for r in marks if not r["measured_x"]] == [("F", "91")]
    a = {r["loc_id"]: r for r in marks if r["phase"] == "A"}
    assert len(a) == 69
    assert {k for k, r in a.items() if r["comparison"] != "Matches cm"} == {"28", "72"}
    assert a["28"]["point_label"] == "4kg/m^2"
    assert [int(a["28"][k]) for k in ("measured_x", "fig5_x")] == [32, 30]
    assert [round(35*300*1.9929625982/m) for m in (650, 700)] == [32, 30]
    assert a["72"]["measured_x"] == a["72"]["fig5_x"] == "0"
    assert [round(2*300*1.9929625982/m) for m in (650, 700)] == [2, 2]
    assert a["31"]["grid_candidates"] == a["33"]["grid_candidates"] == "31 33"
    assert a["31"]["measured_x"] != a["33"]["measured_x"]


def test_assignment_hypotheses_and_hs_limits():
    trials = read_csv(REVIEW / "alignment-trials.csv")
    assert len(trials) == 46
    assert {(int(r["d_station"]), int(r["f_omitted_ordinal"])) for r in trials} == {
        (d, f) for d in (31, 33) for f in range(1, 24)
    }
    assert [(r["d_station"], r["f_omitted_station"], r["conflicting_stations"])
            for r in trials if int(r["failures"]) <= 1] == [("31", "91", "18")]
    order = read_csv(REVIEW / "ordinal-trials.csv")
    assert len(order) == 64
    assert order[0] == {"reversed": "False", "left_shift": "0", "compatible": "31"}
    assert max(int(r["compatible"]) for r in order[1:]) == 4
    w = read_csv(REVIEW / "whole-sequence.csv")
    assert len(w) == len({(r["map_x"], r["map_y"]) for r in w}) == 101
    matched = {r["loc_id"]: r for r in w if r["loc_id"]}
    assert len(matched) == 57
    assert all(abs(float(r["residual_east_m"])) <= 110 and abs(float(r["residual_north_m"])) < 109.5
               for r in matched.values())
    assert all(bool(r["residual_m"]) == bool(r["loc_id"]) for r in w)
    assert sum(r["first_block_test"] == "True" and bool(r["other_kml_labels"]) for r in w) == 21
    assert [k for k, r in matched.items() if r["measured_phases"] == PHASES] == ["6", "12"]
    assert matched["9"]["measured_phases"] == "A"
    assert matched["9"]["other_kml_labels"] == "(c-g:10) (kl:15) (m-p:35)"
    assert float(matched["9"]["measured_axis_cm"]) < 1
    assert float(matched["18"]["absolute_excess_cm"]) > 7.2
    assert matched["40"]["measured_phases"] == "ABCD"
    assert abs(float(matched["40"]["measured_axis_cm"]) - 490) < .3833


def test_late_historical_indicators():
    units = read_csv(REVIEW / "granularity.csv")
    hs = read_csv(REVIEW / "whole-sequence.csv")
    for a, b in zip(units, hs, strict=True):
        assert a["id"] == b["id"]
        assert a["measured_axis_cm"] == b["measured_axis_cm"]
    assert sum(r["compatible_3cm"] == "True" for r in units[:52]) == 15
    assert [r["ordinal"] for r in units[52:] if r["compatible_3cm"] != "True"] == ["59", "99"]
    assert sum(r["compatible_3_03cm"] == "True" for r in units[52:]) == 20
    assert all(r["compatible_cm"] == "True" for r in units[52:])
    assert [(r["loc_id"], r["kml_d_number"], r["d_matches_hs"]) for r in hs[74:78]] == [
        ("124", "18", "True"), ("125", "12", "True"), ("126", "9", "True"), ("127", "6", "True"),
    ]
    assert all(not r["measured_phases"] for r in hs[74:78])


def test_failed_registration_raises():
    with pytest.raises(ValueError, match="station"):
        map_residual({"longitude": 139, "latitude": 35}, 0, 0, 900, 717.46)
    with pytest.raises(ValueError, match="calibration"):
        tick(158.5, 0, dict(width_ticks=900, width_pt=900))
    with pytest.raises(ValueError, match="Missing PDF"):
        vector_stream(b"1157 0 obj <</Filter/FlateDecode>>stream\n", 157)
