"""Independent checks of the Wood station order and the separate 204-site test."""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json

import numpy as np
from PIL import Image
import pytest

from benchmarks import helens_wood as w
from benchmarks.european_airfall import read_csv


def table(name):
    return read_csv(w.AUDIT / f"{name}.csv")


def test_offline_replay_and_independence():
    for name, payload in w.build().items():
        assert (w.AUDIT / name).read_bytes() == payload
    original = json.loads((w.h.AUDIT / "provenance.json").read_bytes())
    assert original["fitting_sha256"] == w.INPUT_HASH
    assert original["cases"]["principal"]["sha256"] == w.REPORTED_HASH
    assert (w.h.AUDIT / "scenario-inputs.csv").read_bytes().count(b"\n") == 12
    assert w.SCENARIO not in w.h.sensitivity()[2]
    assert w.sensitivity()[0:2] == w.h.sensitivity()[0:2]
    assert w.sensitivity()[2] == {w.SCENARIO: (["MSH-SW328", "MSH-SW344"], {})}
    # Cross-check the serializer by deleting only the two lines from the frozen fitting file.
    signed = table("wood-scenario-inputs")
    assert len(signed) == 1
    for path, field in [(w.h.FITTING, "input_sha256"), (w.h.REPORTED, "reported_sha256")]:
        lines = path.read_bytes().splitlines(keepends=True)
        retained = b"".join(row for row in lines if b"MSH-SW328" not in row and b"MSH-SW344" not in row)
        assert sha256(retained).hexdigest() == signed[0][field]
        assert len(list(csv.DictReader(StringIO(retained.decode())))) == 204
    assert signed[0]["input_sha256"] == "b18551ddb7a357f520de34ec75a2ca0a51ca1360d952bed05c59a6b4f15dd291"


def test_alignment_and_repeatability():
    marks = table("marks")
    assert len(marks) == len({m["id"] for m in marks}) == 66
    assert Counter(m["mark"] for m in marks) == {"circle": 45, "dot": 18, "plus": 3}
    assert {m["proposed_id"] for m in marks if m["mark"] == "plus"} == {
        "MSH-SW230", "MSH-SW242", "MSH-SW264",
    }
    assert [m["id"] for m in marks if m["search_edge"] == "True"] == ["F338-W07"]
    mos = w.names()["Moscow"]
    for plate in table("registration"):
        rows = [r for r in marks if r["figure"] == plate["figure"]]
        assert len(rows) == int(plate["n"])
        assert {r["proposed_id"] for r in rows if r["role"] != "control"} == w.CHECKS
        assert sum(r["role"] == "control" for r in rows) == int(plate["controls"])
        assert 0 < float(plate["loo_max_km"]) < 4.6
        assert max(float(r["loo_gap_km"]) for r in rows if r["loo_gap_km"]) == float(plate["loo_max_km"])
        a = complex(float(plate["alpha_real"]), float(plate["alpha_imag"]))
        b = complex(float(plate["beta_real"]), float(plate["beta_imag"]))
        assert np.isclose(abs(a), float(plate["bar_km_per_px"]), rtol=.02)
        for row in rows:
            inferred = (float(row["inferred_lon"]), float(row["inferred_lat"]))
            assert abs(a * w.mark(row) + b - w.xy(mos, inferred)) < .0001
            assert bool(row["loo_gap_km"]) == (row["role"] == "control")
            if row["role"] == "disputed":
                assert float(row["omitted_gap_min_km"]) > 13
                assert float(row["sign_gap_km"]) < 5
            if row["proposed_id"] == "MSH-SW282":
                assert float(row["position_gap_km"]) < 2 < 35 < float(row["sign_gap_km"])
    assert [(p["line"], p["town"]) for p in table("endpoints")] == [
        ("130", "White Bird"), ("147", "Libby"), ("148", "Libby"),
    ]
    assert float(table("endpoints")[-1]["distance_m"]) < 11


def test_one_missing_station_changes_the_match():
    marks = table("marks")
    orders = table("order-challenge")
    assert len(orders) == 2 * (15**2 + 18**2)
    for fig in w.FIGURES:
        group = [r for r in orders if r["figure"] == fig]
        mapping = {r["proposed_id"]: r["id"] for r in marks if r["figure"] == fig}
        assert len({(r["skipped_row"], r["skipped_mark"]) for r in group}) == len(mapping)**2
        assert [float(r["sum_km"]) for r in group] == sorted(float(r["sum_km"]) for r in group)
        assert {r["skipped_row"] for r in group[:2]} == {"MSH-SW344", "MSH-SW356"}
        for r in group[:2]:
            assert r["skipped_mark"] == mapping["MSH-SW328"]
            assert r["linked_SW328"] == mapping["MSH-SW344"]
            assert float(r["maximum_km"]) < 5


def test_every_numbered_mark_reaches_native_pixels():
    receipts = {r["file"]: r for r in table("figure-hashes")}
    index = table("plate-index")
    assert {r["id"] for r in index} == {r["id"] for r in table("marks")}
    for filename, receipt in receipts.items():
        path = w.AUDIT / filename
        assert w.digest(path) == receipt["sha256"]
        with Image.open(path) as picture:
            assert picture.size == (int(receipt["width"]), int(receipt["height"]))
    for r in index:
        assert r["sheet"] in receipts and r["numbered"] in receipts
        assert int(r["overlay_x"]) == int(r["x_px"]) - int(r["left"])
        assert int(r["overlay_y"]) == int(r["y_px"]) - int(r["top"]) + 120
        assert int(r["tip_y"]) == int(r["overlay_y"])
        assert abs(int(r["tip_x"]) - int(r["overlay_x"])) in {10, 18}
        group = [other for other in index if other["numbered"] == r["numbered"]]
        nearest = min(group, key=lambda t: np.hypot(int(t["overlay_x"])-int(r["tip_x"]),
                                                    int(t["overlay_y"])-int(r["tip_y"])))
        assert nearest["id"] == r["id"]


def test_separate_runner_rejects_mismatched_edition(monkeypatch):
    from benchmarks import wrapped_angular

    monkeypatch.setattr(wrapped_angular, "wrapped_input", lambda _: w.h.REPORTED)
    with pytest.raises(ValueError, match="wrapped archive"):
        w.run_fit(True, None)


def test_pair_and_whole_wood_omissions_have_different_directions():
    pair, = table("wood-wrapped-sensitivity")
    plan, = table("wood-scenario-inputs")
    for key in ("scenario", "observations", "input_sha256"):
        assert plan[key] == pair[key]
    assert pair["regional_numerics_passed"] == pair["integration_passed"] == "True"
    runs = {r["scenario"]: r for r in read_csv(w.h.AUDIT / "wrapped-sensitivity.csv")}
    full, absent = runs["principal"], runs["without-Wood"]
    for key in ("q25_map_km3", "median_map_km3", "q75_map_km3",
                "MSH-SW328_median_cm", "MSH-SW344_median_cm"):
        assert float(absent[key]) < float(full[key]) < float(pair[key])
    assert round(float(pair["median_map_km3"]), 4) == .5888
    assert pair["distal_bearing_1cm_reach_km"] == full["distal_bearing_1cm_reach_km"] == "45"
    for key in pair:
        if key.endswith("_median_cm"):
            assert abs(float(pair[key])/float(full[key]) - 1) < .05
