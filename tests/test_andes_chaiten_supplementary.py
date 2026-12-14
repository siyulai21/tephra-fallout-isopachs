"""Keep the supplemental record distinct from the signed survey and check location choices."""
from collections import Counter
from hashlib import sha256
import json
from xml.etree import ElementTree

import numpy as np
from pyproj import Transformer

from benchmarks import andes_chaiten_forest as forest
from benchmarks import andes_chaiten_supplementary as study
from benchmarks.european_airfall import read_csv


def test_forest_registration_and_topographic_conflict():
    plots = forest.run(verify=True)
    terrain = {r["id"]: r for r in read_csv(forest.OUT / "elevations.csv")}
    assert [r["id"] for r in plots] == ["VR1", "VR2", "VR3", "VR4", "Dome"]
    assert [r["swanson_plot"] for r in plots[:4]] == ["TF01+TF02", "BS01", "BT01+BT02", "BR01"]
    for r in plots:
        assert 500 <= r["color_pixels"] <= 550
        lon = -72-(39.6-(float(r["x"])-1335.5)*.9/398.5)/60
        lat = -42-(49.2+(float(r["y"])-477)*1.2/531.5)/60
        assert abs(lon-float(r["longitude"])) < 1e-8
        assert abs(lat-float(r["latitude"])) < 1e-8
    assert abs(float(plots[0]["from_source_symbol_km"])-3.389) < .001
    assert float(plots[0]["separation_m"]) < float(plots[0]["S2_marker_width_m"])/2
    assert float(terrain["VR1"]["maximum_m"])+400 < plots[0]["text_m_asl"]
    assert all(abs(float(terrain[r["id"]]["z_m"])-r["text_m_asl"]) < 40 for r in plots[1:4])
    ticks = json.loads((forest.OUT / "ticks.json").read_text())
    assert 995 < ticks["horizontal_km_bar_metres"] < 1005
    assert 1350 < ticks["vertical_same_pixel_count_metres"] < 1370
    ElementTree.parse(forest.OUT / "numbered.svg")


def test_recovered_components_append_to_the_comparison_survey_only():
    records, extras = study.check()
    baseline = read_csv(study.REPORTED)
    direct = read_csv(study.OUT/"beta-reported.csv")
    assert len(baseline) == 328 and direct[:328] == baseline
    assert [(r["Site"],r["Limit_cm"],r["Kind"]) for r in direct[328:]] == [
        ("F23", "1.0", "lower_limit"), ("F43", "17.0", "lower_limit")]
    fitting = study.OUT/"beta-fitting.csv"
    assert sha256(fitting.read_bytes()).hexdigest() == "f15baf33135cef87f635715e2dfa28dfa3d7fbb51a798bf437d6aab051ba9b4d"
    assert read_csv(fitting)[:328] == read_csv(study.FITTING)
    assert {r["EvidenceID"]: r["Reported_lower_limit_cm"] for r in read_csv(fitting)[328:]} == {
        "A16-F23-sheet": "1.0", "A16-F43-sheet": "17.0"}
    archived = {r["name"]: r for r in json.loads((study.AUDIT/"archive-sites.json").read_text())["sites"]}
    inverse = Transformer.from_crs(4326, 32718, always_xy=True)
    for key, r in extras.items():
        assert r["nearest_accepted"] in records
        if key == "VR1":
            continue
        assert not records[r["comparison"]]["kind"]
        xy = inverse.transform(*map(float, study.point(r)))
        assert np.linalg.norm(xy-np.array([float(r["easting_m"]), float(r["northing_m"])])) < .002
        if key.endswith("-sheet"):
            probe = archived[r["site"]]
            assert tuple(map(float,study.point(r))) == study.point(probe)
            assert probe["reading"] == "occurrence_only"


def test_supplementary_alternatives_preserve_station_identity_and_operator():
    records = {r["id"]: r for r in read_csv(study.AUDIT / "localities.csv")}
    extras = study.candidates(records)
    rows = read_csv(study.OUT/"alternatives.csv")
    assert len({r["input_sha256"] for r in rows}) == len(study.EXPERIMENTS) == 9
    assert Counter(int(r["observations"]) for r in rows) == {328:2, 329:3, 330:4}
    for r in rows:
        use = r["scenario"]
        table = study.alternative(extras, use)
        assert len(table) == int(r["observations"])
        assert sum(q["Kind"] == "lower_limit" for q in table) == int(r["fitted_minima"])
        assert sum(q["Kind"] == "interval" for q in table) == int(r["fitted_intervals"])
        assert len({(q["Lon"], q["Lat"]) for q in table}) == len(table)
        assert all(sum(q["Site"] == station for q in table) <= 1 for station in study.OBSERVATIONS)
        if use.startswith("forest"):
            assert (table[-1]["Lower_cm"],table[-1]["Upper_cm"]) == ("0.1","1")
            assert any(q["EvidenceID"] == "S-TF01+02" for q in table) == (use == "forest-extra")
        elif use.startswith("beta"):
            assert all(q["Kind"] == "lower_limit" for q in table[328:])
