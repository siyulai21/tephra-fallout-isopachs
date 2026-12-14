"""Hongō excavations, distal phase A and the limits of a proposed reassignment."""
from hashlib import sha256
import json
import math

import numpy as np
import pytest

from benchmarks import pacific_hoei_hongo as h
from benchmarks.european_airfall import read_csv


def table(name, key):
    return {r[key]: r for r in read_csv(h.OUT/(name+".csv"))}


def test_hashes_and_offline_tables():
    outputs = h.build(h.load())
    for name, data in outputs.items():
        assert (h.OUT/name).read_bytes() == data
    meta = json.loads(outputs["receipt.json"])
    assert meta["sha256_outputs"] == {
        name: sha256(data).hexdigest() for name, data in outputs.items() if name.endswith(".csv")
    }
    assert meta["modern"]["max_axis_residual_m"] < .0011
    assert meta["annual_4"]["max_axis_residual_m"] < .011
    assert meta["annual_4_66_centroid_assuming_Tokyo_distance_to_66_1_m"] < 7
    assert meta["annual_4_66_centroid_assuming_JGD2011_distance_to_66_1_m"] > 460
    assert meta["distance_72_ward_SE_edge_m"] < 1
    areas = meta["outline_area_m2"]
    assert areas["66-1"] == pytest.approx(1096.18, abs=.01)
    assert areas["66-2"] == pytest.approx(452.11, abs=.01)


def test_similarity_independent_equations():
    # Direct least squares for E=a*x+b*y+u and N=b*x-a*y+v, no SVD alignment.
    controls = h.load()
    raw = controls["fig_19"]
    sheet = controls["sheet_2024"]
    project, _ = h.sheet(sheet)
    x, y, ids = np.asarray(raw["landmarks_x_y_id"]).T
    points = project(sheet["outlines"]["66-1"])[ids]
    n = len(x)

    def matrix(x, y):
        z, u = np.zeros_like(x), np.ones_like(x)
        return np.vstack([np.column_stack([x, y, u, z]), np.column_stack([-y, x, z, u])])

    design = matrix(x, y)
    p = np.linalg.solve(design.T@design, design.T@points.T.reshape(2*n))
    predicted = (matrix(*np.array(raw["patches"]).T)@p).reshape(2, 2).T
    r = table("transforms", "trial")["native"]
    for label, point in zip(("NW", "SE"), predicted, strict=True):
        assert [float(r[f"{label}_e"]), float(r[f"{label}_n"])] == pytest.approx(point, abs=.00051)
    assert math.hypot(p[0], p[1])*231 == pytest.approx(10.0963, abs=.0001)


def test_renderings_and_landmark_robustness():
    rows = table("transforms", "trial")
    left_out = [r for k, r in rows.items() if k.startswith("omit-")]
    assert len(left_out) == 11 and len(rows) == 17
    assert float(rows["initial-corner"]["rms_m"]) > .23
    assert float(rows["native"]["max_m"]) < .15
    assert float(rows["second"]["max_m"]) < .42
    assert float(rows["second"]["bar_m"]) == pytest.approx(9.9587, abs=.0001)
    center = [float(rows["native"][a]) for a in ("mid_e", "mid_n")]
    for r in rows.values():
        assert 26.7 < float(r["separation_m"]) < 27.3
        assert math.dist(center, [float(r["mid_e"]), float(r["mid_n"])]) < .25


def test_spatial_counterevidence_in_original_map_cells():
    sites = table("positions", "key")
    k = sites["72"]
    assert (float(k["longitude"]), float(k["latitude"])) == (139.76639, 35.71071)
    assert float(k["66-1_edge_m"]) > 255
    assert -1.3 < float(k["23_edge_m"]) < -1.2
    assert 52 < float(sites["SD236"]["from_72_m"]) < 53
    assert 42 < float(sites["SD340"]["from_72_m"]) < 43
    assert float(sites["shift"]["66-1_edge_m"]) > 440
    assert (k["A_x"], k["A_y"], k["HS_x"], k["HS_y"]) == ("361", "349", "434", "418")
    for key in ("NW", "SE", "mid"):
        row = sites[key]
        assert 275 < float(row["from_72_m"]) < 281
        assert float(row["66-1_edge_m"]) < 0
        assert row["A_published_cell"] == row["HS_published_cell"] == "False"


def test_no_second_phase_reading_or_zero():
    rows = read_csv(h.SOURCE/"observations.csv")
    phase, = [r for r in rows if r["unit"] == "phase A"]
    assert (phase["source"], phase["number"], phase["unit_of_number"]) == ("M15", "2", "mm")
    raw = {r["id"]: r for r in rows}
    assert not raw["YGS02"]["number"] and not raw["YGS04"]["number"]
    assert raw["SD236"]["number"] == "5" and raw["SD828"]["number"] == "10"
    assert not raw["SU20"]["number"] and not raw["SX2169"]["number"]
    meta = json.loads((h.OUT/"receipt.json").read_text(encoding="utf-8"))
    hypothesis = meta["hypothesis"]
    assert (hypothesis["longitude"], hypothesis["latitude"]) == (139.76354, 35.70977)
    assert (hypothesis["phase_A_cm_approx"], hypothesis["whole_cm_approx"]) == (.2, 2)
    host = meta["SU20_floor_at_layer_6"]
    assert host["line_only_low_cm"] < 2 < host["apparent_cm"] < host["line_only_high_cm"]
    assert h.bezier_y([(3, 1), (2, 1), (1, 1), (0, 1)], .5) == pytest.approx(1.)
    with pytest.raises(ValueError):
        h.bezier_y([(0, 0), (1, 1), (2, 2), (3, 3)], 4)


def test_second_excavation_elevations_and_reused_ash():
    controls = h.load()
    medical = controls["medical"]
    coords, details = h.medical_building(medical)
    assert details["feature_top_elevations_m"] == {"SD4301": 22.607, "SP4313": 22.594, "SP4028": 22.398}
    assert details["max_other_grids_residual_m"] < .01
    assert details["max_disagreement_label_m"] < 1
    assert 5 < math.dist(coords["SD4301"], coords["SP4313"]) < 10
    rows = {v["id"]: v for v in read_csv(h.SOURCE/"observations.csv")}
    for k in ("SD4301", "SP4313", "SP4028", "SU485", "OKS07"):
        assert not rows[k]["number"]
    assert rows["SP4028"]["unit"] == "possible ash"
    assert rows["SP4313"]["unit"] == rows["SD4301"]["unit"] == "probable Hōei"
    positions = table("positions", "key")
    assert float(positions["OKS07"]["from_72_m"]) > 1000
    assert all(380 < float(positions[k]["from_72_m"]) < 410 for k in coords)
    assert len(rows) == 14


def test_known_input_and_source_corruption_are_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        h.load(tmp_path)
    (tmp_path/"nenpou4.pdf").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed size"):
        h.load(tmp_path)
