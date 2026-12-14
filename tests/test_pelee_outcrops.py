"""Independent checks of the Montagne Pelée three-map outcrop audit."""
from collections import Counter
from hashlib import sha256
import json
from math import dist

import numpy as np
import pytest

from benchmarks import pelee_outcrop_plot as plot
from benchmarks import pelee_outcrop_source as source
from benchmarks import pelee_outcrops as model


def test_original_edition_guard(tmp_path):
    unknown = tmp_path / "changed.jpg"
    unknown.write_bytes(b"not the registered source")
    with pytest.raises(ValueError, match="Unexpected Pelée source"):
        source.MD23.original(unknown)


def test_aperture_deduplicates_and_preserves_failures(monkeypatch):
    grid = source.Grid(210., 210., 10., -10.)
    field = np.full((420, 420, 3), 150, dtype=np.uint8)
    y, x = np.indices(field.shape[:2])
    good = np.hypot(x-210, y-210)
    bad = np.hypot(x-260, y-210)
    field[good <= 14] = 0
    field[(good <= 9) | (bad <= 9)] = 249
    monkeypatch.setattr(source, "targets", lambda: {"A": (696000, 1638000),
                                                    "B": (696100, 1638050)})
    r = source.candidates(source.P5, field, grid, 228)
    assert [source.centroid(v) for v in r] == [(210., 210.), (260., 210.)]
    assert [v["dark_of_72"] for v in r] == [72, 0]


def test_ink_and_cross_reader_controls():
    raw = source.read(source.GLYPHS)
    assert Counter(int(r["min_rgb"]) for r in raw) == {205: 73, 228: 59, 241: 56}
    assert {int(r["dark_of_72"]) for r in raw if int(r["dark_of_72"]) > 40} == {72}
    for t in ("205", "228", "241"):
        assert Counter(r["edition"] for r in raw if r["min_rgb"] == t and
                       r["dark_of_72"] == "72") == {"S4": 17, "MD23": 17, "P5": 21}
    assert sha256(source.SECOND.read_bytes()).hexdigest() == (
        "98714ad38c635920a12557112b01cb000cc03543be27dcffd2a675c0e90a8807")
    checks = json.loads(model.CHECKS.read_bytes())
    assert checks["max_independent_px"] < 1.1
    assert checks["max_threshold_m"] < 1.4
    assert checks["max_bbox_m"] < 4.3
    rows = source.read(model.CENTRES)
    assert sum(bool(r["second_px"]) for r in rows) == 14
    assert len(rows) == 55


def test_direct_controls_and_datum_check():
    def centre(r):
        indices = list(range(int(r["centre"])-4, int(r["centre"])+5))
        weights = [255-float(g) for g in r["median_min_rgb"].split()]
        return sum(i*w for i, w in zip(indices, weights)) / sum(weights)

    controls = source.read(source.CONTROLS)
    actual = source.read(model.CENTRES)
    for edition in source.EDITION:
        xl, xr, yt, yb = [centre(r) for r in controls if r["edition"] == edition]
        for r in actual:
            if r["edition"] == edition:
                east = 696000+10000*(float(r["x_px"])-xl)/(xr-xl)
                north = 1638000-10000*(float(r["y_px"])-yt)/(yb-yt)
                assert abs(east-float(r["e_32620"])) < .002
                assert abs(north-float(r["n_32620"])) < .002
    checks = json.loads(model.CHECKS.read_bytes())
    assert all(998 < p["one_km_bar_m"] < 1001 for p in checks["plates"].values())
    for d in checks["shared_to_S4_by_assumed_epsg"].values():
        assert d["32620"]["n"] == 17
        assert d["32620"]["max_m"] < 2.7
        assert d["5490"]["max_m"] < 2.7
        assert d["2973"]["min_m"] > 420


def test_proximity_reversal_and_all_possible_pairs():
    rows = source.read(model.CENTRES)
    pairs = source.read(model.RANKS)
    assert len(pairs) == 67
    keys = {}
    for edition in source.EDITION:
        for mark, xy in source.targets().items():
            candidates = sorted(
                (dist(xy, (float(r["e_32620"]), float(r["n_32620"]))), r["key"])
                for r in rows if r["edition"] == edition)
            measured = [r for r in pairs if r["edition"] == edition and r["mark"] == mark]
            selected = [(d, k) for d, k in candidates if d <= 1250]
            assert [r["key"] for r in measured] == [k for _, k in selected]
            assert all(abs(float(r["grid_m"])-d) < .006
                       for r, (d, _) in zip(measured, selected, strict=True))
            keys[edition, mark] = [r["reading"] for r in measured[:2]]
            if mark == "B02":
                assert not any(int(r["overlap"]) for r in measured)
    for e in ("MD23", "S4"):
        assert keys[e, "B01"] == ["109", "84"]
        assert keys[e, "B02"] == ["109", "104"]
        assert keys[e, "B03"] == ["238", "167"]
    assert keys["P5", "B01"] == ["245", "109"]
    assert keys["P5", "B02"] == ["109", "104"]
    assert keys["P5", "B03"] == ["238", "252"]
    assert [r["reading"] for r in pairs if r["edition"] == "P5" and r["in_B"] == "1"] == [
        "245", "238", "252"]
    checks = json.loads(model.CHECKS.read_bytes())
    assert checks["mc_to_B01_m"] == 382.38
    s4 = checks["plates"]["S4"]["distinct_minima"]
    assert s4["sum"]["keys"] == ["E01", "E04", "W01"]
    assert s4["maximum"]["keys"] == ["E02", "E01", "W01"]


def test_modern_landmarks_and_offline_replay():
    g = model.grids()
    mc = g["MD23"].project(*source.centroid(source.read(source.BLUE)[0]))
    pts = {**source.targets(), "MC": mc}
    for r in source.read(source.NAMES):
        d = dist(pts[r["mark"]], (float(r["e_5490"]), float(r["n_5490"])))
        assert abs(d-float(r["offset_m"])) < .006
    model.run(verify=True)
    assert sha256(plot.PLOT.read_bytes()).hexdigest() == plot.DIGEST
