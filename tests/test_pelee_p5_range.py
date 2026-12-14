"""Release checks for every P5 source row, omission and range certificate."""
import csv
from hashlib import sha256
import itertools
import json
from math import dist, hypot

import pytest

from benchmarks import pelee_p5_box_check as box
from benchmarks import pelee_p5_plot as plot
from benchmarks import pelee_p5_range as analysis
from benchmarks import pelee_p5_source as source
from benchmarks.pelee_range_geometry import Ranges


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_range_tables_frozen_no_phase_substitution():
    source.primary()
    data = rows(source.TABLE)
    assert [row["site"] for row in data] == [
        "6", "116", "118", "183", "194", "197", "218", "229", "232", "234", "237", "241"]
    assert [r["distance_km"] for r in data] == [
        "7.4", "9.0", "7.2", "11.2", "5.8", "12.3", "5.2", "9.4", "8.1", "11.4", "13.3", "3.8"]
    assert [r["site"] for r in data if r["unit"] == "B"] == ["232"]
    assert data[8]["thickness_cm"] == ">200"
    assert data[7]["altitude_m"] == "10" and data[7]["thickness_cm"] == "32"


def test_geometry_matches_interpretive_controls():
    summary = json.loads(analysis.SUMMARY.read_text())
    assert summary["lock"] == source.LOCK
    for name, digest in summary["derivatives"].items():
        assert sha256((source.AUDIT/name).read_bytes()).hexdigest() == digest
    for p in [*source.FROZEN, source.CONTROLS, source.REFERENCE, source.FILLS]:
        assert sha256(p.read_bytes()).hexdigest() == summary["inputs"][p.name]
    assert sha256(plot.IMAGE.read_bytes()).hexdigest() == plot.SHA
    assert max(abs(p["one_km_bar_m"]-1000) for p in summary["markers"].values()) < 3.
    matches = rows(analysis.MATCHES)
    anchors = [r for r in matches if r["scope"] == "range" and r["reading"] == "anchor"]
    assert len(anchors) == 12 and max(float(r["offset_m"]) for r in anchors) < 13.
    assert all(float(r["offset_m"]) > 7700 for r in matches if r["f2_id"] == "251")
    points = rows(analysis.POINTS)
    assert len(points) == 60
    assert max((float(r["to_anchor_m"]), r["site"]) for r in points if r["plate"] == "S1")[1] == "194"
    assert max((float(r["to_anchor_m"]), r["site"]) for r in points if r["plate"] == "F2")[1] == "218"


def test_controlled_residuals_and_land_positions():
    probes = rows(analysis.PROBES)
    assert len(probes) == 240
    assert max(abs(float(r["grid_m"])-float(r["geodesic_m"])) for r in probes) < 1.55
    for r in probes:
        if r["site"] == "229":
            assert float(r["grid_error_m"]) < -330
            assert float(r["slant_error_m"]) < -220
            assert min(float(r["ray_high_m"]), float(r["ray_low_m"])) > 885
        else:
            assert not r["ray_high_m"]
    assert min(float(r["high_m"]) for r in rows(analysis.POINTS) if r["scope"] == "range") > 100.


def test_every_witness_and_independent_box_verification():
    source_data = {r["site"]: r for r in rows(source.TABLE)}
    positions = {(r["plate"], r["reading"], r["site"]): (float(r["e_32620"]), float(r["n_32620"]))
                 for r in rows(analysis.POINTS)}
    results = rows(analysis.MINIMA)
    expected = set(itertools.product(["F2", "S1"], analysis.SCENARIOS, ["none", *source_data]))
    assert len(results) == len(expected) == 78
    for r in results:
        case = (r["plate"], (r["reading"], r["geometry"]), r["omitted"])
        expected.remove(case)
        witness = (float(r["witness_e_m"]), float(r["witness_n_m"]))
        all_errors = []
        for site, obs in source_data.items():
            planar = dist(positions[r["plate"], r["reading"], site], witness)
            dz = 1400-float(obs["altitude_m"]) if r["geometry"] == "slant" else 0
            error = hypot(planar, dz)-1000*float(obs["distance_km"])
            assert abs(error-float(r[f"residual_{site}_m"])) < .0009
            if site != r["omitted"]:
                all_errors.append(abs(error))
        assert len(all_errors) == int(r["n"])
        upper, lower = float(r["upper_m"]), float(r["lower_m"])
        assert upper-lower <= .004 and lower-.001 <= max(all_errors) <= upper+.001
        if r["omitted"] == "229":
            if r["geometry"] == "slant":
                assert 102 < lower < 108
            else:
                assert 65.3 < lower < 66
        else:
            assert lower > 205
    assert not expected
    box.run(verify=True)
    assert sum(int(r["tested_boxes"]) for r in rows(box.RECEIPTS)) == 21528


def test_widths_and_topology():
    problems = rows(analysis.SHAPES)
    assert len(problems) == 624
    values = {(r["plate"], r["reading"], r["geometry"], r["omitted"]): float(r["upper_m"])
              for r in rows(analysis.MINIMA)}
    assert sum(int(r["feasible"]) for r in problems) == 254
    for r in problems:
        key = r["plate"], r["reading"], r["geometry"], r["omitted"]
        width = float(r["half_width_m"])
        if r["test"] == "fixed":
            assert width in (50, 75, 100, 150, 200, 250, 300)
        else:
            assert r["test"] == "upper_plus_one" and width == pytest.approx(values[key]+1)
        assert not r["unresolved"]
        assert int(r["components"]) == int(r["feasible"]) == int(width >= values[key])
        bounds = json.loads(r["extents"])
        assert len(bounds) == int(r["components"])
        for x0, y0, x1, y1 in bounds:
            assert x0 < x1 and y0 < y1


def test_recalculate_critical_f2_cases():
    survey = {r["site"]: r for r in source.primary()}
    points = analysis.vertices_by_plate(analysis.grids(), survey)
    full = analysis.study(points, survey, "F2", "anchor", "horizontal")
    for omit, low, high in [("none", 200, 250), ("229", 50, 75)]:
        keep = [site != omit for site in survey]
        family = Ranges(*(array[keep] for array in full))
        bound = family.minimum()
        assert low < bound.lower < bound.upper < high
        assert not family.regions(low)
        assert not family.regions(low, transpose=True)
        state = analysis.regions(family, high)
        assert state["feasible"] and state["components"] == 1 and not state["unresolved"]
