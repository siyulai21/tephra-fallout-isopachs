"""Cotopaxi has two distinct eruptive deposits and two views of the Layer 5 survey."""
from math import hypot

import pytest

from benchmarks import cotopaxi as cp
from benchmarks import cotopaxi_transects as later


def test_actual_marks_and_plot_correspondences():
    for name, rows in cp.results().items():
        assert cp.csv_bytes(list(rows[0]), rows) == (cp.HERE/f"{name}.csv").read_bytes()
    rows = cp.read_csv(cp.HERE/"marks.csv")
    assert [(r["layer"], r["figure_id"]) for r in rows if not r["cm"]] == [("3", "CP013")]
    assert [(r["layer"], r["figure_id"]) for r in rows if not r["table9"]] == [("5", "CP016")]
    a, b = [{r["figure_id"]: int(r["cm"]) for r in rows if r["layer"] == layer and r["cm"]}
            for layer in ("3", "5")]
    assert (len(a), len(b), len(a.keys() & b.keys())) == (18, 25, 14)
    assert [(name, a[name], b[name]) for name in a.keys() & b.keys() if a[name] <= b[name]] == [
        ("CP023", 14, 16)]
    assert a["CP001"] == 179 and b["CP001"] == 28
    assert (min(a.values()), min(b.values()), max(b.values())) == (14, 6, 115)


def test_terrain_patch_diagnostics():
    rows = cp.read_csv(cp.HERE/"patches.csv")
    assert len(rows) == len({(r["layer"], r["terrain"], r["row"], r["column"]) for r in rows}) == 60
    assert all((int(r["row"])+int(r["column"])) % 2 == 0 for r in rows)
    passed = [r for r in rows if r["resolved"] == "True"]
    assert len(passed) == 53
    assert max(hypot(float(r["dx"]), float(r["dy"])) for r in passed) == pytest.approx(8**.5)
    assert all(float(r["peak"]) - float(r["competitor"]) >= .05 for r in passed)


def test_transects_are_a_partial_repeat():
    rows, checks, source = later.compare()
    assert later.encode(rows) == (cp.HERE/"transect-check.csv").read_bytes()
    assert len(checks) == 15 and max(float(c["residual_pt"]) for c in checks) < .16
    assert [r.get("cm") for r in rows if not r["earlier_id"]] == [None, 35, 33]
    assert all(float(r["nearest_pt"]) > 5.6 for r in rows if not r["earlier_id"])
    shared = [r for r in rows if r["earlier_id"]]
    assert len(shared) == 10 and max(float(r["nearest_pt"]) for r in shared) < .17
    assert max(abs(float(r["withheld_minus_table_km"])) for r in shared) <= .153
    assert cp.EARTH.inv(*cp.SUMMIT, *source)[2] == pytest.approx(1165, abs=1)
