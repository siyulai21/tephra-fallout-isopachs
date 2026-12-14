"""Independent checks for the conditional drawing volumes."""

from fractions import Fraction
import subprocess
import sys

import pytest
from shapely import Polygon, box

from benchmarks import andes_reclus_drawing as study


def test_finite_patch_units_and_threshold():
    # All three contours coincide. Each square kilometre carries exactly 40 cm.
    square = {h: box(0, 0, 1, 1) for h in (5, 15, 40)}
    floor, naive, own, _, _ = study.footprint(square, 10)
    assert floor == naive == pytest.approx(0.04)
    assert own == {40: 100, 15: 0, 5: 0}
    assert study.rectangular({5: 12500, 15: 12500, 40: 12500}) == 5


def test_crossing_and_multiple_intersections():
    # A has area 12, B has area 4 and shares a 1.5 x 2 rectangle with A.
    # C occupies half of that shared rectangle.
    a = [(0, 0), (4, 0), (4, 3), (0, 3)]
    b = [(2.5, 0), (4.5, 0), (4.5, 2), (2.5, 2)]
    c = [(2.5, 0), (4, 0), (4, 2)]
    rings = {5: a, 15: b, 40: c}
    known = {5: 9, 15: Fraction(5, 2), 40: Fraction(3, 2)}
    assert study.sweep(rings) == known
    volume, nested, patches, _, outside = study.footprint({h: Polygon(p) for h, p in rings.items()}, 1)
    assert patches == known
    assert outside == {15: 1, 40: 0}
    assert volume == pytest.approx((45 + 37.5 + 60) * 1e-5)
    assert volume - nested == pytest.approx(5e-5)


def test_rational_edge_crossing_inside_a_slab():
    # Left and right triangles share a base. Their edges cross at (1, 1).
    a = [(0, 0), (2, 0), (0, 2)]
    b = [(0, 0), (2, 0), (2, 2)]
    assert study.sweep({1: a, 2: b}) == {1: 1, 2: 2}


@pytest.mark.parametrize(
    "bad",
    [
        {5: 3, 15: 2},
        {3: 4, 5: 3, 15: 2, 40: 1},
        {5: 3, 15: 4, 40: 1},
        {5: 3, 15: 2, 40: 0},
        {5: float("nan"), 15: 2, 40: 1},
    ],
)
def test_no_spliced_datum_or_negative_region(bad):
    with pytest.raises(ValueError):
        study.rectangular(bad)


def test_exact_without_geospatial_packages(tmp_path):
    run = subprocess.run(
        [sys.executable, "-IS", str(study.ROOT / "benchmarks/andes_reclus_drawing.py"), "--exact"],
        cwd=tmp_path,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    assert run.stdout.split() == ["exact.csv", "6", "rows"]


def test_unrounded_floors_and_splice():
    rows = study.exact()
    exact = [sum(Fraction(r["fraction_km3"]) for r in rows if r["reader"] == who) for who in ("a", "b")]
    # Independent boundary integral, splitting every edge at intersections.
    assert exact == [Fraction(7513925, 1498176), Fraction(1098205733, 220883400)]
    assert exact[0] > 5 > exact[1]
    two = study.map_rows(rows)
    chart = study.chart_rows()
    for name, calculation in [("exact", rows), ("figure7", two), ("figure8", chart)]:
        assert study.table(calculation) == (study.OUT / (name + ".csv")).read_bytes()
    for reader in ("a", "b"):
        f = {r["scenario"]: r for r in two if r["reader"] == reader}
        g = {r["scenario"]: float(r["fourth_root_km"]) for r in chart if r["reader"] == reader}
        assert (
            float(f["nominal"]["union_root_km"]) > g["high"] > g["low"] > float(f["eroded"]["union_root_km"])
        )
        assert float(f["eroded"]["floor_km3"]) < 5 < float(f["dilated"]["floor_km3"])
        for key in ("eroded", "dilated"):
            assert abs(float(f[key]["floor_km3"]) - float(f[key + "_fine"]["floor_km3"])) < 0.000005
