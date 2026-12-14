"""Protect original station, marker and stratigraphic readings from conflation."""
from decimal import Decimal
import json

import numpy as np
import pytest
from shapely.geometry import LineString, Point

from benchmarks import andes_reclus_del_carlo as dc
from benchmarks import andes_reclus_rivers as rivers
from benchmarks import andes_reclus_terrain as terrain


def test_separate_field_samples_and_substrates():
    sites, levels, dates, markers, _ = dc.original()
    assert len(sites) == 9 and len(markers) == 8
    assert {key: row["thickness_cm"] for key, row in levels.items() if row["fig3_label"] == "R1"} == {
        "RTB-2B": "1–3", "EO-2B": "1–2"}
    assert levels["LA-1B"]["discontinuous"] == "yes"
    assert levels["LA-1B"]["fig3_label"] == "R2-3"
    assert {r["lab"]: (r["relation"], r["Reclus_layer"]) for r in dates.values() if r["relation"]} == {
        "RC491": ("below", "RTB-2B"), "RC477": ("below", "EO-2B"),
        "RC488": ("above", "EO-2B"), "RC494": ("below", "LA-1B")}
    assert (dates["RTB-2A"]["14C_BP"], dates["RTB-2A"]["cal_median"]) == ("12240", "14143")
    assert dates["EO-2A"]["sigma"] == "54"
    summary = json.loads((dc.OUT/"summary.json").read_text())
    assert (summary["rows"], summary["R1_analyses"]) == (264, 24)
    assert summary["thickness_conflicts"] == ["EO-1B"]
    assert summary["date_samples_missing"] == ["RR-2A", "RTB-1C"]


def test_half_units_and_unrounded_positions():
    assert dc.dms("52 44 44.64") == (-Decimal("189884.64")/3600, Decimal(".005")/3600)
    for bad in ("52 60 44.64", "52 44 60.00", "53 11 -1.12", "53.280"):
        with pytest.raises(ValueError):
            dc.dms(bad)
    a = dc.dms("52 44 44.64")
    b = dc.dms("52 44 44.6")
    assert dc.status([a], [a]) == "same"
    assert dc.status([a], [b]) == "display compatible"
    assert dc.status([a], [dc.dms("52 44 44.7")]) == "different"
    p = dc.xy(dc.printed(dc.original()[0]))
    assert dc.boom.GEOD.inv(*p["RTB-1"], *p["RTB-2"])[2] == pytest.approx(48.24, abs=.01)
    assert terrain.cell(-72.0, -53.0) == ("S54_00_W072", 0, 0)
    assert terrain.cell(-72.0, -53.0, -1, -1) == ("S53_00_W073", 799, 1199)


def test_affine_control_omission_and_sharp_jitter_disc():
    # The held centre is the centroid. Its prediction is a convex combination.
    pts = np.array([[-73, -53], [-72, -53], [-72.5, -52], [-72.5, -52-2/3]])
    px = pts @ np.array([[3.0, -2], [-5.0, 6.0]]) + [500, 240]
    assert max(dc.residuals(pts, pts, px, dc.GEO)) < 1.e-10
    assert dc.offsets(pts, pts, dc.GEO)[-1] == pytest.approx(2)
    moved = px.copy()
    moved[:-1, 0] += 1
    moved[-1, 0] -= 1
    assert dc.residuals(pts, pts, moved, dc.GEO)[-1] == pytest.approx(2)
    # Moving only the held control location cannot affect its own prediction.
    shifted = pts.copy()
    shifted[-1] = [0, 0]
    assert dc.residuals(shifted, pts, moved, dc.GEO)[-1] == pytest.approx(2)
    with pytest.raises(ValueError, match="Collinear"):
        dc.residuals(np.zeros_like(pts), pts, moved, dc.GEO)


def test_nonunanimous_map_check():
    assert len(dc.run()) == 3
    data = dc.read_csv(dc.OUT/"jitter.csv")
    assert len(data) == 32
    assert [r["smaller_residual"] for r in data if r["marker"] == "RTB"] == ["archive"]*4
    assert {r["smaller_residual"] for r in data if r["marker"] == "EO-2"} == {"table", "overlap"}
    summary = json.loads((dc.OUT/"summary.json").read_text())
    assert summary["scale_pair_table_closer"] == 14 and summary["scale_pair_ties"] == 0


def test_both_distance_units_and_utm_zone():
    _, juni = rivers.originals()
    fake = {k: (0, 0) for k in dc.NAMES}
    points = list(rivers.alternatives(fake, fake, juni))
    assert points[-2][-1][0] == pytest.approx(-76.66666, abs=.0001)
    assert points[-1][-1][0] == pytest.approx(-70.66666, abs=.0001)
    p, q = (-72.5, -52.5), (-72.5, -52.49)
    exact = dc.boom.GEOD.inv(*p, *q)[2]
    for geom in (Point(*q), LineString([q, (-72.5, -52.45)])):
        local, regional = rivers.distance(p, geom)
        assert 1100 < exact < 1120
        assert local == pytest.approx(exact, abs=1.e-5)
        assert regional == pytest.approx(exact, abs=.001)


def test_hydrographic_evidence_preserves_conflicting_alternatives():
    rows = rivers.run()
    assert len(rows) == 18
    assert all(abs(float(r["aeqd_m"]) - float(r["laea_m"])) < 0.001*float(r["aeqd_m"]) for r in rows)
    dist = {(r["station"], r["reading"], r["mapped"]): float(r["aeqd_m"]) for r in rows}
    for source in (rivers.LINES, rivers.OSM):
        assert dist["RTB-2", "table", source] < 400 < 9000 < dist["RTB-2", "archive", source]
        assert dist["RR-2", "table", source] < 600 < 7000 < dist["RR-2", "archive", source]
    for source in (rivers.INVENTORY, rivers.OSM):
        assert dist["JA", "UTM 19S", source] < 500 < 400000 < dist["JA", "UTM 18S", source]
