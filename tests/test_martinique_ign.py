from __future__ import annotations

import csv
import hashlib
import json
import struct

import numpy as np
from pyproj import Transformer
import pytest
from scipy.spatial import cKDTree
import shapely as shp

from benchmarks import martinique_ign as ign


def test_checked_ign_inventory_and_dangles():
    field_limit = csv.field_size_limit()
    ign.verify_input()
    diagnostic = ign.diagnostics()
    assert field_limit == csv.field_size_limit()
    assert diagnostic == json.loads((ign.AUDIT / "topology.json").read_text(encoding="utf-8"))
    assert diagnostic["labels"] == 74
    assert [d["source_lines"] for d in (diagnostic["high"], diagnostic["low"])] == [144, 137]
    assert [d["islands"] for d in (diagnostic["high"], diagnostic["low"])] == [116, 97]
    assert [d["source_vertices"] for d in (diagnostic["high"], diagnostic["low"])] == [61122, 47569]
    for level in ("high", "low"):
        short, long = diagnostic[level]["dangles"]
        assert short["max_nonoverlap_sample_offset_m"] < 0.11
        assert long["length_m"] > 16000
        assert long["nonoverlap_length_m"] == 0
    assert [p["area_m2"] for p in diagnostic["high_outside_low"]] == [
        77.595, 552.85, 2289.365]


def test_roundtrip_preserves_every_high_water_vertex_and_winding():
    raw = ign.vector()
    assert hashlib.sha256(raw).hexdigest() == (
        "9f5ddcdf713441bf4a931f5e6b463d7635be32f608730a8a177f3f3af23b1c46")
    geo = shp.from_geojson(raw)
    assert geo.is_valid and all(p.exterior.is_ccw for p in geo.geoms)
    assert shp.box(-61.45, 14.20, -60.65, 15.05).contains_properly(geo)
    # Independent WGS 84 / UTM check. Nominal RGAF09 transforms agree well
    # below a centimetre for these rounded coordinates.
    utm = Transformer.from_crs(4326, 32620, always_xy=True)
    projected = shp.transform(geo, utm.transform, interleaved=False)
    a = shp.get_coordinates(ign.land())
    b = shp.get_coordinates(projected)
    assert a.shape == b.shape == (59814, 2)
    assert cKDTree(a).query(b)[0].max() < 0.008
    assert cKDTree(b).query(a)[0].max() < 0.008
    assert abs(ign.land().area - projected.area) < 20


def test_tide_inconsistency_retained_and_summit_is_inland():
    # The small strip by Saint-Pierre is encoded on the landward side of the
    # high-water line, but seaward of the low-water line. Preserve both.
    area = shp.box(696200, 1630500, 696320, 1630580)
    excess = ign.land(ign.HIGH).intersection(area).difference(ign.land(ign.LOW))
    assert excess.area == pytest.approx(552.85, abs=1e-5)
    test = excess.representative_point()
    assert ign.shore_distance(test.x, test.y) > 0
    assert ign.shore_distance(test.x, test.y, ign.LOW) < 0
    cone = ign.reference_xy("DETAIL_OROGRAPHIQUE", 51)
    assert cone == (697255.7, 1638073.4)
    assert ign.shore_distance(*cone) > 5000
    assert ign.names()["DETAIL_OROGRAPHIQUE", 46]["name"] == "Cône de 1902"
    assert ign.shore_distance(680000, 1638073.4) < -10000


def test_single_line_extractor_guards_against_loss():
    def feature(x, parts):
        return struct.pack("<i4diii4d", 3, 0, 0, 2, 3, parts, 2, 0, 0, 0, x, 3)
    assert ign._line(feature(2, 1)) == "LINESTRING (0.0 0.0, 2.0 3.0)"
    with pytest.raises(ValueError, match="polyline"):
        ign._line(feature(2, 2))
    with pytest.raises(ValueError, match="precision"):
        ign._line(feature(1.01, 1))
