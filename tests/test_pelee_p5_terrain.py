"""Geometry and support checks for the Pelée P5 exploratory altitude audit."""
import numpy as np
import pytest

from benchmarks import pelee_p5_terrain as t, pelee_p5_terrain_inputs as src
from benchmarks.pelee_may_sources import read


def test_all_station_hypotheses_and_radii():
    queries = src.centres()
    assert len(queries) == len({q.key for q in queries}) == 48
    assert {q.site for q in queries if q.unit == "B"} == {"232"}
    for q in queries:
        xy = np.array(q.xy)-q.origin
        ref = np.array(q.anchor)-q.origin
        if q.mode == "map":
            assert q.xy == q.anchor
        else:
            assert np.linalg.norm(xy) == pytest.approx(q.radius, abs=1e-8)
            assert np.dot(xy, ref) > 0
            assert abs(xy[0]*ref[1]-xy[1]*ref[0]) < 1e-5


def test_inclusive_disk_and_tie_rule():
    x, y = src.disk((0, 0), 5)
    assert set(zip(x, y, strict=True)) == {(-5, 0), (5, 0), (0, -5), (0, 5), (0, 0)}
    np.testing.assert_array_equal(src.nearest_five([-2.5, -.1, 2.49, 2.5, 4.99, 6]), [0, 0, 0, 5, 5, 5])
    assert src.tile(705000, 1645000) == "RGEALTI_MTQ_0705_1645_MNT_WGS84UTM20_MART87.asc"


def test_point_pixel_copernicus():
    xy = src.FROM_LL.transform(-61.1, 14.85)
    x, y, rows, cols = src.radar_nodes(xy, 40)
    i = np.argmin(np.hypot(x-xy[0], y-xy[1]))
    assert (rows[i], cols[i]) == (540, 3240)
    assert x[i] == pytest.approx(xy[0], abs=1e-6)
    assert y[i] == pytest.approx(xy[1], abs=1e-6)
    assert set(zip(rows, cols, strict=True)) == {
        (540, 3240), (540, 3241), (540, 3239), (539, 3240), (541, 3240)}
    a = dict(DEM=np.array([8, 8, 8, 8, np.nan]), WBM=np.array([0, 2, 0, 0, 0]),
             FLM=np.array([2, 2, 3, 2, 2]), EDM=np.array([1, 1, 1, 2, 1]))
    np.testing.assert_array_equal(t.strict_radar(a), [True, False, False, False, False])


def test_joint_node_compatibility_handles_disjoint_matches():
    c = src.Centre("test", "9", "A", "map", (100, 0), (100, 0), (0, 0), 20, 100)
    x = np.array([100, 160, 150, 145], dtype=float)
    y = np.zeros_like(x)
    z = np.array([40, 20, 10, 9.99])
    assess = lambda mask: t.one_method(c.key, 100, "ground", np.array(mask, bool), x, y, z, c.xy, c)
    first = assess([1, 1, 0, 1])
    assert (first["n_height"], first["n_range"], first["n_joint"]) == (1, 2, 0)
    assert first["first_joint_m"] == ""
    second = assess([1, 1, 1, 1])
    assert (second["n_height"], second["n_range"], second["n_joint"]) == (2, 3, 1)
    assert second["first_joint_m"] == "50.000"
    empty = assess([0]*4)
    assert empty["n_joint"] == 0
    assert empty["nearest_m"] == ""


def test_station_denominators():
    summaries = {(r["probe"], int(r["radius_m"])): r for r in read(t.MASKS)}
    for q in src.centres():
        for radius in src.RADII:
            r = summaries[(q.key, radius)]
            x, y = q.xy
            east = np.arange(round(x/5)-101, round(x/5)+102)*5
            north = np.arange(round(y/5)-101, round(y/5)+102)*5
            d2 = (east[None, :]-x)**2+(north[:, None]-y)**2
            assert np.count_nonzero(d2 <= radius**2) == int(r["n_5"])
            assert int(r["n_30"]) == len(src.radar_nodes(q.xy, radius)[0])
            assert int(r["pairs"]) <= int(r["kept_5"])
            assert int(r["kept_30"]) <= int(r["n_30"])


def test_nested_subsets_and_control_features():
    report = t.run(verify=True)
    assert report["probes"] == 48 and report["distinct_feature_probes"] > 0
    assert len(report["outcomes"]) == 4*3*2*2
    fields = ("n", "n_height", "n_range", "n_joint")
    levels = read(t.LEVELS)
    for q in src.centres():
        for method in t.METHODS:
            rows = [r for r in levels if r["probe"] == q.key and r["method"] == method]
            assert [int(r["radius_m"]) for r in rows] == [50, 175, 500]
            for col in fields:
                assert np.all(np.diff([int(r[col]) for r in rows]) >= 0)
    for f in read(t.FEATURES):
        if f["feature"] in ("high", "low"):
            assert abs(float(f[f["feature"]+"_m"])) < .01
        if f["feature"] == "named":
            assert f["name"]
        if f["mouth"] == "1":
            assert f["probe"].startswith("C") and abs(float(f["high_m"])) <= 50.005


def test_discrepancies_and_figure():
    from hashlib import sha256
    from benchmarks import pelee_p5_terrain_plot as fig

    levels = read(t.LEVELS)
    profiles = {(r["probe"], int(r["radius_m"]), r["method"]): r for r in levels}
    features = {(r["centre"], r["feature"]): r for r in read(t.FEATURES)}
    for q in src.centres():
        if q.site in ("194", "232"):
            for method in ("ground", "surface"):
                r = profiles[q.key, 500, method]
                assert int(r["n_height"]) > 0 and int(r["n_range"]) > 0
                assert int(r["n_joint"]) == 0
        if q.site == "229":
            for method in ("ground", "surface"):
                if q.mode == "map":
                    assert features[q.key, "river"]["name"] == "Rivière Capot"
                    assert profiles[q.key, 175, method]["n_height"] == "0"
                    assert 360 < float(profiles[q.key, 500, method]["first_joint_m"]) < 380
                else:
                    assert features[q.key, "river"]["name"] == "Rivière Rouge"
                    assert int(profiles[q.key, 50, method]["n_joint"]) > 0
                    assert float(profiles[q.key, 175, method]["min_m"]) > q.altitude
    assert sha256(fig.IMAGE.read_bytes()).hexdigest() == fig.DIGEST
