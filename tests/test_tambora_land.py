"""Exercise the geometric exclusions separately from the field decisions."""

from itertools import combinations
from math import asin, cos, pi, radians, sin, sqrt

import numpy as np
import pytest

from benchmarks import tambora_land as land, tambora_origins as origin
from benchmarks.tambora_archive import encode, km


def test_pair_checks_miss_the_joint_conflict():
    assert origin.land_limit() == (2.635, 2.647)
    failed = []
    for (a, (x, y, d)), (b, (u, v, e)) in combinations(origin.LAND.items(), 2):
        gap = km((x, y), (u, v))
        if gap < abs(d - e):
            failed.append((a, b))
        assert abs(d - e) - 1 < gap < d + e + 1
    assert failed == [("TB-093", "TB-108")]
    rows = list(origin.results())
    assert encode(rows) == (land.HERE / "origins.csv").read_bytes()
    for r in rows:
        assert 0 <= r["global_hi_km"] - r["global_lo_km"] < .02
        assert r["global_lo_km"] <= r["local_hi_km"]
        if r["group"] == "land":
            if r["omit"] == "TB-080" and r["mode"] != "fixed":
                assert r["margin_km"] > .4
            else:
                assert r["global_lo_km"] > 0


def test_spherical_control_without_proj():
    # Independently check the example inside the actual printed bins.
    def arc(x, y):
        a, b = map(radians, (-8.2378, y))
        h = sin((a - b) / 2)**2 + cos(a) * cos(b) * sin(radians(x - 118.0041) / 2)**2
        return 2 * 6371 * asin(sqrt(h))

    assert 0 < arc(118, -8.25) < 5
    for key, (x, y, d) in origin.TABLE.items():
        if key == "TB-080":
            continue
        width = .05 if key in ("T84-27", "T84-42") else .005
        values = [arc(x + dx * width, y + dy * .005) for dx in (-.99, .99) for dy in (-.99, .99)]
        assert min(values) < d + .45 and max(values) > d - .45


def test_opposite_shoreline_errors_and_pixel_edges(tmp_path):
    cells, heights = land.read_grids()
    rows = list(land.observations(cells, heights))
    assert encode(rows) == (land.HERE / "coast.csv").read_bytes()
    a, b, c, d, e = rows
    assert all(float(a[k]) > 0 == float(d[k]) for k in ("f_round_pct", "h_round_pct"))
    assert np.all(cells[:, 0, 120:240, 120:240] == 80)
    assert a["round_above_zero"] == 0 and d["round_above_2m"] == 20
    assert [r["centre_water_2020"] for r in rows] == [4, 0, 4, 4, 0]
    assert c["centre_m"] == "3.04"
    assert [r["round_both_terrestrial"] for r in rows] == [0, 13603, 6405, 147, 12032]
    bad = tmp_path / "changed.npz"
    bad.write_bytes(land.GRIDS.read_bytes()[:-1])
    with pytest.raises(ValueError, match="raster"):
        land.read_grids(bad)


def test_modern_land_and_distance_are_different_tests():
    cells, _ = land.read_grids()
    joint = list(land.joint_test(cells, (117.9968, -8.2189)))
    assert encode(joint) == (land.HERE / "joint.csv").read_bytes()
    a, b, c, d, e = joint
    assert a["round_cells"] == 0 < a["wider_example"]
    assert b["wider_working"] == b["wider_example"] == 0
    assert d["round_working"] == 0 and d["round_example"] == d["round_cells"] == 147
