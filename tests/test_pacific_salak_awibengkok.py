"""Prevent a geotechnical maximum or a later breccia from becoming a primary fallout measurement."""
import csv
from io import StringIO

import numpy as np
import pytest

from benchmarks import pacific_salak_awibengkok as a


@pytest.fixture(scope="module")
def derived():
    files = a.output()
    a.save(a.OUTPUT, files, True)
    return {k[:-4]:list(csv.DictReader(StringIO(v.decode()))) for k, v in files.items() if k.endswith(".csv")}


def test_boreholes_measure_yellow_material_only(derived):
    logs = derived["logs"]
    assert [r["log"] for r in logs] == ["BH-01", "BH-02", "BH-03"]
    assert [float(r["yellow_m"]) for r in logs] == pytest.approx(np.array([53, 9, 20.5])*70/283, abs=.005)
    assert all(float(r["short_m"]) < float(r["yellow_m"]) < float(r["long_m"]) for r in logs)
    assert {r["decision"] for r in logs} == {"engineering-only"}
    assert not any("station" in r or "thickness" in r for r in logs)


def test_reject_wrong_edition_and_terrain_peak(tmp_path):
    first = a.read_csv(a.INPUT / "papers.csv")[0]
    (tmp_path / first["file"]).write_bytes(b"test")
    with pytest.raises(ValueError, match="Wrong edition"):
        a.publications(tmp_path)
    rows = a.read_csv(a.INPUT / "terrain.csv")
    rows[3]["dy"] = str(int(rows[3]["dy"]) + 1)
    with pytest.raises(ValueError, match="Terrain search"):
        a.controls(rows)


def test_gross_peak_is_visible_in_both_block_exclusions(derived):
    cuts = derived["terrain"]
    assert [int(r["retained"]) for r in cuts[:2]] == [36, 35]
    assert sum(int(r["n"]) for r in cuts[2:]) == 2*36
    assert {r["block"] for r in cuts[2:] if int(r["gross"])} == {"north", "east"}
    assert max(float(r["rms_all_m"]) for r in cuts[2:]) > 90.
    assert max(float(r["rms_screened_m"]) for r in cuts[2:]) < 21.
    # The window search is 16 px beyond each outer edge and the split has a full guard strip.
    assert min(98, 81) > 2*16
    altered = a.controls()
    altered[altered[:, 0] < 3, 4:] = 8
    summary, _, models = a.validate_terrain(altered)
    assert next(r for r in summary if r["block"] == "north")["rms_screened_m"] == ""
    assert np.array_equal(models["north"], a.validate_terrain(a.controls())[2]["north"])


def test_projection_into_utm_inverts_page_vertical():
    src = np.array([[4., 8.], [3., 5.], [10., 1.], [3., 22.]])
    target = (np.array([684000., 9252000.]) + src @ np.array([[36., -4.], [-4., -36.]]))
    assert np.allclose(a.design(src) @ a.similarity(src, target), target, rtol=0., atol=1.e-7)


def test_vent_bounds_and_independent_landmarks(derived):
    links = [r for r in derived["crosswalk"] if r["method"] == "probable"]
    assert {r["landmark"] for r in links if r["used"] == "True"} == {"4", "5", "7", "11", "14"}
    assert all(r["landmark"] != "1" for r in links)
    assert max(float(r["withheld_m"]) for r in links if r["used"] == "True") < 51.
    assert max(float(r["withheld_m"]) for r in links) > 180.
    rows = derived["transfer"]
    assert len(rows) == 8*4*4
    assert all(2000 < float(r["segment_length_m"]) < 2080 for r in rows)
    assert all(270 < float(r["segment_to_cibeureum_m"]) < 304 for r in rows)
    mid = [r for r in rows if r["feature"] == "midpoint"]
    assert all(275 < float(r["cibeureum_m"]) < 310 and float(r["southwest_m"]) > 7400 for r in mid)
    assert all(float(r["cibeureum_m"]) < 80 for r in rows if r["feature"] == "thermal-group")


def test_matching_a_locality_does_not_identify_the_borehole(derived):
    assert [r["figure"] for r in derived["boxes"]] == ["2", "3"]
    rows = [r for r in derived["separations"] if r["marker"] in ("A061", "A062")]
    assert len(rows) == 2*8*2
    assert max(float(r["to_2010_label_m"]) for r in rows) < 90.
    assert min(float(r["to_2013_window_m"]) for r in rows) > 300.
