"""Keep analytical windows, station groups and geographic alternatives distinct."""
import json
from struct import pack_into
from xml.etree import ElementTree as et

import numpy as np
import pytest

from benchmarks import andes_reclus_basins as b
from benchmarks import andes_reclus_stern as s
from benchmarks import andes_reclus_stern_grids as grids
from benchmarks import andes_reclus_stern_ledger as ledger
from benchmarks import andes_reclus_stern_patice as p


def test_one_occurrence_per_section_not_per_assay():
    assert ledger.run() == (16, 15)
    rows, windows = ledger.sections()
    assert len(windows) == 10
    cases = {r["record"]: r for r in rows}
    assert cases["LD"]["assays"] == 4
    assert cases["LD"]["sum_of_sample_windows_cm"] == 33
    assert cases["LD"]["Table2_cm"] == "37"
    assert cases["CV"]["Table2_cm"] == "37" and cases["CV"]["prose_cm"] == ">40"
    assert cases["VB-lower"]["Table2_cm"] == ">40"
    assert cases["VB-upper"]["status"] == "exclude"
    assert cases["SE"]["sum_of_sample_windows_cm"] == 17
    assert cases["DH"]["assays"] == cases["AQ"]["assays"] == 0
    assert cases["LG"]["Table2_cm"] == "-" and not cases["LG"]["key_for_context"]
    assert cases["PD"]["status"] == "hold-position"


def test_invalid_dms_and_profile_do_not_define_a_bed_estimate():
    a = ledger.distances()
    assert a["decimal_degrees"] == 7.19
    assert min(a["carried_seconds"], a["decimal_minutes"]) > 48000
    cross = np.array([255, 20, 60, 248, 4, 4, 4])
    assert ledger.contact(cross, 0, len(cross), 128) == 1.5
    with pytest.raises(ValueError):
        ledger.contact(cross, 3, len(cross), 128)
    profile = ledger.profile(s.dc.read_csv(s.SRC/"Q5-widths.csv"))
    assert profile["infer_point_thickness"] is False
    for row in profile["traces"]:
        if row["metric"] == "ash_px":
            assert 18 < row["min_median_max_cm"][0] < row["min_median_max_cm"][2] < 22
        if row["metric"] == "ash_plus_clay_px":
            assert row["min_median_max_cm"][0] > 195-168


def test_zone_easting_and_place_reference_sensitivity():
    sites = s.anchors()
    assert sites["JA-19"].xy[0]-sites["JA"].xy[0] == pytest.approx(6)
    assert sites["JA-19"].xy[1] == pytest.approx(sites["JA"].xy[1])
    assert s.displace(sites["PD"].xy, sites["PD-P"].xy)[0] == pytest.approx(9445.19, abs=.01)
    edits = s.alterations()
    assert len(edits) == 54+4
    assert "067387" in edits and "667387" not in edits
    assert edits["676387"] == ["swap 2 3"]
    candidates, rows = s.digit_checks(sites)
    assert len(candidates) == 43 and len(rows) == 58
    assert all(r.y == 4257560 for r in candidates.values())
    assert grids.run() == (63, 90)
    result = s.dc.read_csv(s.OUT/"dumestre.csv")
    assert len(result) == 2*(len(candidates)+2)
    assert {(r["key"], r["ref"]) for r in result if r["nominal"] == "1"} == {
        ("PD-676387", "PN"), ("PD-676387", "PN-INE"), ("PD-P", "PN-INE")}
    assert {r["key"] for r in result if r["double_angle_and_height"] == "1"} == {
        "PD-676387", "PD-677387", "PD-663387", "PD-663787", "PD-P"}
    assert grids.test_limits(13, 210, 87, True) == (1, 1)
    assert grids.test_limits(7, 150, 67, False) == (0, 0)


def test_elevation_posts_cover_cells_and_missing_ocean():
    glo = grids.Profile("GLO30", 2400, 3600, 1, 1, 1)
    wc = grids.Profile("WC20", 12000, 12000, 1, 1, 3)
    loc = -75, -51
    assert [z[1, 1] for z in glo.centres(loc)] == list(loc)
    assert [z[1, 1] for z in wc.centres(loc)] == pytest.approx([-75+.5/12000, -51-.5/12000])
    blocks = dict(wc.rectangles(loc))
    assert blocks["WC20", -75, -54] == (0, 0, 1, 1, 2, 2)
    assert blocks["WC20", -78, -51] == (35999, 35999, 0, 0, 1, 1)
    assert sum(w*h for _, _, _, _, w, h in blocks.values()) == 9
    with pytest.raises(ValueError, match="Clipped"):
        grids.full_disk(glo.distances(loc), 100)
    with np.load(grids.WINDOWS) as z:
        idx = {k:i for i, k in enumerate(z["keys"])}
        assert np.isnan(z["GLO90"][idx["JA"]]).all()
        assert not np.any(z["WC20"][idx["JA"]])
        assert np.all(z["WC21"][idx["PD"]] == 80)
        assert z["GLO30"][idx["PD"], 5, 5] == 0
        assert 78 < z["GLO30"][idx["PD-P"], 5, 5] < 79


def test_patice_shapefile_and_lineage():
    data = bytearray(128)
    pack_into(">i", data, 0, 9994)
    pack_into(">i", data, 24, 64)
    pack_into("<ii", data, 28, 1000, 1)
    pack_into(">ii", data, 100, 1, 10)
    pack_into("<idd", data, 108, 1, 200., 500.)
    assert list(p.coordinates(data, 1)) == [(200., 500.)]
    data[103] = 2
    with pytest.raises(ValueError, match="order"):
        list(p.coordinates(data, 1))
    assert p.lineage(b"<X><Process>noop</Process><Process>CalculateField Altitude_masl "
                     b"[GDEM_Altitude]</Process></X>") == [2]
    row = json.loads((s.OUT/p.OUTPUT).read_bytes())
    assert row["records"] == 11 and row["positions"] == 6
    assert all(row["identical_projected_positions"].values())
    assert row["pairs_with_distinct_first_core_labels"] == ["594-595", "599-600"]
    assert row["operation_scope_known"] is False
    assert row["max_UTM_delta_m"] < 1e-6
    assert [r["row"] for r in s.dc.read_csv(s.OUT/"core-identity.csv")
            if r["same_label_T2"] == "1"] == ["599"]


def test_area_midpoints_and_minimum_links():
    dx = dy = 12000
    for y in (-52, 0, 63):
        v = .5/dy
        ref, _ = s.GEOD.polygon_area_perimeter([0, 1/dx, 1/dx, 0], [y-v, y-v, y+v, y+v])
        assert b.cell_area(y, dx, dy) == pytest.approx(ref, rel=1e-8)
    inside = np.ones((7, 7), dtype=bool)
    left = np.zeros_like(inside)
    left[1, 1] = True
    right = np.zeros_like(inside)
    right[3, 2] = True
    assert b.bridge_count(inside, left | right, left, right, 4) == 2
    assert b.bridge_count(inside, left | right, left, right, 8) == 1
    assert b.bridge_count(inside, inside, left, right, 4) == 0
    water = left | right
    water[1, 2] = True
    assert b.bridge_count(inside, water, left, right, 4) == 1
    # Access to the edge through a diagonal gap changes the required water level.
    z = np.full((7, 7), 20.)
    np.fill_diagonal(z, 8.)
    z[3, 3] = 5.
    assert b.edge_level(z, inside, (3, 3), 4) == 20
    assert b.edge_level(z, inside, (3, 3), 8) == 8


def test_basin_gap_and_route_reference():
    sites, dry, groups = b.site_groups()
    arrays = b.windows(None, dry, groups, False)
    j = list(groups).index("LD")
    assert arrays["WC20"][j, 201:205, 558].tolist() == [80, 80, 80, 80]
    assert arrays["WC21"][j, 201:205, 558].tolist() == [80, 60, 60, 80]
    spec = b.SPEC[3]
    xy = groups["LD"].xy
    args = spec, arrays["WC21"][j], xy, sites["LD"].xy, sites["LD-P"].xy, b.square(spec, xy, 2500)
    assert [r["edits"] for r in b.gap_test(*args)] == [2, 2]
    assert [r["nearest_linked_m"] for r in b.lake(*args)] == [1935.91, 1935.91]
    assert b.crossings(sites["PN"].xy, sites["PD"].xy, 10)["ocean_midpoints"] == 640
    assert b.crossings(sites["PN-INE"].xy, sites["PD-P"].xy, 50)["ocean_midpoints"] == 0
    for name in ("dumestre.svg", "lakes.svg"):
        document = et.parse(b.OUT/name)
        assert document.getroot().tag.endswith("}svg")
        assert "WorldCover" in "".join(document.getroot().itertext())
