"""Protect the site labels, spatial tests and independent age comparisons."""
from io import BytesIO
import json
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks import andes_reclus_benitez as geo
from benchmarks import andes_reclus_benitez_core as core
from benchmarks import andes_reclus_maps as maps
from benchmarks import andes_reclus_openings as gaps
from benchmarks import andes_reclus_patice as patice


def test_direct_positions_and_inverse_arrow_reading():
    p, z = geo.points()
    assert p["M21"] == pytest.approx([-72-35/60-10.24/3600, -51-33/60-40.45/3600])
    assert p["S11"] == pytest.approx([-72.580862999, -51.556757861], abs=1.e-9)
    _, pairs, arrows = geo.positions(p, z)
    assert [r["metres"] for r in pairs] == [163.52, 619.76, 457.52]
    assert [r["min_vector_error_px"] for r in arrows] == [48.757, 34.703, 17.399]
    # 100 px north. 4 px possible scale change plus up to 10 px of tip error.
    assert geo.reading((0, 100), 100, 358, 4000)["reading_suffices"]
    assert geo.reading((0, 114), 100, 0, 4000)["reading_suffices"]
    assert geo.reading((0, 115), 100, 0, 4000)["min_vector_error_px"] == 1
    assert not geo.reading((100, 0), 100, 0, 4000)["reading_suffices"]


def test_minimum_ridge_and_edge_flags():
    z = np.full((5, 5), 12.)
    z[1, 1], z[2, 2], z[3, 3] = (1, 2, 0)
    z[1, 2], z[2, 3] = 9, 6
    mask = np.ones(z.shape, bool)
    a, b = (1, 1), (3, 3)
    assert geo.surface_link(z, mask, a, b, 8) == (2., False)
    assert geo.surface_link(z, mask, a, b, 4) == (9., False)
    z[0, 1] = 3
    assert geo.surface_link(z, mask, a, b, 4) == (9., True)
    z[2, 2] = np.nan
    with pytest.raises(ValueError, match="missing topography"):
        geo.surface_link(z, mask, a, b, 4)
    with pytest.raises(ValueError, match="Disconnected"):
        geo.surface_link(np.ones_like(z), np.eye(5, dtype=bool), a, b, 4)


def test_centre_and_containing_pixel_conventions():
    xyz = (.19, -.18)
    point = geo.Grid("posts", 5, 5, 0, 0, 10, 10, False, (1, 1, 3, 3))
    area = geo.Grid("classes", 5, 5, 0, 0, 10, 10, True, (1, 1, 3, 3))
    assert point.point(xyz) == (1, 1)
    assert area.point(xyz) == (0, 0)
    assert [x[0, 0] for x in area.centres()] == pytest.approx([.15, -.15])
    assert [x[0, 0] for x in point.centres()] == pytest.approx([.1, -.1])


def test_true_geodesic_gap_against_brute_force():
    first = np.array([[179.99, -51.55], [-179., -51.54], [-177., -51.6]])
    second = np.array([[-171., -52.], [-179.99, -51.54]])
    candidates = [(geo.GEOD.inv(*p, *q)[2], i, j)
                  for i, p in enumerate(first) for j, q in enumerate(second)]
    assert gaps.nearest(first, second) == pytest.approx(min(candidates))


def test_terrain_and_land_cover_outputs():
    geo.run()
    links = geo.dc.read_csv(geo.OUT/"connections.csv")
    assert len(links) == 12
    assert max(float(r[k]) for r in links if r["grid"] == "GLO30"
               for k in ("above_first_m", "above_second_m")) == .7
    assert sum(int(r["reaches_edge"]) for r in links) == 2
    openings = geo.dc.read_csv(geo.OUT/"openings.csv")
    assert len(openings) == 48
    assert all(int(r["shared"]) == int(r["second"] == "PATICE" and r["sampling"] == "within30")
               for r in openings)
    rows = gaps.run()
    assert len(rows) == 16
    assert {(r["year"], r["gap_centres_m"]) for r in rows} == {("WC20", 11.56), ("WC21", 41.5)}
    maps.run()
    assert ElementTree.parse(maps.OUT).getroot().tag.endswith("}svg")


def test_physical_core_age_model_and_inherited_anchor(monkeypatch):
    core.run()
    table, omissions, ticks = core.inputs()
    roles = {r["key"]: core.sample(r) for r in table}
    assert roles[core.UPPER].direction == "older"
    assert roles[core.LOWER].direction == "younger"
    assert roles["Reclus"].direction == ""
    assert all(roles[k].role == "excluded" for k in core.OMITTED)
    assert [core.adjusted(d, omissions) for d in (956, 1011, 1034, 1046)] == [785, 814, 814, 814]
    diffs = [r["printed_minus_expected_cm"] for r in core.correction(table, omissions)]
    assert diffs == [0]*5 + ["", ""] + [0, 0, 1, 1, 1]
    assert core.figure_check(ticks, None)["width_cm"] == 22.85
    with pytest.raises(ValueError, match="internal assay"):
        core.sample(dict(table[0], depth_cm="1020"))
    read = core.ages.read_csv
    corrupt = [table[1], *table[1:]]
    monkeypatch.setattr(core.ages, "read_csv", lambda p: corrupt if p.name == "M21-T1.csv" else read(p))
    with pytest.raises(ValueError, match="inherited"):
        core.inputs()


def test_calibrated_tails_and_signed_interpretations():
    rows = geo.dc.read_csv(geo.OUT/"calibrations.csv")
    ends = [int(r[k]) for r in rows for k in ("first_minus_reported", "last_minus_reported") if r[k]]
    assert len(ends) == 20 and max(map(abs, ends)) == 1
    ordered = {r["key"]: r for r in geo.dc.read_csv(geo.OUT/"ordering.csv")}
    assert len(ordered) == 11 and "Reclus" not in ordered
    assert float(ordered[core.UPPER]["at_14900"]) == pytest.approx(.765029915)
    assert float(ordered[core.LOWER]["at_14900"]) == 1.
    shifts = geo.dc.read_csv(geo.OUT/"shifts.csv")
    assert len(shifts) == 12
    assert {r["key"] for r in shifts} == {core.UPPER, core.LOWER}
    limits = geo.dc.read_csv(geo.OUT/"alignments.csv")
    assert {r["hypothesis"] for r in limits if "14900" not in r["candidates"]} == {"M21 and upper VB"}
    meta = json.loads((geo.OUT/"numerical.json").read_text())
    assert meta["curve_sha256"] == "e214d987bc4dbddfbc91c0aca4573a71db22a17c93d8bc55fa609bb58ae39b0d"


def test_patice_reads_sheet_link_and_rich_text():
    # An independent synthetic sparse workbook. The desired sheet is not sheet1.
    stream = BytesIO()
    with ZipFile(stream, "w") as book:
        book.writestr("xl/workbook.xml", '<workbook xmlns:r="rel"><sheet name="obs" r:id="abc"/></workbook>')
        book.writestr("xl/_rels/workbook.xml.rels",
                      '<Relationships><Relationship Id="abc" Target="worksheets/s.xml"/></Relationships>')
        book.writestr("xl/sharedStrings.xml", "<sst><si><r><t>A</t></r><r><t>B</t></r></si></sst>")
        book.writestr("xl/worksheets/s.xml",
                      '<sheet><row r="596"><c t="s" r="L596"><v>0</v></c>'
                      '<c r="X596"><v>208</v></c></row></sheet>')
    with ZipFile(stream) as book:
        assert list(patice.rows(book, "obs")) == [(596, {"L": "AB", "X": "208"})]
