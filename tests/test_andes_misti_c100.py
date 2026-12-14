"""C100 location discrepancies and compositional controls."""
from collections import Counter
import math

import numpy as np
import pytest

from benchmarks import andes_misti_c100 as st
from benchmarks import andes_misti_chemistry as ch
from benchmarks import andes_misti_geometry as geo


def test_attachments_and_receipts():
    st.run()
    reg = geo.read(st.OUT/"laboratory.csv")
    links = st.attach(reg)
    assert len(reg) == len({r["code"] for r in reg}) == 64
    assert Counter(r["status"] for r in links) == {
        "same_code": 31, "translated_prefix_or_padding": 32,
        "different_year_no_code_match": 1, "no_assay_in_annex": 109}
    assert len({r["log_code"] for r in links}) == 173
    assert st.translated("33t-MIS-VR22-038C") == ch.SE
    assert st.translated("MIS-VR22-29C") == "33t-MST-R22-029C"
    assert st.translated("MIS-VR22-021A") != "MIS-VR21-021A"
    tags = {r["log_code"]: r for r in links}
    assert tags[ch.SW]["code"] == ch.SW
    assert tags["MIS-VR21-012A"]["code"] == ""
    assert tags["MIS-VR22-035E"]["code"] == ""
    assert tags["33t-MIS-VR22-041C"]["code"] == ""


def test_map_reveals_header_and_other_conflicts():
    pts = {r["alternative"]: r for r in geo.read(st.OUT/"positions.csv") if r["datum"] == "WGS84"}
    assert len(pts) == 40
    bad = {k for k, r in pts.items() if r["source"] == "header"
           and float(r["grid_residual_m"]) > 16}
    assert bad == {"L01-0", "L16-0"}
    assert 4660 < float(pts["L01-0"]["same_datum_m"]) < 4670
    assert float(pts["L01-2"]["same_datum_m"]) < 4
    assert "2.2" in pts["L01-2"]["table_columns"]
    assert float(pts["L16-1"]["grid_residual_m"]) > 830
    assert float(pts["L15-1"]["same_datum_m"]) > 75000
    heights = geo.read(st.OUT/"height-check.csv")
    assert len(heights) == 80
    far, = (r for r in heights if r["alternative"] == "L15-1" and r["datum"] == "WGS84")
    for key in geo.LAYERS:
        assert float(far[key+"_gap_250_m"]) > 1150
        med = {d: np.median([abs(float(r[key+"_difference_m"])) for r in heights
                             if r["datum"] == d and r["source"] == "header"]) for d in st.DATUMS}
        assert med["WGS84"] < 9 and med["PSAD56"] > 49


def test_post_selection_and_interpolation():
    x, y = np.meshgrid(np.arange(50.), np.arange(50.))
    surface = (-72, -16, x+2*y+2800, 3600)
    s = st.terrain(surface, -72+21.5/3600, -16-20.25/3600)
    assert s["centre_m"] == pytest.approx(2862)
    assert s["low_250_m"] < s["low_100_m"] < s["centre_m"]
    assert s["high_250_m"] > s["high_100_m"] > s["centre_m"]
    with pytest.raises(ValueError):
        st.terrain(surface, -72, -16)


def test_neighbours_preserve_alternative_placements():
    rows = geo.read(st.OUT/"proximity.csv")
    ids = lambda ref: {r["id"] for r in rows if r["alternative"] == "L01-2"
                       and r["datum"] == "WGS84" and r["source"] == ref and int(r["within_75"])}
    assert ids("H23_nominal") == set()
    assert ids("H23_terrain") == {"H05"}
    same = [r for r in rows if r["alternative"] == "L08-0" and r["datum"] == "WGS84"
            and r["source"] == "H23_dated"]
    assert len(same) == 3 and {r["m"] for r in same} == {"111.99"}


def test_chemistry_scale_and_rounding():
    a = np.array([2., 5., 7.])
    b = np.array([1., 7., 4.])
    assert ch.distance(ch.clr(a), ch.clr(b)) == pytest.approx(
        ch.distance(ch.clr(a*3), ch.clr(b*9)))
    test = ch.ratio_range(["2.0", "1.0"], ["1.0", "2.0"], rounding=False)
    assert test == pytest.approx((1/3, 0, 1, 0, 0))
    tol, *_ = ch.ratio_range(["2.0", "1.0"], ["1.0", "2.0"], rounding=True)
    assert tol == pytest.approx((1.95-1.05)/(1.95+1.05))
    assert ch.ratio_range(["1.2", "2.4"], ["3", "6"], rounding=True)[0] == 0
    assert not ch.allowed("<2") and not ch.allowed("") and not ch.allowed("0")
    assert math.isclose(ch.IRON, 1.111345, abs_tol=2e-6)


def test_chemistry_panel_integrity():
    ch.run()
    papers = ch.published()
    assert len(ch.by_field(papers[:9])) == 6
    assert len(ch.prepared(papers, ch.Comparison("x", ch.TRACE), "ICP")[0]) == 1
    assert len(ch.prepared(papers, ch.Comparison("x", ch.TRACE), "primary")[0]) == 9
    assert len(ch.prepared(papers, ch.Comparison("x", ch.MAJOR), "primary")[0]) == 11
    measures = {r["study"]: r for r in geo.read(ch.OUT/"reference.csv")
                if r["scenario"] == "equal_field"}
    assert len(measures) == 31
    assert measures["immobile"]["se_rank"] == "1"
    assert measures["major"]["first"].endswith("-038B")
    assert measures["trace"]["count"] == "53"
    assert measures["no_alkalis_Mn_P"]["sw_rank"] == "2"
    exclusions = [r for r in geo.read(ch.OUT/"excluded.csv")
                  if r["lab"] == "INGEMMET" and r["study"] == "trace"]
    assert len(exclusions) == 11 and all(r["reason"] == "Rb=<2" for r in exclusions)


def test_named_sections_and_contacts():
    """Keep named and unnamed intervals apart and preserve the log 8 conflict."""
    rows = geo.read(st.SRC/"sections.csv")
    labels = {r["log_no"]: r["map_id"] for r in geo.read(st.SRC/"marks.csv")}
    samples = {r["log_code"]: r["log_no"] for r in geo.read(st.OUT/"attachments.csv")}
    pts = {r["alternative"]: r for r in geo.read(st.OUT/"positions.csv") if r["datum"] == "WGS84"}
    assert [int(r["log_no"]) for r in rows] == list(range(1, 21))
    assert {r["log_no"]: r["map_id"] for r in rows} == labels
    totals = {}
    for r in rows:
        log = r["log_no"]
        alt = r["alternative"]
        if alt:
            assert pts[alt]["log_no"] == log
        for code in r["sample_strings"].split():
            assert samples[code] == log
        if not r["layer"]:
            assert not any(r[key] for key in ("total_cm", "parts_top_down_cm", "sample_strings"))
            continue
        totals[alt] = (r["layer"], int(r["total_cm"]), sum(map(int, r["parts_top_down_cm"].split())))
    assert totals == {
        "L01-2": ("Sacarosa", 97, 97), "L07-0": ("Sacarosa", 110, 110),
        "L08-0": ("Sacarosa", 101, 94), "L12-0": ("Granular", 29, 29),
        "L13-0": ("Granular", 33, 33),
    }
