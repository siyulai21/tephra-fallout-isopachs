"""Test the source geometry and prevent turning a clipped area into a field datum."""
from math import isclose, pi, sqrt

import pytest
from shapely import Polygon

from benchmarks import andes_reclus_area as record


@pytest.mark.parametrize("reader", ("a", "b"))
def test_shoelace_matches_each_trace(reader):
    outer = dict(record.traces(reader))
    assert list(outer) == [40, 15, 5]
    assert [len(x.exterior.coords)-1 for x in outer.values()] == (
        [29, 46, 62] if reader == "a" else [24, 32, 44])
    for ring in outer.values():
        xy = list(ring.exterior.coords)
        area = abs(sum(x*y1-y*x1 for (x, y), (x1, y1) in zip(xy, xy[1:])))/2
        assert area == pytest.approx(ring.area)
        assert isclose(record.roots(ring)["polygon"]**2, area, rel_tol=1e-12)


def test_full_and_half_axes_are_length_transforms():
    shape = Polygon([(0, 0), (6, 0), (6, 2), (0, 2)])
    values = record.roots(shape)
    assert values == pytest.approx(dict(polygon=sqrt(12), ellipse=sqrt(3*pi),
                                         ellipse_without_pi=sqrt(3), half_polygon=sqrt(3)))
    assert record.extremes(500, (0, 1000)) == pytest.approx((.496, .504))


@pytest.mark.parametrize("reader", ("a", "b"))
def test_readers_keep_discrepant_open_level_and_reject_common_scale(reader):
    graph = [r for r in record.graph() if r["reader"] == reader]
    assert [r["label_cm"] for r in graph] == [40, 15, 5, 3]
    assert [r["label_in_height_range"] for r in graph] == [True, True, True, False]
    assert graph[-1]["height_lo_cm"] > 3
    pairs, checks = record.geography()
    assert len(pairs) == 15 and len(checks["all"]["all_residuals_km"]) == 6
    assert 1.6 < checks["all"]["area_root_km_px"] < 1.8
    rows = [r for r in record.audit() if r["reader"] == reader]
    assert len(rows) == 12
    assert {r["label_cm"] for r in rows} == {40, 15, 5}
    shapes = {r["label_cm"]: r for r in rows if r["formula"] == "polygon"}
    assert shapes[15]["factor_hi"] < shapes[5]["factor_lo"]
    assert all(r["root_lo_km"] > r["graph_km"] and not r["uncertainty_overlap"]
               for r in rows if r["formula"] in ("polygon", "ellipse"))
    assert all(not r["uncertainty_overlap"] for r in rows if r["label_cm"] == 5)
    assert shapes[15]["area_over_graph"] > 4


def test_unrecognized_pdf_fails_before_decoding(tmp_path):
    path = tmp_path/"different.pdf"
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="2011 journal PDF"):
        record.audit(paper=path)
