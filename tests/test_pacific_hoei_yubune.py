import json

import pytest

from benchmarks.pacific_hoei_yubune import OUT, build, compare, depths, load, ordinate, position


def test_yubune_grid_identity_and_neighbour_screen():
    tr, reversed_order = position(load())
    assert (tr["easting_m"], tr["northing_m"]) == (43167.93, -69662.67)
    assert tr["from_site_m"] < 75 and reversed_order["from_site_m"] > 159000
    neighbours = compare(tr)
    assert [(p["station"], p["distance_m"]) for p in neighbours[:3]] == [
        ("B107", 671.0), ("B023", 707.0), ("37", 748.3)]


def test_yubune_preserved_group_graphic_only():
    a = load()["fig18"]
    with pytest.raises(ValueError):
        ordinate(122, a["base_curves_0"])
    assert ordinate(200.631, a["top_curves_1"]) == pytest.approx(450.725)
    rows = depths(a)
    assert len(rows) == 76
    assert all(7 < r["inner_strokes_cm"] < r["thickness_cm"] < r["outer_strokes_cm"] < 9
               for r in rows)
    files = build(load())
    assert files == {k: (OUT/k).read_bytes() for k in files}
    summary = json.loads(files["provenance.json"])
    assert summary["layer"] == "V, Ho-I undivided"
    assert (summary["min_cm"], summary["max_cm"]) == (7.6691, 8.106)
