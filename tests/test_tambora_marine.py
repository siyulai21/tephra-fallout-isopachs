"""Protect acquisition alternatives and the uninformative depth screen."""

from xml.etree import ElementTree

import pytest

from benchmarks import tambora_marine as marine
from benchmarks.tambora_archive import encode


def test_same_depth_can_belong_to_different_cores():
    marine.check_sites()
    forms = list(marine.compare_forms())
    assert encode(forms) == (marine.HERE / "forms.csv").read_bytes()
    same = [r["form"] for r in forms if r["sounder_minus_paper_m"] == 0]
    assert same == ["1-1780", "1-1781", "1-0304", "1-0320"]
    assert [r["form"] for r in forms if r["seconds_truncate"]] == [
        "1-1781", "1-0285", "1-0304", "1-0320"
    ]
    assert [r["form"] for r in forms if r["tenths_round"]] == ["1-0304"]
    assert marine.coordinate("091302", 10) == marine.F("9.22")
    assert marine.coordinate("091302", 60) != marine.F("9.22")


def test_pixel_centre_edges_and_original_tile(tmp_path):
    cells = marine.read_cells(marine.HERE / "depths.csv")
    assert len(cells) == 10968
    # Exact longitude edge, nearest ties go east. GDAL 3.10.3 bilinear checks.
    assert marine.centre(117.8, 4.46) == (1069.9, 3071.5)
    assert marine.sample(cells, (117.8, 4.46)) == (1867, 1875.45)
    assert marine.sample(cells, (118.8, 4.46)) == (1765, 1780.1)
    assert marine.sample(cells, marine.CONTROLS["5-CTD"][:2]) == (1701, 1695.25)
    path = tmp_path / "subset.csv"
    path.write_bytes((marine.HERE / "depths.csv").read_bytes()[:-1])
    with pytest.raises(ValueError, match="Changed ETOPO"):
        marine.read_cells(path)
    with pytest.raises(ValueError, match="original ETOPO"):
        list(marine.extract(path))


def test_require_a_positive_control_and_separation_beyond_rounding():
    cells = marine.read_cells(marine.HERE / "depths.csv")
    ranges = marine.calculate(cells)
    assert ranges["supplied"] == [(1077, 1895), (914, 2096), (444, 2116)]
    assert ranges["table"] == [(1865, 1975), (1841, 1978), (1793, 1997)]
    assert marine.screen(ranges, 0, 1) == "inconclusive"
    assert marine.screen(ranges, 314.75, 2) == "inconclusive"
    svg = marine.figure(ranges)
    assert svg == (marine.HERE / "longitude.svg").read_bytes()
    assert ElementTree.fromstring(svg).tag == "{http://www.w3.org/2000/svg}svg"
    ranges["supplied"] = [(1300, 1753)] * 3
    assert marine.screen(ranges, 200, 1) == "supplied disfavoured"
    assert marine.screen(ranges, 201, 1) == "inconclusive"  # contact at endpoint
    ranges["table"] = [(1200, 1500), (1200, 2000), (1200, 2200)]
    assert marine.screen(ranges, 200, 1) == "inconclusive"


def test_travel_depends_on_which_label_locates_the_vessel():
    west = marine.motion(117.8, 4.46)
    east = marine.motion(118.8, 4.46)
    assert marine.knots(1.852, 60) == pytest.approx(1)
    assert west == pytest.approx((24.449, 14.402, 10.165, 4.169), abs=0.001)
    assert east == pytest.approx((87.048, 51.275, 46.546, 14.843), abs=0.001)
    assert 14 < east[3] < 15 < east[2] < east[1]
    assert west[2] < 14 < west[1]
