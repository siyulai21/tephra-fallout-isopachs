"""Verify decisions, arithmetic, archive completeness and the secondary shift analysis."""

import pytest

from benchmarks.wrapped_angular import volume_detection as v
from benchmarks.wrapped_angular.volume_detection_direct import replay


def test_tables_reproduction():
    tables = v.products()
    counts = {"stations": 576, "rings": 48, "coverage": 18, "shifts": 54, "profiled": 18, "common": 6}
    assert counts == {name: len(rows) for name, rows in tables.items()}
    for name, table in tables.items():
        assert v.verify(table, v.HERE / (name + ".csv")) < 1e-10

    def differences(name):
        return [r["binary"] - r["depth"] for r in tables[name] if r["mask"] == "outer"]

    assert min(differences("coverage")) > 1e-8
    assert [d > 1e-8 for d in differences("profiled")] == [True, True, False, False, False, False]
    assert min(r["reported"] for r in tables["common"]) > 0.52


def test_independent_laws():
    count, shifts, station, group, minimum = replay(order=128)
    assert (count, shifts) == (1728, 54)
    assert station < 1e-10 and max(group, minimum) < 1e-8


def test_missing_or_incorrect_row(tmp_path):
    trial = [{"layout": 1, "value": 0.25}, {"layout": 2, "value": 0.5}]
    path = tmp_path / "test.csv"
    for wrong in (trial[1:], trial[::-1], [*trial, *trial], [trial[0], dict(layout=2, value=0.501)]):
        path.write_bytes(v.encoded(wrong))
        with pytest.raises(ValueError):
            v.verify(trial, path)


def test_detection_chart():
    from xml.etree import ElementTree
    from benchmarks.wrapped_angular.volume_detection_figure import GOLD, TEAL, chart

    data = chart()
    assert (v.HERE / "information.svg").read_bytes() == data.encode()
    tree = ElementTree.fromstring(data)
    for color in (TEAL, GOLD):
        blocks = tree.findall(f".//{{*}}rect[@fill='{color}']")
        assert len(blocks) == 19  # legend and three panels with six rows each
        assert all(float(block.get("width")) > 0 for block in blocks)
