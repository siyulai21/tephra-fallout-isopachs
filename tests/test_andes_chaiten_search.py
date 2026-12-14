"""Checks for ancillary Chaitén sources acquired after deposition-table work."""
import re

import pytest

from benchmarks.andes_chaiten import FOLDER, GEOD, VENT
from benchmarks.european_airfall import read_csv


SOURCE = FOLDER / "search"


def test_search_editions_and_versioned_geochemistry_archive():
    sources = read_csv(SOURCE / "originals.csv")
    assert {s["id"] for s in sources} == {"RB", "CA", "LE", "LT", "Q", "QD"}
    assert len({s["sha256"] for s in sources}) == len(sources) == 6
    assert all(s["locator"].startswith("https://") for s in sources)
    entries = read_csv(SOURCE / "alloway-files.csv")
    assert len(entries) == 6
    assert {re.search(r"SI Table (\d)", row["file"]).group(1) for row in entries} == set("123456")
    for row in sources + entries:
        assert int(row["bytes"]) > 0 and re.fullmatch("[a-f0-9]{64}", row["sha256"])


def test_collection_coordinates_do_not_resolve_sampling_depth():
    def degrees(text):
        d, m, s = map(float, text.split())
        return -d - m / 60 - s / 3600

    records = read_csv(SOURCE / "ruggieri.csv")
    assert len(records) == 4
    for row in records:
        az, _, metres = GEOD.inv(
            *VENT, degrees(row["longitude_W"]), degrees(row["latitude_S"])
        )
        assert az % 360 == pytest.approx(float(row["azimuth_deg"]), abs=0.00051)
        assert metres / 1000 == pytest.approx(float(row["km_WGS84"]), abs=0.00051)
        if row["id"] == "CHA-2R":
            assert row["pristine_printed"] == "no"
            assert metres / 1000 < 0.25 * float(row["km_printed"])
        else:
            assert row["pristine_printed"] == "yes"
            assert abs(metres / 1000 - float(row["km_printed"])) < 5
