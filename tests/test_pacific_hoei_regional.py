"""Test regional registration independently of the local station transform."""
from collections import Counter

from benchmarks.european_airfall import read_csv
from benchmarks import pacific_hoei_regional as regional


def rows(name):
    return read_csv(regional.OUTPUT/(name+".csv"))


def test_regional_offline_replay_and_marks():
    for path, data in regional.build().items():
        assert path.read_bytes() == data
    water = rows("coastlines")
    assert Counter(r["datum"] for r in water) == {"Tokyo": 63, "WGS84": 63}
    medians = {(r["sector"], r["datum"]): float(r["median_m"]) for r in rows("sectors")}
    assert medians["Sagami", "Tokyo"] < medians["Sagami", "WGS84"]
    assert medians["Kujukuri", "Tokyo"] > medians["Kujukuri", "WGS84"]
    assert min(medians["Kasumigaura", ref] for ref in ("Tokyo", "WGS84")) > 1200


def test_regional_aliases_are_distinct_from_equal_measurements():
    district = {r["id"]: r for r in read_csv(regional.PLACES)}
    assert len(district) == 38
    assert district["R015"]["area"] != district["R014"]["area"] == district["K74"]["area"]
    assert district["R012"]["area"] == district["K77"]["area"]
    records = rows("comparisons")
    assert set(r["mark"] for r in records) == {f"R{i:03}" for i in range(1, 26)}
    assert min(Counter(r["mark"] for r in records).values()) == 4
    nearest = {r["mark"]: r for r in records if r["rank"] == "1"}
    assert nearest["R009"]["key"] == nearest["R010"]["key"] == "75"
    assert nearest["R012"]["key"] == "70" and nearest["R013"]["key"] == "77"
    assert nearest["R012"]["reading"] == nearest["R013"]["reading"] == "2"
    assert nearest["R013"]["a_kml"] == "+"
    assert nearest["R014"]["reading"] == "2" and nearest["R014"]["a_kml"] == "3"
    assert nearest["R025"]["reading"] == "+" and nearest["R025"]["maximum_mm"] == "0.5"
    assert float(nearest["R008"]["separation_m"]) > 6700
