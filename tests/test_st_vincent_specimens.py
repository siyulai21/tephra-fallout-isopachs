"""Coverage, unit arithmetic, specimen identities and preservation-only controls."""
import json
from math import dist

import pytest
from pyproj import Transformer

from benchmarks import st_vincent_specimens as sp


def test_locations_are_not_field_depths():
    data = sp.run()
    table, rows = sp.inputs()
    points = sp.coordinates(rows)
    assert len(table) == 16 and len(rows) == 17 and len(points) == 12
    assert {r["id"] for r in rows} - points.keys() == {"GE", "GT", "HE2", "HG11", "H2"}
    assert not any("Thickness" in r or "value_cm" in r for r in rows)
    assert points["Filter25"] == points["Filter24"] == points["TestAsh"] == points["Dust20"]
    assert points["CV-South"] == pytest.approx((-17-52.934/60, 28+36.067/60))
    assert data["hornby"]["HE2"]["interpreted_excel"] == "2021-04-15"
    assert data["hornby"]["HG11"]["interpreted_excel"] == "2021-05-22"
    assert [data["hornby"][k]["year"] for k in ("HE2", "HG11")] == [2010, 2011]
    assert data["olsson_ids"] == list(range(1, 9)) and data["olsson_4_5_km"] == [81.17, 79.42]
    assert data["iceland"]["Ey2010"]["minimum_filter_km"] > 40
    assert max(data["iceland"]["G2011"]["radius_from_FG_km"]) < 54
    assert len(set(item["compressed_sha256"] for item in data["LP11_images"])) == 2


def test_independent_three_dimensional_separations():
    """Straight chords on the ellipsoid, within ~1 cm of geodesics over these ranges."""
    points = sp.coordinates(sp.inputs()[1])
    links = json.loads((sp.DEST / "links.json").read_bytes())
    ecef = Transformer.from_crs(4979, 4978, always_xy=True)

    def chord(x, y):
        return dist(ecef.transform(*x, 0.), ecef.transform(*y, 0.))

    for a, b, key in (("CV-West", "H15", "west_to_H15_m"), ("Filter25", "Historical", "printed_to_historical_m"),
                      ("RPB", "Historical", "historical_to_RPB_m")):
        assert abs(chord(points[a], points[b]) - links[key]) < .02
    assert links["west_to_H15_m"] < 7 and links["printed_to_historical_m"] > 21000
    assert min(links["barbados_m"]["Historical"].values()) > 19000
    assert min(links["barbados_m"]["Filter25"].values()) > 4000
    full = {r["id"]: (float(r["longitude"]), float(r["latitude"]))
            for r in sp.read(sp.BEDS[0]) if r["longitude"] and r["latitude"]}
    assert links["located_LP_archive"] == len(full) == 579
    assert links["fitted_LP"] == 282
    for k, nearest in links["palma"].items():
        assert nearest["archive"]["id"] == min(full, key=lambda v: chord(points[k], full[v]))
    assert links["palma"]["CV-East"]["archive"]["id"] == "S054"
    assert links["palma"]["CV-East"]["fitted"]["m"] > 2800
    assert links["palma"]["H9"]["distances_m"]["LP9"] > 8000
    assert links["palma"]["CV-South"]["distances_m"]["LM"] > 700


def test_conditional_oxide_masses_and_independent_check():
    # Equal numbers of Si and Na, yielding one SiO2 and half a Na2O.
    numbers = {k: 0. for k in sp.OXIDES}
    numbers.update(Si=1., Na=1.)
    expected = 60.083 / (60.083 + 61.979/2)
    assert sp.conversion(numbers, False)["silica"] == pytest.approx(expected)
    weights = {**numbers, "Si": 28.085, "Na": 22.99}
    assert sp.conversion(weights, True)["silica"] == pytest.approx(expected)
    assert abs(sp.conversion(numbers, True)["silica"]-expected) > .01
    # Independent transcription and a separate standard atomic weight convention.
    values = json.loads((sp.DEST / "source-checks.json").read_bytes())["relative_composition"]
    assert [v["atomic"]["silica"] for v in values.values()] == pytest.approx(
        [.5147242494, .3607878244, .3785526177], abs=2.e-6)
    assert [v["mass"]["silica"] for v in values.values()] == pytest.approx(
        [.5605970408, .4278055102, .4455374528], abs=2.e-6)
    assert values["CV-West"]["excluded_positive"] == ["Sr", "Zr"]
    assert values["CV-South"]["excluded_positive"] == ["Sr"]
    for row in values.values():
        assert row["atomic"]["rounding_range"][1] < row["mass"]["rounding_range"][0]
        assert round(row["mass"]["silica"], 2) == row["quoted"]


def test_tape_units_remain_unknown_and_cache_is_external():
    results = sp.tape()["estimates"]
    assert len(results) == 8
    assert all(12 < r["at_y68"] < r["at_y64"] < 12.4 for r in results)
    assert results[1]["drop_mark"] == 0 and results[1]["hook_y"] > 280
    with pytest.raises(ValueError, match="tape calibration"):
        sp.tape([(0, 0), (1, 1), (2, 2), (3, 3)])
    with pytest.raises(ValueError, match="outside"):
        sp.upstream([], sp.DEST, False)
    with pytest.raises(ValueError, match="external cache"):
        sp.run(fetch=True)
    with pytest.raises(ValueError, match="Invalid angle"):
        sp.angle("17 60")
    with pytest.raises(ValueError, match="Incomplete"):
        sp.coordinates([dict(north="", west="17 34")])
