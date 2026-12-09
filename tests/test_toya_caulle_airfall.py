import pytest

from benchmarks.toya_caulle_airfall import caulle, toya


def test_caulle_zone_boundary_and_unit_subtotals():
    rows, _, _ = caulle()
    sites = {r["id"]: r for r in rows}
    # Fig. 1 puts these key sections on opposite sides of the UTM boundary.
    for key, longitude in (("PC-057", -72.0272), ("PC-001", -71.9444)):
        assert float(sites[key]["longitude"]) == pytest.approx(longitude, abs=.0001)
    assert float(sites["PC-057"]["value_cm"]) == 15 + 24 + 12 + 17 + 11 + 7
    assert (sites["PC-038"]["kind"], sites["PC-038"]["value_cm"]) == ("lower_limit", "3")
    assert not sites["PC-CC10MV"]["kind"]
    assert sum(bool(r["kind"]) for r in rows) == 76


def test_toya_original_sections_and_cruise_position():
    rows, _, _ = toya()
    sites = {r["id"]: r for r in rows}
    assert (sites["T044"]["value_cm"], sites["T044"]["upper_cm"]) == ("15", "55")
    mixed = sites["T050"]
    assert mixed["kind"] == "interval"
    assert float(mixed["value_cm"]) == float(mixed["upper_cm"]) - 8
    assert sites["T053"]["reading"] == "cryptotephra_only"
    assert not sites["T040"]["longitude"] and not sites["T040"]["kind"]
    assert float(sites["T055"]["longitude"]) == pytest.approx(138 + 13.86 / 60)
    assert sites["T058"]["kind"] == "upper_limit"
    assert float(sites["T058"]["longitude"]) > float(sites["MD3308"]["longitude"])
    assert not sites["MD3308"]["kind"]
