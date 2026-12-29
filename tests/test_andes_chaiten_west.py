"""Check Chumildén names and village coordinates."""

import pytest
from shapely.geometry import Point

from benchmarks import andes_chaiten_west as west
from benchmarks.andes_chaiten import VENT, GEOD, dist, point


def test_preserve_conflicts_and_ship_scope():
    events = west.index("dispatches")
    rows = {r["id"]: r for r in west.dispatches()}
    assert events["S10-ship"]["raw"] == "0.5–1.0" and events["S10-ship"]["unit"] == "mm"
    assert events["S10-island"]["status"] == "occurrence" and not events["S10-island"]["raw"]
    assert not events["S10-ship"]["place"] and point(rows["S10-ship"]) == ("", "")
    for key in ("W0514", "B0508", "S10-ship", "S10-island", "S04-ship", "S11-ship", "S07-ship",
                "S19-airfield", "S18-pumice", "S11-pumice", "S01-city", "S01-corridor",
                "F08-early", "F08-model", "W0723", "W0813", "W0218"):
        assert not rows[key]["kind"] and not rows[key]["reading"]
    assert events["S19-airfield"]["status"] == "flow"
    assert {events[k]["status"] for k in ("W0514", "B0508")} == {"summary"}
    assert events["W0218"]["status"] == "outside"
    assert events["F08-model"]["status"] == "prediction"
    assert events["W0430"]["status"] == "unresolved"


def test_verified_names_do_not_identify_a_unique_station():
    p = west.index("places")
    assert p["village"]["feature"] == "3884914" and p["village"]["code"] == "PPLX"
    assert p["trig"]["code"] == "TRIG"
    for k in ("school08", "school17", "school23"):
        assert (p[k]["feature"], p[k]["code"]) == ("8303", "10401")
    assert point(p["school08"]) == ("", "")
    regions = west.census()
    for key, target in (("village", 0), ("school17", 57.2), ("school23", 74.6)):
        assert dist(point(p["village"]), point(p[key])) == pytest.approx(target, abs=.1)
        for polygon in ("entity", "locality"):
            assert regions[polygon].contains(Point(*map(float, point(p[key]))))
    assert not regions["entity"].contains(regions["label"])
    assert regions["locality"].contains(regions["label"])
    bearing, _, distance = GEOD.inv(*VENT, *map(float, point(p["village"])))
    assert distance / 1e3 == pytest.approx(37.2006, abs=.0001)
    assert bearing % 360 == pytest.approx(339.264, abs=.001)
