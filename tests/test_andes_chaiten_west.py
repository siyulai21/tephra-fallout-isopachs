"""The Chumildén comparison preserves the earlier deposit and the original scope."""
import json

import numpy as np
import pytest
from shapely.geometry import Point

from benchmarks import andes_chaiten_west as west
from benchmarks.andes_chaiten import AUDIT, FITTING, REPORTED, VENT, GEOD, dist, point
from benchmarks.european_airfall import read_csv
from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.core.observations import read_observations


def test_coastal_edition_is_one_append_only_estimate():
    files = west.run()
    assert files[west.REPORTED].startswith(REPORTED.read_bytes())
    assert files[west.FITTING].startswith(FITTING.read_bytes())
    assert west.digest(west.FITTING) == "bb125a01929f738f46022eeedba6a1afcdc004fba259e064268e65a690a88927"
    receipt = json.loads(files[west.OUT / "provenance.json"])
    assert receipt["fitting_sha256"] == west.digest(west.FITTING)
    assert receipt["cases"]["principal"]["sha256"] == west.digest(west.REPORTED)
    assert receipt["rows_reviewed"] == 1266
    assert (receipt["additional_rows_reviewed"], receipt["previous_rows_reviewed"]) == (43, 1223)
    assert receipt["rows_fitted"] == receipt["distinct_fitted_coordinates"] == 329
    assert receipt["reported_events"] == {"measurement": 276, "upper_limit": 10, "lower_limit": 36, "interval": 7}
    assert files[west.FITTING] == fitting_bytes(west.REPORTED)
    new, fresh = read_observations(west.FITTING)
    old, original = read_observations(FITTING)
    assert original["vent_lonlat"] == fresh["vent_lonlat"] == list(VENT)
    # The model reorders rows spatially. The appended record keeps the final source-line ID.
    last = new.row_ids == 330
    assert np.count_nonzero(last) == 1 and np.array_equal(new.row_ids[~last], old.row_ids)
    assert np.array_equal(new.xy[~last], old.xy) and np.array_equal(new.log_value[~last], old.log_value)
    assert np.exp(new.log_value[last].item()) == pytest.approx(.2)
    assert not (new.censored[last].item() or new.reported_minimum[last].item())
    inventory, _ = load_inventory(west.FITTING, AUDIT / "archive-sites.json")
    assert len(inventory["sites"]) == receipt["archive_records"] == 76
    assert not inventory["scenarios"]
    row, = [r for r in west.dispatches() if r["kind"]]
    assert row["id"] == "S18-Chumilden" and row["source_value_cm"] == "~0.2"
    assert row["profile"] == "by 2 June 2008 ~2 mm"
    assert "wind redistribution" in row["reference"]
    assert row["kind"] == "measurement" and row["value_cm"] == "0.2"
    assert point(row) == ("-72.81169", "-42.5216")
    assert "3884914" in row["reference"] and "page=67" in row["reference"]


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
    sites = {r["id"]: r for r in read_csv(west.OUT / "positions.csv")}
    assert sites["village"]["closest"] == "A5c-354" and sites["village"]["separation_km"] == "26.5828"
    assert sites["locality"]["distance_village_km"] == "2.3012"
    assert sites["cape"]["land"] == "0" and sites["village"]["land"] == "1"
