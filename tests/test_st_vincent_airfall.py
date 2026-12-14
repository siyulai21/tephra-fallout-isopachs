"""Field and archive replay against the actual release loaders."""
from collections import Counter
from copy import deepcopy
import csv
from hashlib import sha256
import io
import json

import pytest

from benchmarks.st_vincent_airfall import AUDIT, build, candidates, path
from benchmarks.st_vincent_crater import XY
from benchmarks.st_vincent_evidence import ORIGIN, PAIRS, registered_origin
from benchmarks.st_vincent_panels import survey
from benchmarks.st_vincent_scenarios import PINS, cm_from_load, station_no, write_or_check
from benchmarks.st_vincent_sources import COMMIT, SRC, VENT, check_table, manifest, upstream
from src.empirical_isopach.core.archive import ELIGIBLE, load_inventory
from src.empirical_isopach.core.observations import read_observations


@pytest.mark.parametrize(("unit", "n", "zero", "uncertain", "loading"), [
    ("U1", 59, {"01", "02", "05", "06", "20", "21", "22", "23", "31", "32", "33",
                "35", "70", "78", "79", "XA"}, {"73", "XB", "XC", "SV01", "TVSA"}, set()),
    ("U2", 71, {"69", "XA"}, {"73", "XB", "XC", "SV01"}, {"78", "79"}),
])
def test_release_edition(unit, n, zero, uncertain, loading):
    for dest, payload in build(unit).items():
        assert dest.read_bytes() == payload, dest
    assert sha256(path(unit).read_bytes()).hexdigest() == PINS[unit]
    observations, _ = read_observations(path(unit))
    assert len(observations.xy) == n

    archive = AUDIT / unit.lower() / "archive-sites.json"
    inv, location = load_inventory(path(unit), supplied=archive)
    assert location == archive and inv["scenarios"] == []
    readings = {"unresolved_horizon": zero, "attribution_uncertain": uncertain,
                "unclear_thickness": loading}
    assert {s["id"]: s["reading"] for s in inv["sites"]} == {
        f"SVG-{unit}-{key}": category for category, ids in readings.items() for key in ids
    }
    assert all(s["reading"] not in ELIGIBLE for s in inv["sites"])
    rows = {row["id"]: row for row in candidates(unit)}
    assert Counter(r["kind"] for r in rows.values()) == {"measurement": n, "": len(inv["sites"]) + 4}
    for site in inv["sites"]:
        row = rows[site["id"]]
        assert not row["kind"] and not row["accepted_id"]
        assert site["inspection"] == row["reading"] + " " + row["decision"]


def test_stored_vent_is_stable_across_projection_builds(monkeypatch):
    from benchmarks import st_vincent_evidence as source
    from types import SimpleNamespace

    assert registered_origin(VENT) == ORIGIN
    # The second latitude appeared on a different runner in the initial replay.
    for lat in (13.33187371018423, 13.331873710184228):
        monkeypatch.setattr(source, "LL", SimpleNamespace(transform=lambda *_: (ORIGIN[0], lat)))
        assert registered_origin(VENT) == ORIGIN
    with pytest.raises(ValueError, match="origin"):
        registered_origin((VENT[0] + 0.01, VENT[1]))
    for lat in (ORIGIN[1] + 1e-6, float("nan")):
        monkeypatch.setattr(source, "LL", SimpleNamespace(transform=lambda *_: (ORIGIN[0], lat)))
        with pytest.raises(ValueError, match="origin"):
            registered_origin(VENT)


def test_literal_units_loadings_and_independent_source_checks():
    rows = survey()
    assert len(rows) == 79
    assert [sum(float(r[u + "_cm"]) > 0 for r in rows[:77]) for u in ("U1", "U2")] == [64, 76]
    assert [r["sample"] for r in rows if r["U2_cm"] == "-"] == ["78**", "79**"]
    assert [(r["U1_cm"], r["U1_kg_m2"]) for r in rows[27:28]] == [("4", "60")]
    files = manifest()
    assert len(files) == len({r["file"] for r in files}) == 75
    assert all(r["url"].startswith("https://") and len(r["sha256"]) == 64 for r in files)
    with pytest.raises(ValueError, match="outside"):
        upstream(AUDIT, {"paper"})
    checked = json.loads((SRC / "inversion-check.json").read_bytes())
    assert checked["git_commit"] == COMMIT
    vents = checked["vent_easting_northing_elevation_m"]
    assert len(vents) == 7 and {tuple(v[:2]) for v in vents.values()} == {VENT}
    assert max(i["max_grid_offset_m"] for i in checked["files"]) <= 1.358
    assert sum(i["crosscheck"].startswith("U2 load / 10") for i in checked["files"]) == 2
    for i, col, wrong in ((27, "U1_cm", "0.4"), (77, "U2_cm", "0"), (42, "sample", "43")):
        change = deepcopy(rows)
        change[i][col] = wrong
        with pytest.raises(ValueError):
            check_table(change)


def parsed(entry):
    return {station_no(row): row for row in csv.DictReader(io.StringIO(entry[1].decode()))}


@pytest.mark.parametrize(("unit", "count", "outer"), [("U1", 15, 44), ("U2", 19, 56)])
def test_predeclared_design_and_source_perturbations(unit, count, outer):
    plans = write_or_check(unit)
    base = parsed(plans["principal"])
    assert len(plans) == len({m["sha256"] for m, _ in plans.values()}) == count
    assert set(base).isdisjoint({*PAIRS, 73, 78, 79})
    assert plans["principal"][0]["gap_deg"] == 115.18
    assert set(parsed(plans["outer"])) < set(base) and plans["outer"][0]["n"] == outer
    assert set(parsed(plans["repeat"])) - set(base) == set(PAIRS)
    assert set(base) - set(parsed(plans["coast"])) == {4, 76}
    for name, expected in [("73-print", (694377, 1467140)), ("73-c2-xn", (694380, 1473260)),
                           ("73-c2-xs", (694310, 1473030))]:
        station = parsed(plans[name])[73]
        assert XY.transform(float(station["Lon"]), float(station["Lat"])) == pytest.approx(
            expected, rel=0., abs=.001)
    for name, expected in [("radar-3", (696620, 1474590)), ("radar-7", (696710, 1474540))]:
        data = parsed(plans[name])
        assert data.keys() == base.keys()
        for i, row in data.items():
            assert XY.transform(float(row["Vent Lon"]), float(row["Vent Lat"])) == pytest.approx(
                expected, rel=0., abs=.001)
            assert all(row[k] == base[i][k] for k in row if not k.startswith("Vent "))
    if unit == "U1":
        assert base[28]["Thickness"] == "0.4" and "4 mm" in base[28]["Reference"]
        assert parsed(plans["28-as-printed"])[28]["Thickness"] == "4"
        assert 28 not in parsed(plans["28-omit"])
        assert 23 not in base and 24 in base
        assert set(parsed(plans["swap-23-24"])) == set(base) - {24} | {23}
        assert parsed(plans["repeat"])[44]["Thickness"] == "0.1" and base[37]["Thickness"] == "0.05"
    else:
        assert base[28]["Thickness"] == "1.2"
        assert parsed(plans["71-77-csv"])[71]["Thickness"] == "0.6"
        assert set(parsed(plans["distal-78"])) - set(base) == {78}
        for name, ratio in (("distal-both", 1), ("distal-mixed", .5), ("distal-density", 2)):
            rows = parsed(plans[name])
            assert set(rows) - set(base) == {78, 79}
            for i, loading in ((78, .007), (79, .021)):
                assert float(rows[i]["Thickness"]) == pytest.approx(ratio * loading / 15, rel=0., abs=1e-12)


def test_recovery_and_phase_have_opposite_effects():
    assert cm_from_load(.007, 750) == cm_from_load(.007, 1500, retained=.5)
    assert cm_from_load(.021, 1500, .5) == cm_from_load(.021, 3000)
    for args in [(0, 1), (1, -2), (1, 2, 0), (1, 2, 1.1), (1, 2, 1, 0), (1, 2, 1, 1.1)]:
        with pytest.raises(ValueError):
            cm_from_load(*args)
