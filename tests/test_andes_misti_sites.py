"""Sacarosa site identities and geographically distinct sensitivities."""
from collections import Counter
from hashlib import sha256

import pytest

from benchmarks import andes_misti_sites as ms
from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.fitting import fitting_bytes


@pytest.fixture(scope="module")
def cases():
    return ms.run()


def test_contradictions_have_no_weight(cases):
    records = {r["id"]: r for r in ms.ledger()}
    assert len(records) == 124
    assert Counter(r["source_class"] for r in records.values()) == {
        "Harpel 2023 map": 38, "INGEMMET C100": 20, "Cuno 2018": 61, "Harpel 2023 dated substrates": 5}
    assert records["H13"]["raw_cm"] == ">38"
    assert not records["H13"]["longitude"] and records["H13"]["decision"] == "unattached"
    assert records["H12"]["endpoint_cm"] == "75"
    assert records["L12-0"]["raw_cm"] == "29"
    assert records["L13-0"]["raw_cm"] == "33"
    actual = {r["EvidenceID"] for r in cases["principal"]}
    assert len(actual) == 40 and actual == {k for k, r in records.items() if r["decision"] == "fit"}
    assert "L06-0" not in actual
    inventory, _ = load_inventory(ms.INPUT/"misti-sacarosa-fitting.csv", ms.OUT/"archive-sites.json")
    assert inventory["scenarios"] == []
    assert {r["id"] for r in inventory["sites"]} == {
        "L06-0", "L12-0", "L13-0", "C2-P17", "C2-P31", "MI15-23"}
    assert not actual.intersection(r["id"] for r in inventory["sites"])


def test_export_and_lower_limits(cases, tmp_path):
    records = ms.geo.read(ms.OUT/"coverage.csv")
    manifest = {r["case"]: r for r in records}
    assert len(manifest) == len(cases)+1 == 19
    assert "geometry-only-east" not in cases
    source = tmp_path/"measurement.csv"
    for name, rows in cases.items():
        rec = manifest[name]
        reported, fitted = ms.edition(rows)
        source.write_bytes(reported)
        assert fitting_bytes(source) == fitted
        assert sha256(fitted).hexdigest() == rec["fitting_sha256"]
        assert sha256(reported).hexdigest() == rec["reported_sha256"]
        assert len(rows) == len(ms.points(rows)) == int(rec["n"])
        assert not set(ms.EAST).intersection(ms.points(rows))
        assert int(rec["minima"]) == sum(r["Kind"] == "lower_limit" for r in rows)
    assert manifest["principal"]["minima"] == "12"
    assert manifest["without-minima"]["minima"] == "0"
    assert manifest["h12-conflict"]["minima"] == "13"
    for bad in ("", "0", "-12", "38+", "<", ">0", ">>10", "1–2"):
        with pytest.raises(ValueError):
            ms.literal(bad)


def test_alternates_do_not_duplicate_or_replace_other_beds(cases):
    val = {key: {r["EvidenceID"]: r["Thickness"] or ">"+r["Limit_cm"] for r in data}
           for key, data in cases.items()}
    source = val["principal"]
    assert source["L08-0"] == "101" and source["H15"] == "87"
    assert val["cementerio-sum"] == {**source, "L08-0": "94"}
    assert val["h15-early"] == {**source, "H15": "83"}
    assert val["h12-conflict"] == {**source, "H12": ">38"}
    assert set(source).difference(val["without-c100"]) == set(ms.WEST)
    assert set(source).difference(val["prefer-c100"]) == {"H04", "H05", "H27", "H28", "H38"}
    assert val["literal"] == val["east"] == source
    for a, b in ms.PAIRS:
        assert val["swap-pairs"][a] == source[b] and val["swap-pairs"][b] == source[a]
        assert a in val["pairs-first"] and b not in val["pairs-first"]
        assert a not in val["pairs-second"] and b in val["pairs-second"]


def test_support_and_position_changes(cases):
    main = ms.points(cases["principal"])
    positions = {r["id"]: r for r in ms.locations()}
    assert [k for k, r in positions.items() if r["outside_lon_ticks"]] == ["H19"]
    assert not any(r["outside_lat_ticks"] for r in positions.values())
    assert all(abs(r["translation_m"]-40) < .01 for r in positions.values())
    for key, (x, y) in ms.points(cases["east"]).items():
        if key in ms.WEST:
            assert main[key] == (x, y)
        else:
            assert main[key][0] == x and main[key][1] < y
    assert len(list(ms.near("principal", main))) == 12
    claim = ms.support(main)
    assert claim["before_gap"] == "H01" and claim["after_gap"] == "L08-0"
    assert claim["empty_arc_deg"] == pytest.approx(308.45822)
    assert claim["max_km"] == pytest.approx(22.535788)
    assert ms.support(ms.points(cases["without-h19"]))["furthest"] == "H34"
    assert ms.support(ms.points(cases["literal"]))["max_km"] > 34
    assert ms.support(dict(reversed(main.items()))) == claim
    # A cluster straddling north still has an empty sector through south.
    control = {str(a): ms.geo.GEO.fwd(*ms.geo.VENT, a, 3500)[:2] for a in (-7, 0, 3)}
    assert ms.support(control)["empty_arc_deg"] == 350
