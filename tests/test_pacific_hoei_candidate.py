from collections import Counter
from hashlib import sha256
import json

import pytest

from benchmarks import pacific_hoei_candidate as candidate
from benchmarks.european_airfall import read_csv
from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.observations import read_observations


@pytest.fixture(scope="module")
def sites():
    return candidate.by(read_csv(candidate.AUDIT/"localities.csv"), "id")


def test_source_candidate_is_distinct_from_the_release():
    files = candidate.build()
    for path, data in files.items():
        assert path.read_bytes() == data, path
    assert candidate.RELEASE not in files
    assert sha256(candidate.RELEASE.read_bytes()).hexdigest() == (
        "62b6f88ae0919ba448aaaeee09d16715c7cd094d1e869c4401c101915c7a9d8a")
    assert files[candidate.REPORT] == files[candidate.FIT]
    data, meta = read_observations(candidate.FIT)
    receipt = json.loads(files[candidate.AUDIT/"provenance.json"])
    assert receipt["rows_reviewed"] == 378
    assert receipt["distinct_fitted_coordinates"] == receipt["rows_fitted"] == len(data.xy) == 98
    assert receipt["fitting_sha256"] == meta["input_sha256"]
    assert meta["vent_lonlat"] == [138.7488155, 35.3406425]
    assert not data.censored.any() and not data.interval.any() and not data.log_sd.any()
    archive, _ = load_inventory(candidate.FIT, candidate.AUDIT/"archive-sites.json")
    assert len(archive["sites"]) == 74 and not archive["scenarios"]
    assert Counter(s["reading"] for s in archive["sites"]) == {
        "unresolved_horizon": 52, "unclear_thickness": 5, "attribution_uncertain": 10, "occurrence_only": 7}
    assert not {s["id"] for s in archive["sites"]} & {r["EvidenceID"] for r in read_csv(candidate.FIT)}
    delta = read_csv(candidate.AUDIT/"changes.csv")
    assert len(delta) == 127
    assert Counter(d["outcome"] for d in delta) == {
        "exclude": 2, "value": 1, "position": 1, "retain": 65, "add": 31, "unfitted in both": 27}


def test_aliases_and_doubtful_correlations(sites):
    assert len(sites) == 378
    assert {r["id"] for r in sites.values() if r["outcome"] == "reassigned"} == {
        "HO-A-040", "HO-A-060", "MY84-B060", "MY84-B065", "MY84-B067"}
    assert all(not r["kind"] for r in sites.values() if r["outcome"] in ("reassigned", "conflict"))
    assert [sites["HO-A-"+x]["value_cm"] for x in ("006", "019", "020", "028", "061", "062")] == [
        "17", "8", "8", "3.5", "35", "30"]
    hong = sites["HO-A-072"]
    assert (hong["source_value_cm"], hong["value_cm"]) == ("0.02", "0.2")
    assert (hong["original_lon"], hong["original_lat"]) == ("139.76639", "35.71071")
    assert candidate.ll(hong) == (139.76354, 35.70977)
    assert sites["HO-A-077"]["accepted_id"] == "MY84-R013"
    assert sites["MY84-R025"]["max_pumice_mm"] == "0.5"
    assert not sites["MY84-R025"]["source_value_cm"]
    for primary, alternate in (("011", "B009"), ("038", "B041"), ("001", "B028"), ("085", "B102"),
                               ("074", "R014"), ("002", "B055"), ("002", "B057")):
        assert sites["MY84-"+alternate]["accepted_id"] == "HO-A-"+primary
    for separate in ("B010", "B032", "B025", "B103", "R015"):
        assert sites["MY84-"+separate]["kind"] == "measurement"
    assert all(not r["kind"] and not r["source_value_cm"] for r in sites.values()
               if r["survey"] == "Miyaji 1984 4A")


def test_independent_inputs_remain_separate(sites):
    assert Counter(r["outcome"] for r in sites.values() if r["id"].startswith("GS732") and r["kind"]) == {
        "add": 5, "add broad": 3}
    for key, depth in (("GS732-011202-1", "4"), ("GS732-011202-2", "2"),
                       ("GS732-200329-2", "78"), ("YB19-TR17", "7.67–8.11 graphic"),
                       ("NK86-fit", "~13 graphic")):
        s = sites[key]
        assert s["containing_bed_cm"] == depth
        assert s["reading"] == "unclear_thickness" and not s["source_value_cm"] and not s["kind"]
    assert sites["GS732-011130-1"]["accepted_id"] == "HO-A-002"
    assert sites["GS732-090913-2"]["value_cm"] == "10"
    assert all(not s["kind"] for s in sites.values()
               if s["id"].startswith(("TS55-", "BA22-", "TK07-", "MY84-F3-")))


def test_check_locations_independently_of_readings():
    controls = read_csv(candidate.AUDIT/"controls.csv")
    gsi = [r for r in controls if r["source"] == "Baba GSI" and r["right"].startswith("HO-")]
    assert [(r["left"], r["right"], r["separation_m"]) for r in gsi if r["rank"] == "1"] == [
        ("MK2", "HO-A-060", "121.69"), ("MK4", "HO-A-040", "65.92")]
    assert min(float(r["separation_m"]) for r in gsi if r["rank"] == "2") > 390
    nihon = [r for r in controls if r["source"] == "Nihon" and r["rank"] == "1"]
    assert len(nihon) == 4 and all(float(r["separation_m"]) == 0 for r in nihon)
    near = read_csv(candidate.AUDIT/"near-pairs.csv")
    assert min(float(r["separation_m"]) for r in near) == 67.15
    rows = read_csv(candidate.AUDIT/"comparisons.csv")
    for m, key, old in (("B062", "84", 50), ("B070", "57", 60), ("B105", "87", 30)):
        mark = next(r for r in rows if r["id"] == "MY84-"+m and r["on_review"] == "True")
        assert mark["loc_id"] == key and mark["kml_A"] == "0"
        assert float(mark["preserved_cm"]) == old and abs(float(mark["HS_axis_cm"])-old) < 0.4
    assert all(abs(float(r["radial_change_m"])) <= float(r["separation_m"])+0.01 for r in rows)
