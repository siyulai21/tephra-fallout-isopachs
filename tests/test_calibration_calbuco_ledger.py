"""Workbook, endpoint and source-position checks for the Calbuco source ledger."""
from collections import Counter
import csv
from decimal import Decimal

import pytest
from pyproj import Geod

from benchmarks.wrapped_angular.calibration_calbuco_ledger import locate
from benchmarks.wrapped_angular.calibration_calbuco_positions import groups, support
from benchmarks.wrapped_angular.calibration_calbuco_public import verify_public
from benchmarks.wrapped_angular.calibration_calbuco_readings import companion, proposal, reading
from benchmarks.wrapped_angular.calibration_calbuco_sources import (
    ROOT, ACCEPTED, MINGARI, PAIRS, PIN, PRIOR, RT2, S3, MAP, digest, dms, index, previous,
    workbooks,
)
from benchmarks.wrapped_angular.calibration_calbuco_study import (
    FILES, FIRST, RELEASE, main, receipt,
)


def published(name):
    with (RELEASE / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def old():
    if any(not (ROOT / p).is_file() or digest((ROOT / p).read_bytes()) != PIN[p]
           for p in (PRIOR, ACCEPTED, PAIRS, MINGARI, RT2)):
        pytest.skip("Different survey edition. Use the pinned --prior-root replay.")
    return previous()


def test_release_and_legacy_replay(old):
    tables = {f: published(f[:-4]) for f in FILES}
    verify_public(tables, old)
    tables["decisions.csv"][0]["lower_cm"] = "999"
    with pytest.raises(ValueError, match="Sensitivity"):
        verify_public(tables, old)


def test_receipt_without_legacy_files(tmp_path):
    receipt(RELEASE)
    for name in (*FILES, "checks.json"):
        (tmp_path / name).write_bytes((RELEASE / name).read_bytes())
    with (tmp_path / "decisions.csv").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="digest"):
        receipt(tmp_path)
    assert set(FIRST) <= set(FILES)


def test_reject_changed_source_before_parsing(tmp_path):
    for name in (S3, MAP):
        (tmp_path / name).write_bytes(b"different")
    with pytest.raises(ValueError, match="Different BGS"):
        workbooks(tmp_path)
    with pytest.raises(SystemExit):
        main(["--output", str(tmp_path / "missing")])
    assert not (tmp_path / "missing").exists()


def test_locator_rosters_and_public_fields():
    stations, links = published("stations"), published("companion")
    assert sorted(int(r["s3_row"]) for r in stations) == list(range(4, 167))
    assert sorted(int(r["map_row"]) for r in links) == list(range(2, 149))
    assert sorted(int(r["grain_row"]) for r in links if r["grain_row"]) == list(range(2, 63))
    raw_fields = {"s3_cm", "s3_lon", "s3_lat", "site_raw", "measurement_date", "remarks",
                  "map_lat", "map_lon", "f_wording", "d_original_mm", "e_preserved_mm"}
    for name in FILES:
        assert not raw_fields.intersection(published(name[:-4])[0])


def test_formula_and_location_guards():
    dms("-(35+25/60+60/60/60)", "-35.433333333333336")
    with pytest.raises(ValueError, match="DMS"):
        dms("-(35+25/60+60/60/60)", "-35.4166666666667")
    with pytest.raises(ValueError, match="DMS"):
        dms("-(35+25/60+A1/60/60)", "-35")
    a = {"C": "-70", "B": "-40"}
    b = {"C": "-70.001", "B": "-40"}
    with pytest.raises(ValueError, match="Mismatched"):
        locate({"s": a, "t": b}, (-70.0, -40.0), "t")
    with pytest.raises(ValueError, match="Nonunique"):
        locate({"s": a, "t": a}, (-70.0, -40.0), "s")
    with pytest.raises(ValueError, match="without matching"):
        locate({"s": a, "t": b}, (-70.01, -40.0), "s", map_row=True)


def test_match_and_legacy_disagreements():
    stations = published("stations")
    changed = {x["evidence_id"][2:] for x in stations if x["feed_vs_s3"] != "same"}
    assert changed == {"Cz.9", "Cz.17", "Cz.18", "Cz.19", "Cz.n.a.1", "Cz.n.a.2",
                        "CAL002", "CAL022", "CAL028", "CAL029", "CAL030",
                        "CAL039", "CAL044", "CAL052"}
    assert {x["evidence_id"][2:] for x in stations if not x["prior_kind"] and
            x["s3_kind"] == "upper"} == {"Cz.18", "CAL002"}
    assert {x["map_id"] for x in published("companion")
            if x["link"] == "position_only"} == {"AA-0"}


@pytest.mark.parametrize("token", ["", "-", "–", "—", "0", ">0.1-0.5"])
def test_ambiguous_cannot_supply_model_bound(token):
    with pytest.raises(ValueError):
        reading(token).bounds()
    assert reading("").kind != reading("-").kind != reading("0").kind
    assert reading(">0.1-0.5").kind == "signed_range"


@pytest.mark.parametrize("token", ["1.5-1.1", "20+", "<0", "-3", "<1-2", "?"])
def test_unknown_format_is_not_a_nominal_point(token):
    with pytest.raises(ValueError):
        reading(token)


def test_response_fields_and_alternative_targets():
    assert companion({"A": "CAL032", "F": "5 - 10 mm accum"})[0] == reading("0.5-1")
    assert companion({"F": "<1; accum. to 2-3"})[0].kind == "mixed"
    assert companion({"F": "< 0.5"})[0] == reading("<0.05")
    assert companion({"F": "11 - 12 mm"})[0] == reading("1.1-1.2")
    assert companion({"F": "7 - 8 cm (10 cm orig)"})[0] == reading("7-8")
    by_site = index(published("decisions"), "evidence_id")
    assert by_site["V-Cz.9"]["lower_cm"] == "3"
    assert by_site["V-Cz.18"]["upper_cm"] == "1"
    assert by_site["V-CAL022"]["upper_cm"] == "0.05"
    assert by_site["V-CAL026"]["omit_reason"] == "possible_repeat"
    assert by_site["V-CAL112"]["upper_cm"] == "8"
    assert by_site["V-CAL112bis"]["point_cm"] == "12"
    assert by_site["V-CAL112tris"]["point_cm"] == "25"
    for key, x in by_site.items():
        populated = {p for p in ("lower_cm", "upper_cm", "point_cm") if x[p]}
        assert populated == {"upper": {"upper_cm"}, "lower": {"lower_cm"},
                             "interval": {"lower_cm", "upper_cm"},
                             "measurement": {"point_cm"}, "omit": set()}[x["candidate_kind"]]
    choices = published("alternatives")
    assert len(choices) == 30
    assert set(Counter(x["evidence_id"] for x in choices).values()) == {2}
    assert {x["lower_cm"] for x in choices if x["evidence_id"] == "V-CAL093"} == {"0.11", "1.1"}
    assert {x["scenario"] for x in choices if x["evidence_id"] == "V-CAL112"} == {
        "preserved", "estimated_original"}
    assert proposal("CAL087", reading("0.3"), ["nonprimary"])["candidate_kind"] == "omit"


def test_resampled_sites_remain_unquantified():
    unmatched = published("map-only")
    assert len(unmatched) == 31
    assert {r["target_id"] for r in unmatched if r["evidence"] == "particle_size"} == {
        "Map-CAL007", "Map-CAL033", "Map-JA-PanguiTermas", "Map-JA-Pucon1",
        "Map-EJ-SanCarlosNuble", "Map-EJ-Cochamo"}
    assert {r["target_id"] for r in unmatched if r["prior_gap"] == "1"} == {
        "Map-CAL103", "Map-EJ-Cochamo"}
    assert all(r["evidence_id"].startswith("V-") for r in published("decisions"))


def test_pair_positions_and_table2_independent(old):
    w = Geod(ellps="WGS84")
    reck = {r["label"]: r for r in old.reck}
    printed = {}
    for t in old.table2:
        # Physical latitude is in the column headed Longitude. Do not read model amounts.
        x, y = Decimal(t["Latitude"]), Decimal(t["Longitude"])
        match = [k for k, r in reck.items() if
                 abs(x - Decimal(r["longitude"])) <= Decimal(".0001") and
                 abs(y - Decimal(r["latitude"])) <= Decimal(".0001")]
        if match:
            assert len(match) == 1
            k = match[0]
            assert Decimal(t["Measured Thickness (cm)"]) == Decimal(reck[k]["thickness_min"])
            printed[t["Points"]] = k
    assert list(printed) == [f"c{i}" for i in range(3, 25)]
    assert len(set(printed.values())) == 22 and "C30" not in printed.values()
    c = reck["C30"]
    assert (c["row"], c["thickness_min"], c["thickness_max"]) == ("31", "1.30", "1.30")

    def distance(x, y):
        return w.inv(float(c["longitude"]), float(c["latitude"]), float(x), float(y))[2]

    s = index(old.feed, "label")["Cz.7"]
    assert 13.106 < distance(s["longitude"], s["latitude"]) < 13.107
    nearest = min((distance(t["Latitude"], t["Longitude"]), t["Points"]) for t in old.table2)
    assert nearest[1] == "c18" and 24596 < nearest[0] < 24597
    pairs = published("close")
    assert len(pairs) == 47 and all(x["within_150m"] == "1" for x in pairs)
    assert sum(bool(x["prior_row"]) for x in pairs) == 46


def test_coordinate_selection_omits_own_response(old):
    pools = groups(old, published("decisions"))
    for name in ("prior", "extra", "sensitivity"):
        targets = {k: pools["extra"][k] for k in ("V-Cz.18", "V-CAL002")}
        rows = index(support(targets, pools[name], name), "target_id")
        assert rows["V-CAL002"]["hull"] == "outside"
        assert rows["V-Cz.18"]["hull"] == "inside"
        assert rows["V-Cz.18"]["nearest_id"] == ("V-Cz.1" if name == "sensitivity" else "V-CAL077")
        assert all(x["others"] == len(pools[name]) - int(name != "prior") for x in rows.values())
    contrasts = published("opposites")
    assert len(contrasts) == 6 * 4
    closest = min(contrasts, key=lambda x: float(x["distance_km"]))
    assert (closest["upper_id"], closest["lower_id"], closest["ratio_floor"]) == (
        "V-CAL022", "V-Cz.n.a.2", "20")
