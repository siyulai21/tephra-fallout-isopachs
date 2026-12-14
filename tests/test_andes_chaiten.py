"""Field, linkage, geometry and recovery invariants for the Chaitén composite."""
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import json

import numpy as np
from pyproj import Transformer
import pytest

from benchmarks import andes_chaiten as case
from benchmarks import andes_chaiten_columns as profiles
from benchmarks import andes_chaiten_layers as logs
from benchmarks import andes_chaiten_revision as revision
from benchmarks import andes_chaiten_sensitivity as influence
from benchmarks import andes_chaiten_visual as visuals
from benchmarks import andes_chaiten_watt as watt
from benchmarks.european_airfall import read_csv
from src.empirical_isopach.core.archive import load_inventory
from src.empirical_isopach.core.fitting import fitting_bytes
from src.empirical_isopach.core.observations import read_observations


@pytest.fixture(scope="module")
def ledger():
    return {r["id"]: r for r in read_csv(case.AUDIT / "localities.csv")}


def test_chaiten_source_replay_and_measurement_operators(ledger):
    for path, content in case.build().items():
        assert path.read_bytes() == content, path
    receipt = json.loads((case.AUDIT / "provenance.json").read_text())
    assert sha256(case.REPORTED.read_bytes()).hexdigest() == receipt["cases"]["principal"]["sha256"]
    assert fitting_bytes(case.REPORTED) == case.FITTING.read_bytes()
    data, meta = read_observations(case.FITTING)
    assert receipt["rows_reviewed"] == len(ledger) == 1223
    assert receipt["rows_fitted"] == receipt["distinct_fitted_coordinates"] == len(data.xy) == 328
    assert receipt["reported_events"] == {"measurement": 275, "interval": 7, "upper_limit": 10, "lower_limit": 36}
    assert meta["input_sha256"] == receipt["fitting_sha256"]
    assert meta["vent_lonlat"] == [-72.6514, -42.8349]
    assert data.censored.sum() == 17 and data.interval.sum() == 7 and data.reported_minimum.sum() == 36
    assert not data.log_sd.any()
    assert not (data.lower_censored & ~data.interval).any()
    inventory, _ = load_inventory(case.FITTING, case.AUDIT / "archive-sites.json")
    sites = inventory["sites"]
    assert not inventory["scenarios"] and len(sites) == 76
    assert len({(r["longitude"], r["latitude"]) for r in sites}) == len(sites)
    assert Counter(r["reading"] for r in sites) == {"occurrence_only": 40, "unclear_thickness": 36}
    for key, row in ledger.items():
        if row["accepted_id"]:
            assert ledger[row["accepted_id"]]["kind"]
        assert not row["linked_record"] or row["linked_record"] in ledger
        assert row["decision"] and row["reference"]
        assert not (row["kind"] and row["reading"])
        if row["kind"]:
            assert row["accepted_id"] == key


def test_argentine_register_crosswalk(ledger):
    field = [r for k, r in ledger.items() if k.startswith("W-")]
    matches = read_csv(case.AUDIT / "argentina-matches.csv")
    repeats = [r for r in matches if r["martin"][3:] == r["comparison"][2:]]
    assert len(matches) == 45 and len(repeats) == 42
    assert len({r["comparison"] for r in repeats}) == 41
    for r in repeats:
        assert Decimal(r["martin_mm"]) == Decimal(r["comparison_mm"])
        assert 0 <= float(r["separation_m"]) < 75
        assert ledger[r["martin"]]["accepted_id"] == r["comparison"]
    assert [r["martin"] for r in repeats if not float(r["separation_m"])] == ["M2-06-19"]
    assert len(field) == 196
    assert Counter(r["kind"] for r in field) == {"measurement": 187, "upper_limit": 9}
    assert all(Decimal(r["source_value_cm"]) * 10 == Decimal(r["profile"].split()[0]) for r in field)
    traces = [r for r in ledger.values() if r["kind"] == "upper_limit"]
    assert all((r["source_value_cm"], r["value_cm"]) == ("0.005", "0.01") for r in traces)
    assert ledger["M2-31-17"] in traces and ledger["W-06-22"] in traces
    assert sum(r["kind"] == "measurement" and r["value_cm"] == "0.01" for r in field) == 16
    assert ledger["M2-A-10"]["accepted_id"] == "W-30-06"
    assert ledger["M2-A-05"]["value_cm"] == "0.25"  # 0.2 mm is the later measurement
    assert ledger["M1-07-02"]["linked_record"] == "W-30-11"
    assert ledger["M2-A-09"]["linked_record"] == "M1-30-05"


def test_chaiten_coordinates_and_masses_are_different_data(ledger):
    rows = read_csv(case.AUDIT / "mass-crosswalk.csv")
    proximal, distal = rows[:22], rows[22:]
    assert len(distal) == 42 and len(set(r["station"] for r in distal)) == 42
    assert {r["station"] for r in proximal if float(r["pdf_vs_sheet_m"])} == {"CH71", "F23"}
    assert max(float(r["sheet_vs_check_m"]) for r in distal) < 6
    for r in distal:
        mm = Decimal(ledger[r["check_marker"]]["source_value_cm"]) * 10
        assert abs(Decimal(r["printed_g_m2"]) - mm * Decimal(".997")) <= Decimal(".005")
    assert all(not ledger[r[k]]["kind"] for r in rows for k in ("paper_id", "sheet_id"))
    f23 = next(r for r in proximal if r["station"] == "F23")
    assert float(f23["pdf_vs_check_m"]) > 400 and float(f23["sheet_vs_check_m"]) < 40
    assert not ledger["AS-F43"]["accepted_id"] and ledger["AS-F43"]["reading"] == "occurrence_only"
    assert ledger["AT-F12"]["position_source"] == "U-F12"
    assert case.point(ledger["AT-F12"]) == case.point(ledger["AS-F12"])
    assert -72.6 < float(ledger["AT-F12"]["longitude"]) < -72.5


def test_visual_site_inventory_and_independent_controls(ledger):
    gps = read_csv(case.AUDIT / "figure-sites.csv")
    status = json.loads((case.AUDIT / "registration.json").read_text())
    assert len(gps) == 99
    survey = {"S1": 11, "S2": 6, "J12": 13, "P1": 8, "A1": 24}
    assert {k: v["counts"]["test"] for k, v in status.items()} == survey
    assert max(v["test_median_max_m"][1] for v in status.values()) < 90
    assert status["S2"]["train_median_max_m"][1] > 600  # unmatched terrain alias remains visible
    project = Transformer.from_crs(4326, 32718, always_xy=True)
    for r in gps:
        group = r["id"].split("-")[0]
        if group != "A1":
            assert int(r["checked_mark_pixels"]) >= 12
        out = np.array([float(r["x"]), float(r["y"]), 1.]) @ status[group]["coefficients"]
        check = project.transform(*map(float, case.point(r)))
        assert np.linalg.norm(out - check) < .02
    analysis = json.loads((case.AUDIT / "alfano-5-registration.json").read_text())
    mapped = read_csv(case.AUDIT / "alfano-5-sites.csv")
    assert len(mapped) == 327
    assert [analysis[k]["test"]["count"] for k in "abc"] == [44, 5, 18]
    assert [analysis[k]["max_marker_residual_pt"] for k in "abc"] == [.4594, .8340, .1201]
    assert all(float(r["residual_pt"]) < float(r["width"]) / 2 for r in mapped if r["residual_pt"])
    assert all(100 < analysis[k]["terrain_vs_marks_m"][1] < 500 for k in "bc")
    markers = {r["id"] for r in mapped}
    assert markers <= ledger.keys()
    diamonds = [r for r in mapped if r["shape"] == "diamond"]
    assert len(diamonds) == 229
    copies = [ledger[r["id"]] for r in diamonds if r["linked_station"]]
    assert len(copies) == 200
    assert all(r["linked_record"] == r["accepted_id"] and not r["kind"] for r in copies)
    assert sum(bool(ledger[r["id"]]["kind"]) for r in diamonds) == 8


def test_competing_sections_and_source_totals(ledger):
    assert ledger["A5c-395"]["source_value_cm"] == "18.0"
    assert ledger["A5c-395"]["accepted_id"] == ledger["AL-RA07"]["accepted_id"] == "AC-RA07"
    assert ledger["AT-RA07"]["source_value_cm"] == "23" and ledger["AT-RA07"]["profile"] == "Approximate"
    assert ledger["AC-RA07"]["kind"] == "lower_limit" and ledger["AC-RA07"]["value_cm"] == "23.4"
    assert ledger["AL-RA06"]["source_value_cm"] == "~15.8"
    assert ledger["AJ-RA06"]["source_value_cm"] == "17" and not ledger["AJ-RA06"]["kind"]
    assert ledger["AR-RA06"]["kind"] == "lower_limit" and ledger["AR-RA06"]["value_cm"] == "18.1"
    assert ledger["AC-F24"]["value_cm"] == "6.1"
    assert ledger["A4c-93"]["source_value_cm"] == "0.1"
    assert ledger["A5c-353"]["accepted_id"] == "AC-F29" and ledger["AC-F29"]["value_cm"] == "4.1"
    assert ledger["AT-F12"]["source_value_cm"] == "26" and ledger["AR-F12"]["value_cm"] == "26.5"
    assert not any(r["kind"] for k, r in ledger.items() if k.startswith("A4"))
    assert [ledger[f"A5b-{k}"]["value_cm"] for k in (277, 278, 279, 285)] == ["2.5", "5.5", "4.5", "1.2"]
    for k in ["S-BR01-2010", "S-OP2", "S-OP3", "J-JA", "P-P2b", "P-P2c", "FU-FU1"]:
        assert not ledger[k]["kind"]
    assert [ledger[k]["value_cm"] for k in ("S-cap", "S-OP1", "S-OP4", "P-P2a")] == ["10", "50", "50", "53"]
    for k, a, b in (("S-TB01-2010", "6.3", "22.1"), ("S-TF01+02", "6.7", "7.7"),
                    ("J-JC", "5", "10"), ("J-JD", "7", "13")):
        r = ledger[k]
        assert (r["kind"], r["value_cm"], r["upper_cm"]) == ("interval", a, b)
    assert case.dist(case.point(ledger["S-OP4"]), case.point(ledger["P-P2a"])) > 3000


def test_reused_iron_assays_do_not_fix_a_collection_position(ledger):
    rows = {(r["source"], r["site"]): r for r in case.table("Shovel-provenance")}
    for k in ("1", "2"):
        thesis, paper = rows["TH", "TCHA" + k], rows["GB", "CH" + k]
        for field in ["Fe_an1_63", "Fe_an1_11"]:
            assert thesis[field] == paper[field]
        for field in ["Fe_ad_63", "Fe_ad_11", "Al2O3", "SiO2", "Fe2O3", "TiO2"]:
            for a, b in zip(thesis[field].split("±"), paper[field].split("±"), strict=True):
                assert Decimal(a).quantize(Decimal(b), rounding=ROUND_HALF_UP) == Decimal(b)
        assert not ledger["GB-CH" + k]["accepted_id"]
    assert rows["TH", "TCHA2"]["locality"] == "Trelew" and rows["GB", "CH2"]["locality"] == "Epuyen"
    assert case.dist(case.point(ledger["TH-TCHA2"]), case.point(ledger["GB-CH2"])) > 450000
    for field in "SiO2 Al2O3 Fe2O3 MgO MnO Na2O CaO K2O TiO2 P2O5".split():
        assert rows["TH", "TCHA1"][field] == rows["B1", "Chaitén"][field] == rows["B2", "Chaitén"][field]


def test_chaiten_alternatives_and_checkpoint(tmp_path, ledger):
    alternatives = influence.scenarios(ledger)
    assert len(alternatives["without-sub-half-mm"][0]) == 90
    assert len(alternatives["literal-half-steps"][1]) == 10
    assert len(alternatives["matched-half-ceilings"][1]) == 80
    assert set(alternatives["without-sub-half-mm"][0]) == (
        alternatives["matched-half-ceilings"][1].keys() | alternatives["literal-half-steps"][1].keys())
    assert len(alternatives["without-minima"][0]) == 36
    paired = alternatives["matched-early-layers"]
    assert paired[0] == alternatives["matched-all-layers"][0] and len(paired[0]) == 57
    assert len(paired[1]) == 61 and not set(paired[0]) & paired[1].keys()
    assert not any(k.startswith(("W-", "M1-", "M2-")) for k in (*paired[0], *paired[1]))
    assert len(alternatives["without-later-exposures"][0]) == 14
    assert len(alternatives["terrain-registrations"][1]) == 29
    assert alternatives["southern-neighbour-swap"][1]["A5b-279"] == ("measurement", "5.5", "")
    token = {"source": "test", "engine": 1}
    def value():
        return dict(scenario="test", median_map_km3=1., regional_numerics_passed=True, integration_passed=True)
    assert influence.receipt(tmp_path, token, value) == value()
    assert influence.receipt(tmp_path, token, lambda: None) == value()
    path, = tmp_path.glob("*.json")
    path.write_text(path.read_text().replace('"median_map_km3": 1.0', '"median_map_km3": 2.0'))
    with pytest.raises(ValueError, match="Altered sensitivity checkpoint"):
        influence.receipt(tmp_path, token, lambda: None)


def test_thesis_profiles_keep_blank_merged_and_partial_cells(ledger):
    columns = profiles.columns()
    raw = case.table("Alfano-thesis-cells")
    assert len(columns) == 69 and len(raw) == 520
    assert Counter(not row["printed_cm"] for row in raw) == {True: 95, False: 425}
    assert all(row["loci"].split()[0] == row["top"] for row in raw)
    assert Counter(c.value[0] for c in columns.values()) == {"measurement": 30, "lower_limit": 32, "interval": 3, "": 4}
    assert {k for k, c in columns.items() if not c.value[0]} == {"F22", "F23", "F26", "F30"}
    assert columns["RA03"].value == ("interval", "5.9", "6.0")
    assert columns["F25"].value == ("interval", "3.0", "3.5")
    assert columns["F16"].value == ("interval", "15.0", "15.5")
    assert columns["F18"].value == ("lower_limit", "17.5", "")
    assert columns["RA06"].literal == ("lower_limit", "20.8", "")
    assert columns["RA06"].AJ == ("measurement", "13.0", "")
    assert columns["RA06"].early == ("measurement", "14.6", "")
    assert profiles.check_ra06(columns["RA06"])["B_from_A_cm"] == "0.30211"
    assert [columns[k].corrected_alpha for k in profiles.ALPHA] == [
        "2.5", "5.0", "3.0", "3.0", "4.0", "4.0", "2.8", "2.0", "1.5", "1.1"]
    assert profiles.normalized(columns["F11"].summary()["original_alpha_cm"]) == "trace"
    assert not columns["F14"].summary()["original_alpha_cm"]
    parts = [(["M", "N"], "2.0"), (["A"], "5.0")]
    assert profiles.aggregate(parts) == ("measurement", "7.0", "")
    assert profiles.aggregate(parts, {"A", "M"}) == ("lower_limit", "5.0", "")
    project = Transformer.from_crs(32718, 4326, always_xy=True)
    for row in case.table("Alfano-thesis-sites"):
        k = row["station"]
        accepted = ledger["U-" + k]["accepted_id"]
        if not accepted:
            assert k in {"F22", "F23"}
            continue
        record = ledger[accepted]
        xy = project.transform(float(row["easting"]), float(row["northing"]))
        assert np.allclose(xy, list(map(float, case.point(record))), atol=5.1e-9, rtol=0)
        if k in {"F26", "F30"}:
            assert accepted.startswith("A5c-") and "A3.2" in record["reference"]
        else:
            assert (record["kind"], record["value_cm"], record["upper_cm"]) == columns[k].value


def test_chaiten_revision_can_recover_entire_previous_edition():
    changes = revision.changes()
    assert changes == read_csv(revision.REVISIONS)
    assert len(changes) == 72 and sum(float(r["change_m"]) > 0 for r in changes) == 53
    assert sum(r["changed_event"] == "yes" for r in changes) == 43
    assert sum(r["station"].startswith("A5c") for r in changes) == 5


def test_review_cards_and_contact_experiment():
    visuals.run(verify=True)
    review = read_csv(visuals.VIS / "review.csv")
    assert len({r["id"] for r in review}) == len(review) == 556
    worked = read_csv(visuals.VIS / "worked.csv")
    assert len(worked) == 8 and max(float(r["return_error"]) for r in worked) < .005
    for path in visuals.VIS.glob("*/A*.svg"):
        assert "data:image/" not in path.read_text() or path.stem.startswith(("A1", "A5b", "A5c"))
    assert len(read_csv(visuals.VIS / "second-reader.csv")) == 54
    contacts = logs.read(logs.SOURCE / "Alfano-contacts.csv")
    result = list(logs.compare(contacts))
    assert len(contacts) == 79 and len(result) == 22
    assert logs.render(result) == (logs.DIR / "comparison.csv").read_bytes()
    assert logs.graphic(result) == (logs.DIR / "comparison.svg").read_bytes()
    mapped = [x for x in result if x["contact"] == "resolved" and x["mapped_cm"]]
    assert Counter((x["panel"][0], x["closer"]) for x in mapped) == {("2", "below"): 6, ("3", "complete"): 8}


def test_sector_partition_integrates_uniform_thickness_and_rejects_disordered_nodes():
    class Uniform:
        params = None

        def bank(self, xy):
            return np.zeros((2, 5, len(xy)))

        def quantiles(self, xy, probs, **kwargs):
            return np.zeros((len(probs), len(xy)))

    post = influence.Capture(Uniform())
    earth = influence.integrate(post, np.array([[500, 0]]), influence.VENT[1])
    totals = influence.sector_integrals(post.values, earth)
    for prefix, share in (("NE", .25), ("SE", .25), ("W", .5)):
        assert totals[prefix + "_km3"] == pytest.approx(share * earth["volumes_km3"][1])
        assert totals[prefix + "30_km3"] == pytest.approx(share * np.pi * 30**2 * 1e-5)
    with pytest.raises(ValueError, match="Earth node sequence changed"):
        influence.sector_integrals(list(reversed(post.values)), earth)


def test_watt_map_explains_missing_register_count_without_adding_points():
    watt.run(verify=True)
    marks, extra, calibration = watt.registered()
    assert len(marks) == 227 and [r["later_id"] for r in extra] == ["A5a-098", "A5a-216"]
    assert len({r["later_id"] for r in marks}) == 227
    assert sum(bool(r["sequence_hypothesis_only"]) for r in marks) == 17
    assert sum(bool(r["accepted_id"]) for r in marks) == 207
    assert calibration["survey_test_pt"]["count"] == 49
    assert calibration["survey_test_pt"]["maximum"] < .12
    assert calibration["nearby_07_02"]["given_to"] == "30-11"
    assert {r["survey_id"][3:] for r in marks if r["survey_id"].startswith("M")} == {"30-05", "31-17", "02-09", "05-05"}
    keyed = [r for r in marks if r["survey_id"]]
    assert len(keyed) == 200
    assert Counter(r["survey_mm"] == "0.05" for r in keyed if not r["later_label_cm"]) == {True: 10, False: 6}
    paired = [r for r in keyed if r["later_label_cm"]]
    def cm(r):
        return Decimal(r["survey_mm"])/10
    assert sum(cm(r) == Decimal(r["later_label_cm"]) for r in paired) == 164
    assert [r["survey_id"] for r in paired if cm(r).quantize(
        Decimal(".01"), rounding=ROUND_HALF_UP) != Decimal(r["later_label_cm"])] == ["W-05-02", "W-05-26"]
