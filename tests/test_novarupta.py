"""Field joins, observation semantics and controls on the Novarupta development case."""
import json
from collections import Counter
from math import exp, log, pi

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from benchmarks import novarupta as nova
from benchmarks import novarupta_sensitivity as study
from benchmarks import novarupta_terrain as terrain
from benchmarks.novarupta_plate import plates
from benchmarks.wrapped_angular.thin_fallout import bounds, report
from src.empirical_isopach.core.catalog import datasets


def by_id(case):
    entries = study.readings(case)
    index = {r["EvidenceID"]: r for r in entries}
    assert len(index) == len(entries)
    return index


def test_ledger_and_episode_sums():
    for path, data in nova.build().items():
        assert path.read_bytes() == data
    totals = nova.read_csv(nova.AUDIT / "episodes.csv")
    assert len(totals) == 9
    for row in totals:
        amount = sum(float(row[k] or 0) for k in ("AB_cm", "CDE_cm", "FGH_cm"))
        assert amount == pytest.approx(float(row["sum_cm"]), abs=.002)
    survey = by_id("principal")
    assert Counter(r["Kind"] for r in survey.values()) == dict(measurement=60, lower_limit=9, interval=3)
    assert not {"T8", "T9", "AMA", "S76H", "BB20", "P-KIZHUYAK"} & survey.keys()
    assert [float(survey[k]["Thickness"]) for k in ("S8", "S9", "K192")] == [129, 24, 19]


def test_martin_sections_preserve_the_original_depth_once():
    expected = {"DOU": 27.94, "TAK": 91.44, "UGA": 30.48, "MID": 29.21,
                "WOM": 22.225, "SPR": 17.78, "IZH": 12.065}
    phases = [dict({k: str(v) for k, v in r.items()}, DepositType="unknown") for r in nova.martin_beds()]
    assert [r for r in nova.read_csv(nova.PHASES) if r["EvidenceID"].startswith("M13-")] == phases
    for path in (nova.PHASES, *(nova.PHASES.parent / f"{nova.SLUG}-kashvik-{role}.csv"
                                for role in ("reported", "fitting"))):
        rows = [r for r in nova.read_csv(path) if r["EvidenceID"].startswith("M13-")]
        assert len(rows) == len(expected)
        assert {r["EvidenceID"][4:]: float(r["Thickness"]) for r in rows} == expected
        for row, bed in zip(rows, phases, strict=True):
            assert all(row[k] == bed[k] for k in ("EvidenceID", "Lon", "Lat", "Kind", "Reference"))
            assert bed["Phases"] == "undifferentiated" and bed["SectionCompleteness"] == "complete"


def test_historical_reports_stay_out_of_thickness_inputs():
    inventory = json.loads((nova.AUDIT / "archive-sites.json").read_text())
    reports = {r["id"]: r for r in inventory["sites"]}
    additions = nova.read_csv(nova.SOURCE / "occurrences.csv")
    added = {r["id"] for r in additions}
    assert len(added) == len(additions) == 514
    assert reports["NGRIP-QUB-1004"]["reading"] == "occurrence_only"
    for key in ("GISP2-1912", "PS12-S2-435"):
        assert reports[key]["reading"] == "attribution_uncertain"
    assert len(reports) == len(inventory["sites"]) == 12 + len(added)
    assert reports["PS12-H59"]["name"] == "Vancouver, British Columbia"
    assert reports["COOP-CLEARBROOK"]["reading"] == "attribution_uncertain"
    assert all(reports[k]["reported_fallout_limit_cm"] is None for k in added)
    assert not inventory["scenarios"]
    assert added.isdisjoint(r["EvidenceID"] for r in nova.read_csv(nova.PHASES))


def test_phase_register_distinguishes_sections_components_and_wholes():
    table = nova.read_csv(nova.PHASES)
    columns = (nova.ROOT / "templates/phases.csv").read_text().strip().split(",")
    if "DepositType" not in table[0]:  # Legacy bytes checked in test_phases_schema.
        columns.remove("DepositType")
    assert list(table[0]) == columns
    rows = {r["EvidenceID"]: r for r in table}
    current = next(r for r in datasets() if r["slug"] == "novarupta-1912")
    receipt = json.loads((nova.ROOT / "data" / current["audit"]).read_text())
    assert len(rows) == len(table) == receipt["phase_rows"]
    sections = {r["SectionID"] for r in table}
    assert len(sections) == sum(receipt["section_counts"].values())
    assert len({(r["Lon"], r["Lat"]) for r in table}) == len(sections) - 2
    principal = by_id("principal")
    assert principal.keys() <= sections
    assert {k for k, r in rows.items() if r["SequenceScope"] == "cumulative_all"} == {"PP21", "S9", "S59", "S60"}
    assert rows["S82"]["Phases"] == "F+G+H|ALL" and rows["S82"]["PhaseAttribution"] == "ambiguous"
    tentative = rows["S1-FG"]
    assert (tentative["Phases"], tentative["Thickness"], tentative["PhaseAttribution"]) == (
        "F+G", "480", "ambiguous")
    assert rows["S2-FG"]["PhaseAttribution"] == "certain"
    assert rows["S70H"]["SectionID"] == rows["S70E"]["SectionID"] == "S70"
    assert rows["S76H"]["SectionID"] == "S76" and rows["S7-H"]["SectionID"] == "S7"
    assert (rows["PP24-E"]["Lower_cm"], rows["PP24-E"]["Upper_cm"]) == ("3", "4")
    assert [rows[k]["Thickness"] for k in ("PP15-A", "PP15-B", "PPNM-A")] == ["140", "100", "30"]
    assert rows["PP15-C"]["Limit_cm"] == "160" and not rows["PP15-C"]["Thickness"]
    remainder = rows["PP24-CDFG"]
    assert (remainder["Phases"], remainder["Kind"], remainder["Limit_cm"]) == (
        "C+D+F+G", "lower_limit", "26")
    assert int(remainder["Limit_cm"]) + int(rows["PP24-E"]["Upper_cm"]) == int(principal["PP24"]["Limit_cm"])
    lethe = rows["PP117-undifferentiated"]
    assert (lethe["Thickness"], lethe["PhaseAttribution"], lethe["SectionCompleteness"]) == (
        "200", "unknown", "partial")
    gorge = rows["PP124-undifferentiated"]
    assert gorge["Thickness"] == "1000" and gorge["SectionID"] not in principal
    assert (gorge["SequenceScope"], gorge["PhaseAttribution"], gorge["SectionCompleteness"]) == (
        "phase_subset", "unknown", "partial")
    assert (gorge["Lon"], gorge["Lat"]) == ("-155.1079881", "58.2653898")
    partial = rows["PP67-undifferentiated"]
    assert (partial["Phases"], partial["PhaseAttribution"]) == ("C+D+E+F+G|C+D+E+F+G+H", "ambiguous")
    assert partial["Thickness"] == "50" and partial["SequenceScope"] == "phase_subset"
    assert rows["656K2"]["Limit_cm"] == "1" and rows["S58"]["Upper_cm"] == "13.5"
    for r in table:
        if r["SectionID"] in principal:
            assert all(r[k] == principal[r["SectionID"]][k] for k in ("Site", "Lon", "Lat"))
        if r["SequenceScope"] == "undifferentiated_distal":
            assert r["Phases"] == "undifferentiated" and r["PhaseAttribution"] == "unknown"
        assert r["ThicknessCompleteness"] == {
            "lower_limit": "minimum", "measurement": "complete", "interval": "range",
            "upper_limit": "upper_limit"}[r["Kind"]]


def test_island_logs_and_lower_mageik_revision():
    from benchmarks.phase_sources import novarupta_survey

    phases = nova.read_csv(nova.PHASES)
    opening = nova.read_csv(nova.REPORTED)
    revised = novarupta_survey(opening, phases)
    registered = next(r for r in datasets() if r["slug"] == "novarupta-1912")
    assert revised == nova.read_csv(nova.ROOT / "data" / registered["reported_file"])
    rows = {r["EvidenceID"]: r for r in revised}
    assert rows.keys() - {r["EvidenceID"] for r in opening} == {
        "KN60", "KN62", "SH-DM", "SH-BT", "SH-SP", "SH-SC", "FKB-IST",
        "SWAN-COVI", "SWAN-THFO", "SWAN-NAK", "SWAN-HAM", "SWAN-PIKE",
        "FEN2", "FEN3", "FEN4", "FEN5", "FEN6", "FEN7", "SHIP19",
        "RW-KD", "RW-SA", "RW-CH", "RW-PA", "RW-ST", "RW-OL", "RW-PY",
        "GR-CHIN", "GR-KAL", "G19-02", "G19-11", "G19-12", "G19-13", "G19-14",
        "G19-15", "G19-16", "G19-20", "EB-1912", "APA-NAK",
        "BB24", "BB25", "M13-DOU", "M13-TAK", "M13-UGA", "M13-MID", "M13-WOM", "M13-SPR", "M13-IZH",
        "RW-S31512", "RW-S31514", "RW-S31516", "RW-S31520", "RW-S31530", "RW-S31533", "RW-SH"}
    archived = {r["id"] for r in json.loads((nova.AUDIT / "archive-sites.json").read_text())["sites"]}
    assert "BB20" in archived and {"BB24", "BB25"}.isdisjoint(archived)
    for key in ("BB24", "BB25"):
        assert (rows[key]["Kind"], rows[key]["Thickness"]) == ("measurement", "2")
    for key, inches in {"RW-S31512": 4, "RW-S31514": 7, "RW-S31516": 4, "RW-S31520": 6,
                        "RW-S31530": 3, "RW-S31533": 3, "RW-SH": 1}.items():
        bed, = (r for r in phases if r["SectionID"] == key)
        assert bed["Kind"] == rows[key]["Kind"] == "lower_limit"
        assert bed["SectionCompleteness"] == "partial" and bed["ThicknessCompleteness"] == "minimum"
        assert bed["Limit_cm"] == rows[key]["Limit_cm"] and float(bed["Limit_cm"]) == round(2.54 * inches, 2)
    spit = rows["EB-1912"]
    assert (spit["Kind"], spit["Lower_cm"], spit["Upper_cm"]) == ("interval", "0.6", "1.4")
    ship, = (r for r in phases if r["SectionID"] == "APA-NAK")
    assert (ship["Kind"], ship["Limit_cm"], ship["SectionCompleteness"]) == ("lower_limit", "2.54", "partial")
    assert ship["PhaseAttribution"] == "unknown" and rows["APA-NAK"]["Limit_cm"] == ship["Limit_cm"]
    marks = nova.read_csv(nova.AUDIT / "kashvik.csv")
    assert Counter(r["Decision"] for r in marks) == {"use": 8, "hold": 14}
    assert rows["G19-20"]["Thickness"] == "3.048"
    for key, kind, thickness, limit in (("GR-CHIN", "upper_limit", "", "2.54"),
                                        ("GR-KAL", "measurement", "27.94", "")):
        bed, = [r for r in phases if r["SectionID"] == key]
        assert bed["SectionCompleteness"] == "complete"
        assert bed["SequenceScope"] == "undifferentiated_distal"
        for row in (bed, rows[key]):
            assert (row["Kind"], row["Thickness"], row["Limit_cm"]) == (kind, thickness, limit)
    for key, inches in {"RW-KD": 11, "RW-SA": 10, "RW-CH": 10, "RW-PA": 8,
                        "RW-ST": 12, "RW-OL": 9, "RW-PY": 4}.items():
        bed, = [r for r in phases if r["SectionID"] == key]
        minimum = key in {"RW-CH", "RW-PY"}
        assert bed["SectionCompleteness"] == ("partial" if minimum else "complete")
        assert rows[key]["Kind"] == ("lower_limit" if minimum else "measurement")
        assert float(rows[key]["Limit_cm" if minimum else "Thickness"]) == pytest.approx(inches * 2.54)
    assert (rows["FEN2"]["Lower_cm"], rows["FEN2"]["Upper_cm"]) == ("47.625", "50.165")
    assert (rows["FEN3"]["Lower_cm"], rows["FEN3"]["Upper_cm"]) == ("49.53", "52.07")
    assert rows["SHIP19"]["Limit_cm"] == "157.48"
    assert {k for k in rows if k.startswith("FEN") and rows[k]["Kind"] == "lower_limit"} == {
        "FEN4", "FEN5", "FEN6", "FEN7"}
    assert rows["SWAN-NAK"]["Limit_cm"] == "2" and not rows["SWAN-NAK"]["Thickness"]
    pike, = nova.read_csv(nova.AUDIT / "pike.csv")
    assert pike["SWAN_plot"] == "KATM_2015_01_S009"
    assert float(pike["base_cm"]) - float(pike["top_cm"]) == float(rows["SWAN-PIKE"]["Thickness"]) == 6.5
    for source in ("katmai-raws.csv", "katmai-vegetation.csv"):
        for pit in nova.read_csv(nova.SOURCE / source):
            row = rows[pit["EvidenceID"]]
            field = "Limit_cm" if pit["unit"] == "COa" else "Thickness"
            assert int(row[field]) == int(pit["base_cm"]) - int(pit["top_cm"])
    assert rows["FKB-IST"]["Thickness"] == "20"
    assert [r["EvidenceID"] for r in opening if r != rows[r["EvidenceID"]]] == ["S5"]
    assert (rows["S5"]["Kind"], rows["S5"]["Limit_cm"], rows["S5"]["Thickness"]) == (
        "lower_limit", "341", "")
    assert [rows[k]["Thickness"] for k in ("KN60", "KN62", "SH-SC")] == ["27.94", "30.48", "4"]
    for key, lo, hi in (("SH-BT", "2", "5"), ("SH-DM", "1", "4"), ("SH-SP", "1", "4")):
        assert (rows[key]["Kind"], rows[key]["Lower_cm"], rows[key]["Upper_cm"]) == ("interval", lo, hi)
    for key, unit, cm in (("S14", "D", "220"), ("PP46", "AshI", "14")):
        bed, = [r for r in phases if r["SectionID"] == key]
        assert (bed["Phases"], bed["Thickness"], bed["SectionCompleteness"]) == (unit, cm, "partial")


def test_phase_contacts_close_within_each_exposure():
    parts = nova.read_csv(nova.PHASES)
    for totals in nova.summed_profiles()[:8]:
        key = "S" + totals["section"]
        group = [r for r in parts if r["SectionID"] == key]
        assert all(r["EvidenceID"] != key for r in group)
        for unit, column in zip(("AB", "CDE", "FGH"), ("AB_cm", "CDE_cm", "FGH_cm")):
            cm = sum(float(r["Thickness"] or r["Limit_cm"]) for r in group if r["Phases"][0] in unit)
            assert cm == pytest.approx(float(totals[column] or 0), abs=.003)
    for key, total in (("PP25", 244), ("PP45", 96)):
        assert sum(float(r["Thickness"]) for r in parts if r["SectionID"] == key) == total


def test_falling_mountain_fall_only_subtotals():
    rows = nova.read_csv(nova.PHASES)
    for key, cm in (("95-4", 967), ("97-11", 690), ("95-5", 768)):
        beds = [r for r in rows if r["SectionID"] == key]
        assert len(beds) == 4 and {r["SectionCompleteness"] for r in beds} == {"partial"}
        assert len({(r["Lon"], r["Lat"]) for r in beds}) == 1
        assert sum(int(r["Thickness"]) for r in beds) == cm
        assert [r["Phases"] for r in beds].count("F") == 1


def test_houghton_photo_scales_and_station_bearings():
    expected = {"94-Z": ("Fall1", 400, 900, 145), "97-11": ("F", 260, 1200, 178),
                "94-F": ("Fall2", 280, 1075, 125), "97-72": ("Fall2B", 140, 1600, 260),
                "97-6": ("Fall2", 270, 1850, 67.5), "97-7": ("Fall2", 185, 2050, 67.5)}
    rows = [r for r in nova.read_csv(nova.PHASES) if "Houghton" in r["Reference"]]
    assert len(rows) == len(expected) and expected.keys().isdisjoint(by_id("principal"))
    for r in rows:
        unit, thickness, distance, bearing = expected[r["SectionID"]]
        az, _, metres = nova.GEOD.inv(*nova.VENT, float(r["Lon"]), float(r["Lat"]))
        assert metres == pytest.approx(distance, abs=.01)
        assert az % 360 == pytest.approx(bearing, abs=.001)
        assert (r["Phases"], float(r["Thickness"])) == (unit, thickness)
        assert ("ENE proxy" in r["Reference"]) == (bearing == 67.5)


@pytest.mark.parametrize("offset", [-5.e-8, 5.e-8])
def test_round_trip_noise_cannot_change_zero_residuals(monkeypatch, offset):
    # Perturb inverse distances in metres, well below the 0.1 m display precision.
    original = nova.GEOD

    class ShiftedDistance:
        fwd = original.fwd

        def inv(self, *args):
            az, back, distance = original.inv(*args)
            return az, back, distance + offset

    monkeypatch.setattr(nova, "GEOD", ShiftedDistance())
    path = nova.AUDIT / "localities.csv"
    assert nova.build()[path] == path.read_bytes()
    offsets = {r["id"]: r["distance_residual_km"] for r in nova.read_csv(path)}
    assert "-0.0000" not in offsets.values()
    assert offsets["S2"] == "0.0000" and offsets["S66"] == "-2.1528"


def test_bracketed_cores_and_relocated_positions():
    rows = by_id("principal")
    assert float(rows["656K2"]["Limit_cm"]) == 1
    assert float(rows["657K1"]["Thickness"]) == 17
    assert float(rows["662K1"]["Thickness"]) == 2
    assert float(rows["650K1"]["Lat"]) == pytest.approx(57 + 55/60)
    assert float(rows["651K1"]["Lon"]) == pytest.approx(-153 - 52.6/60)
    assert float(rows["P-SHARATIN"]["Lat"]) == pytest.approx(57.458095)
    assert float(rows["P-MARKA"]["Thickness"]) == 26
    assert float(by_id("mixed-cap")["657K1"]["Thickness"]) == 25
    assert float(by_id("focus")["BB20"]["Thickness"]) == 7


def test_katmai_river_sections_have_distinct_identities_at_one_position():
    sites = {r["id"]: r for r in nova.read_csv(nova.AUDIT / "localities.csv")}
    a, b = sites["S7"], sites["S76H"]
    assert a["accepted_id"] == "S7" and not b["accepted_id"]
    assert (a["latitude"], a["longitude"]) == (b["latitude"], b["longitude"])
    assert "K-1089" in b["reference"] and b["reported_cm"] == "5"


def test_selected_layer_samples_count_once():
    rows = by_id("endpoints")
    extra = rows.keys() - by_id("principal").keys()
    assert len(extra) == 13 and all(rows[k]["Kind"] == "lower_limit" for k in extra)
    assert extra.isdisjoint({"S70E", "S70H", "S76H"})
    assert float(rows["S70EH"]["Limit_cm"]) == 20
    assert rows.keys() - by_id("distinct").keys() == {"S37H", "S84H"}
    assert rows.keys() - by_id("withhold-endpoints").keys() == study.PROFILES
    assert by_id("land-no-soils").keys() == by_id("land").keys() & by_id("no-soils").keys()


def test_fitted_challenges_have_matching_inputs_and_stable_integrals():
    cases = pd.read_csv(nova.AUDIT / "sensitivity.csv", index_col="run")
    assert tuple(cases.index) == study.CASES and len(cases) == 42
    assert cases.regional_pass.all()
    for name, row in cases.iterrows():
        sample, meta = study.inputs(name)
        assert row.sites == len(sample.xy)
        assert row.input_sha256 == meta["input_sha256"]
    for name in study.FIXED:
        pair = cases.loc[[name.removesuffix("-polar"), name]]
        assert pair.input_sha256.nunique() == 1
        assert list(pair["mode"]) == ["local-direction", "crosswind-polar"]
    bands = [k + "_km3" for k in study.BANDS]
    np.testing.assert_allclose(cases[bands].sum(axis=1), cases.km3)
    for field in ["km3", *bands, "area_1_km2", "area_10_km2"]:
        tol = .002 if field.endswith("_km2") else .00001
        np.testing.assert_allclose(cases[field], cases["coarse_" + field], rtol=tol)
    assert cases.at["focus", "km3"] > 1.2 * cases.at["principal", "km3"]
    assert cases.at["land-no-soils", "area_10_km2"] > 1.5 * cases.at["principal", "area_10_km2"]


def test_same_four_sections_withheld_across_treatments():
    probes = pd.read_csv(nova.AUDIT / "site-checks.csv").set_index(["run", "id"])
    assert probes.index.is_unique
    assert len(probes) == len(study.CASES) * len(study.TESTS)
    survey = by_id("principal")
    errors = pd.read_csv(nova.AUDIT / "withheld.csv")
    factors = {}
    for name, group in errors.groupby("run"):
        assert set(group.id) == study.PROFILES and len(group) == 4
        assert study.PROFILES.isdisjoint(by_id(name))
        for r in group.itertuples():
            probe = probes.loc[name, r.id]
            assert not probe.included and probe.median_cm == r.predicted_cm
            assert float(survey[r.id]["Thickness"]) == r.observed_cm
            assert r.abs_log_error == pytest.approx(abs(log(r.predicted_cm / r.observed_cm)))
            assert r.twofold_miss and 2 * r.predicted_cm < r.observed_cm
        factors[name] = exp(group.abs_log_error.mean())
    assert factors == pytest.approx({"withhold": 4.7683, "withhold-endpoints": 16.4029,
                                    "withhold-endpoints-polar": 16.5804, "withhold-no-minima": 18.047},
                                   abs=.0001)


def test_log_cards_retain_pixels_and_terrain_dimensions():
    assert len(nova.read_csv(nova.AUDIT / "picks.csv")) == len(nova.read_csv(nova.SOURCE / "contacts.csv")) == 83
    names = set()
    for name, image in plates():
        names.add(name)
        with Image.open(nova.AUDIT / "logs" / name) as saved:
            assert image.size == saved.size
            # Ignore the header and labels, which depend on the local font renderer.
            if name != "numbered.png":
                box = (30, 88, 662, image.height - 8)
                assert image.crop(box).tobytes() == saved.convert("RGB").crop(box).tobytes()
    assert names == {"numbered.png", *(f"S{i}.png" for i in range(1, 10))}
    assert terrain.layers().keys() == terrain.WINDOWS.keys()
    for key, (w, s, e, n, dx, dy) in terrain.WINDOWS.items():
        assert terrain.layers()[key].shape == (round((n-s)*dy), round((e-w)*dx))


def test_thin_volume_handles_plateaus_and_repeated_crossings():
    # The threshold itself is excluded, including a constant cell of positive area.
    assert bounds([0, 2], [[0], [0]], 1., 2) == pytest.approx([0, 0])
    assert bounds([0, 2], [[-1], [-1]], .1, 2) == pytest.approx([0, 0])
    # T = exp(|r-1| - 1/2). On (1/2, 3/2) the contributions at 1±u combine.
    exact = 4 * pi * (1 - exp(-.5)) * 1.e-5
    field = np.array([[.5], [-.5], [.5]]) / log(10.)
    assert bounds([0, 1, 2], field, 1., 2) == pytest.approx([exact, exact])
    with pytest.raises(ValueError):
        bounds([0, 2, 1], field, 1., 1)


def test_periodic_envelopes_tighten_and_bracket_direct_quadrature():
    # Two equal angular sectors. Each sweeps log T from -1 to 1 or back.
    field = np.array([[-1, 1], [-1, 1]]) / log(10.)
    exact = 2 * pi * (1 - exp(-1)) * 1.e-5
    low, high = bounds([0, 2], field, 1., 2)
    a, b = bounds([0, 2], field, 1., 16)
    assert low < a < exact < b < high
    checked = report(study.PACKET, subdivisions=4, check_order=4)
    lo, hi = checked["below_km3"]
    assert 6.57 < lo < checked["gauss_below_km3"] < hi < 6.68
    assert checked["gauss_map_km3"] == pytest.approx(20.5300878282)
    assert checked["fraction_of_map"][0] > .32


def test_crossings_and_conditional_upper_limit():
    from benchmarks.novarupta_reach import CASES, LEVELS, RAYS, inputs

    runs = pd.read_csv(nova.AUDIT / "reach.csv")
    assert set(runs.run) == set(CASES)
    assert set(runs.anchor) == set(RAYS)
    assert set(runs.cm) == set(LEVELS)
    assert runs.regional_pass.all()
    assert (runs.outer_km.isna() == (runs.segments == 0)).all()
    for name, group in runs.groupby("run"):
        assert set(group.input_sha256) == {inputs(name)[1]["input_sha256"]}
    rays = runs.pivot(index=["run", "anchor", "cm"], columns="stride", values="outer_km")
    assert rays.shape == (96, 2)
    np.testing.assert_allclose(rays[1], rays[2], atol=.022, equal_nan=True)
    assert rays[1].loc["endpoints", :, 100].isna().all()
    assert rays[1].loc["principal", :, 100].notna().all()
    distance = rays[1].xs(("BB20", 1), level=("anchor", "cm"))
    assert distance["upper"] < distance["principal"] < distance["focus"]
    assert runs[runs.run == "upper"].km3.iloc[0] == pytest.approx(20.0217, abs=.0001)
