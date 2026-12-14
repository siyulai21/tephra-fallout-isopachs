"""Regression checks on the 1955 Hōei tables, transfers and volume support."""
from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks import pacific_hoei_tsuya as survey
from benchmarks import pacific_hoei_tsuya_area as bands
from benchmarks import pacific_hoei_tsuya_terrain as terrain
from benchmarks.european_airfall import read_csv


def rows(name):
    return read_csv(survey.OUTPUT/(name+".csv"))


def test_tsuya_offline_regeneration_and_digests():
    for label, build in (("survey", survey.build), ("area", bands.build)):
        outputs = build()
        survey.save(outputs, verify=True)
        meta = json.loads(outputs[survey.OUTPUT/(label+"-provenance.json")])
        assert meta["outputs_sha256"] == {p.name: sha256(b).hexdigest() for p, b in outputs.items()
                                          if p.suffix == ".csv"}
        assert meta["paper"]["doi"] == "10.15083/0000034019"


def test_tsuya_numbered_preservation_and_limitations():
    notes = rows("survey")
    assert [int(r["number"]) for r in notes] == list(range(1, 34))
    assert all(not r["Ho_Ia_cm"] for r in notes)
    assert [sum(bool(r[key]) for r in notes) for key in
            ("basaltic_cm", "acidic_cm", "both_components_cm", "historical_from_cm")] == [22, 11, 9, 15]
    assert [r["field_location"] for r in notes].count("fraction") == 25
    assert all(not r["latitude"] for r in notes[28:]) and all(r["latitude"] for r in notes[:28])
    site = {int(r["number"]): r for r in notes}
    assert site[1]["acidic_status"] == "unlisted" and site[2]["basaltic_status"] == "unlisted"
    assert site[6]["basaltic_status"] == "unmeasured"
    assert site[6]["acidic_cm"] == "100" and not site[6]["both_components_cm"]
    assert not site[9]["measured_components_sum_cm"] and site[9]["large_ejectum"] == "5>"
    assert site[10]["both_components_cm"] == "256" and site[10]["historical_from_cm"] == "400"
    assert [r["id"] for r in notes if r["conflict"]] == ["TS55-13"]
    assert (site[13]["basaltic_cm"], site[13]["both_components_cm"], site[13]["both_fig4_cm"]) == ("0", "2", "20")
    assert site[18]["acidic_status"] == "uncertain"
    assert [(r["historical_from_cm"], r["historical_to_cm"]) for r in notes[29:31]] == [("6", "12"), ("9", "12")]
    assert site[33]["historical_uncertain"] == "True"


def test_tsuya_terrain_and_cross_survey_neighbours():
    archive = json.loads(terrain.TERRAIN.read_bytes())
    assert archive["water_pixels"] == 25623 and len(archive["tiles"]) == 48
    info = terrain.seed(terrain.controls()["fig4"])
    assert len(info["lake"]) == 36
    lonlat = survey.station_solutions(info, archive["fits"])
    assert all(ll.shape == (28, 2) for ll in lonlat.values())
    cells = terrain.positions(archive["fits"]["affine"]["beta"], info, terrain.stations())
    assert np.allclose(cells, [terrain.grid(*p) for p in lonlat["affine"]], atol=1.e-7, rtol=0)
    assert {f"{r},{c}" for r, c in terrain.neighbours(dict(enumerate(cells)))} == set(archive["cells_m"])
    fits = {r["mode"]: r for r in rows("alignments")}
    assert tuple(fits) == terrain.MODES
    assert fits["affine"]["fitted_ink"] == "11706"
    assert float(fits["affine"]["all_score"]) > float(fits["similarity"]["all_score"]) > float(fits["frame"]["all_score"])
    assert float(fits["no_lake"]["shore_mean_m"]) < 40 < float(fits["frame"]["shore_mean_m"])
    assert float(fits["no_lake"]["station_max_shift_m"]) < 7
    assert [r["number"] for r in rows("stations") if not r["area"]] == ["3", "4", "7"]
    links = {(r["number"], r["survey"], r["identifier"]): r for r in rows("neighbours")}
    assert links["6", "B", "B047"]["opening"] == "47"
    assert links["6", "KML", "88"]["opening"] == "35kg/m^2"
    assert links["9", "KML", "6"]["separation_m"] == "1619.1"
    assert links["9", "KML", "6"]["within_800m"] == "False"
    assert links["16", "KML", "29"]["separation_m"] == "79.7"
    assert links["20", "KML", "16"]["separation_m"] == "149.0"
    assert links["20", "Midono", "NK86"]["separation_m"] == "378.2"


def test_tsuya_dated_depths_remain_separate():
    timeline = rows("accounts")
    assert len(timeline) == 24 and len(set(r["entry"] for r in timeline)) == 21
    assert not any(r["Ho_Ia_cm"] or r["matched_site"] for r in timeline)
    depths = [r for r in timeline if r["minimum_cm"]]
    assert [r["status"] for r in depths] == ["drifted", "five_days"]
    assert [(float(r["minimum_cm"]), float(r["maximum_cm"])) for r in depths] == [(.5, 1), (300, 400)]
    assert [r["table_II_historic_cm"] for r in depths] == ["3", "400"]
    assert depths[0]["table_II_uncertain"] == "True"
    assert {r["date_1707"] for r in timeline if r["status"] == "unreported"} == {"Dec21", "Dec28"}


def test_tsuya_different_reductions_and_crystal_separates():
    analyses = rows("chemistry")
    assert [float(r["SiO2"]) for r in analyses] == [51.2512, 64.261, 64.788, 68.523, 69.4964]
    for r in analyses:
        total = sum(float(r[k]) for k in survey.OXIDES if k != "Fe2O3")
        assert total == pytest.approx(100., abs=.00051)
        assert float(r["dry_sum"])+float(r["listed_water"]) == pytest.approx(float(r["printed_total"]))
    assert [r["binary_percent"] for r in rows("crystals")] == ["83.559", "75.638"]
    trial = rows("subtraction")
    assert trial[0]["A_from_VII"] == "65.02343"
    assert max(abs(float(r["A_difference"])) for r in trial) < .052
    assert max(abs(float(r["B_difference"])) for r in trial) == .066


def test_tsuya_component_volume_reproduces_one_band():
    entries = rows("bands")
    assert entries[4]["enclosed_km2"] == "168.191" and entries[7]["enclosed_km2"] == "6243.751"
    assert [float(r["difference_m3"]) for r in entries] == [0, 0, 0, 500, 0, 0, 500, -200]
    assert sum(float(r["volume_km3"]) for r in entries) == pytest.approx(.847180)
    assert sum(float(r["direct_km3"]) for r in entries) == pytest.approx(.8471808, abs=1.e-10)
    one, all_inner = rows("acidic-volume")
    assert one["support"] == "V" and one["matches_printed"] == "True"
    assert float(one["acidic_km3"]) == .007645 and float(one["acidic_share_percent"]) > 6
    assert all_inner["support"] == "I–V" and all_inner["matches_printed"] == "False"
    assert float(all_inner["acidic_km3"]) == .0168191 and float(all_inner["acidic_share_percent"]) < 4


def test_tsuya_local_lines_and_placement_conflicts():
    local = rows("local-area")
    assert len(local) == 100
    for level in range(1, 6):
        subset = [r for r in local if int(r["thickness_m"]) == level]
        areas = [float(r["area_km2"]) for r in subset]
        assert min(areas) < float(subset[0]["published_km2"]) < max(areas)
    assert max(float(r["higher_outside_percent"]) for r in local) < .09
    points = rows("contour-checks")
    conflicts = {r["number"]: r["paired_conflicts_m"] for r in points if r["paired_conflicts_m"]}
    assert conflicts == {"10": "3", "20": "2"}
    assert points[0]["closure_sensitive_m"] == "3 4 5"
    assert points[9]["inside_3m_signed_m"] == "1711.1" and points[19]["inside_2m_signed_m"] == "1708.4"


def test_tsuya_outer_band_and_alternative_eastern_boundary():
    lines = bands.planar_lines(bands.graticule(terrain.controls()["fig2"]))
    assert set(lines) == {139, 140, 35, 36}
    for upper in (0, 1):
        lon, lat = (139+upper, 35+upper)
        m, b = lines[lon]
        n, c = lines[lat]
        x = (m*c+b)/(1-m*n)
        assert np.allclose(bands.geographic((x, n*x+c), lines), [lon, lat], rtol=0, atol=1.e-8)
    regional = rows("regional-area")
    caps = [r for r in regional if r["scale"] == "graticule" and r["cap"] == "historical_reference"]
    assert len(caps) == 2 and caps[1]["ten_cm_km2"] == ""
    for r in caps:
        assert float(r["longitude"]) == pytest.approx(139+44/60+40.502/3600, abs=1.e-7)
        assert 4700 < float(r["wedge_km2"]) < 4750
        assert 2600 < float(r["outer_band_km2"]) < 2700
        assert 139.89 < float(r["lon_to_match_all"]) < 139.90
        assert 139.70 < float(r["lon_to_match_eighth_as_all"]) < 139.71
        assert .801 < float(r["cap_only_km3"]) < .803
    assert max(float(r["one_m_km2"]) for r in rows("regional-inset")) < 160
    check = {r["cumulative_target"]: r for r in rows("second-reader") if r["scale"] == "bar"}
    assert check["all"]["x_for_target"] == "1161.88" and check["VIII"]["x_for_target"] == "988.28"
    scenarios = rows("volume-sensitivity")
    historical = [float(r["sum_km3"]) for r in scenarios if r["cap"] == "historical_reference"]
    assert len(scenarios) == 240 and len(historical) == 60
    assert (min(historical), max(historical)) == (.7950561, .8745031)
