"""Distinguish mapped, measured and inferred horizons in the Hōei papers."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json

import pytest

from benchmarks.european_airfall import read_csv
from benchmarks import pacific_hoei_makuiwa as forest
from benchmarks import pacific_hoei_miyaji as maps
from benchmarks import pacific_hoei_nihon as paper


@pytest.mark.parametrize("source", [maps, forest, paper])
def test_article_replay(source):
    files = source.build()
    for path, data in files.items():
        assert path.read_bytes() == data
    receipt = json.loads(files[source.OUTPUT/"provenance.json"])
    key = "table_sha256" if source is paper else "tables_sha256"
    assert receipt[key] == {p.name: sha256(data).hexdigest() for p, data in files.items() if p.suffix == ".csv"}


def test_tick_fit_satisfies_exact_normal_equations():
    # Fig. 4B longitude. Check the fit against native tick coordinates, with
    # no reliance on the normal-equation solver or any rounded receipt.
    ticks = [(side, x, y, Fraction(138) + Fraction(minutes, 60))
             for side, picks in enumerate(maps.TICKS["B"][:2])
             for (x, y), minutes in zip(picks, range(45, 66, 5), strict=True)]
    a, b, c = maps.tick_coefficients(ticks)
    assert c == Fraction(13313534593727183, 96078466099332)
    assert maps.tick_coefficients(ticks[::-1]) == (a, b, c)
    for col in range(3):
        error = sum((a * Fraction(x) + b * Fraction(y) + c - z)
                    * (Fraction(x), Fraction(y), 1)[col] for _, x, y, z in ticks)
        assert error == 0
    with pytest.raises(ValueError, match="Degenerate"):
        maps.tick_coefficients(ticks[:2])
    with pytest.raises(ValueError, match="sub-minute"):
        maps.tick_coefficients([*ticks, (0, 20, 15, 138.001)])


def test_maps_separate_horizons_and_particle_sizes():
    rows = read_csv(maps.OUTPUT/"marks.csv")
    by_id = {r["mark"]: r for r in rows}
    assert len(by_id) == len(rows) == 144
    assert Counter(r["mark"][0] for r in rows if r["basal_cm"]) == {"R": 8, "B": 75}
    assert Counter(r["printed"] for r in rows if not r["basal_cm"] and r["mark"][0] == "R") == {
        "+": 6, "open": 11,
    }
    assert sum(bool(r["mp_mm"]) for r in rows) == 71
    assert sum(r["mp_exceeds_thickness"] == "True" for r in rows) == 16
    assert sum(r["ml_exceeds_thickness"] == "True" for r in rows) == 7
    assert sum(bool(r["md_phi"]) for r in rows) == 45
    assert all(r["basal_cm"] != "0" for r in rows)
    assert by_id["B060"]["preserved_cm"] == ">450"
    assert by_id["B060"]["mp_mm"] == "750"
    assert by_id["B060"]["basal_cm"] == "60"
    assert by_id["B075"]["md_phi"] == "-4.8?"
    assert by_id["B075"]["basal_cm"] == "1"
    assert by_id["A024"]["preserved_cm"] == "245"
    assert by_id["A024"]["earlier_transcript_cm"] == "265"


def test_independent_mark_positions_and_paired_maps():
    marks, grains, _, _ = maps.tables()
    reread = {r["mark"]: r for r in marks if r["second"]}
    assert len(reread) == 88
    assert [(k, reread[k]["reviewed"]) for k in ("B033", "B054", "B065", "B075")] == [
        ("B033", "18"), ("B054", "8"), ("B065", "45"), ("B075", "1"),
    ]
    assert all(r["reading"] for r in grains if r["linked"])
    ties = read_csv(maps.OUTPUT/"alignments.csv")
    assert Counter(r["register"] for r in ties) == {
        "A to B": 34, "A to H": 44, "A to H-revised": 44, "B to M": 57,
        "B to L": 61, "B to D": 45, "R to V": 14,
    }
    assert [(r["register"], r["match"]) for r in ties if r["agrees"] == "False"] == [
        ("A to H", "MY88-H098"),
    ]


def test_particle_densities_are_separate_from_bulk_density():
    grains = read_csv(maps.OUTPUT/"particle-density.csv")
    ties = read_csv(maps.OUTPUT/"density-alignments.csv")
    assert len(grains) == 25 and len(ties) == 69
    assert all(p["expected"] == p["nearest"] and float(p["held_out_error_px"]) < 4 for p in ties)
    assert [p["mark"] for p in grains if not p["linked"]] == ["T007", "T023"]
    assert [p["mark"] for p in grains if not p["porosity_mark"]] == ["T008", "T018"]
    assert [(p["mark"], p["apparent_read"], p["compatible_reading"]) for p in grains
            if p["porosity_mark"] and p["apparent_read"] != p["compatible_reading"]] == [
        ("T009", "0.63", "0.68"), ("T011", "0.32", "0.82"),
    ]
    for p in grains:
        if p["porosity_mark"]:
            assert round(100*(1-float(p["compatible_reading"])/float(p["true_read"]))) == int(p["porosity_read"])
    reported = json.loads((maps.OUTPUT/"provenance.json").read_text())["section_6_page_26"]
    assert round(reported["ho_ia_tonnes"]/(reported["ho_ia_km3"]*1e9), 2) == reported["calculated_ho_ia_mean_bulk_g_cm3"]
    assert reported["ho_ia_km3"] < reported["whole_km3"]


def test_forest_positions_and_scenarios():
    records = read_csv(forest.OUTPUT/"registration.csv")
    assert [r["place"] for r in records if r["anchor"] == "True"] == ["MK2"]
    sites = {r["place"]: r for r in records}
    assert float(sites["MK4_northwest"]["check_m"]) < 17
    assert float(sites["summit"]["check_m"]) < 6
    assert sites["MK5"]["dem_m"] == "1629.93"
    placements = read_csv(forest.OUTPUT/"placements.csv")
    assert [float(r["to_MK5_m"]) for r in placements] == [0., 479.41, 126.96, 156.97]
    assert all(float(r["to_MK5_m"]) < float(r["to_62_m"]) for r in placements[2:])
    relief = read_csv(forest.OUTPUT/"relief.csv")
    assert [float(r["nearest_difference_m"]) for r in relief] == [-19.9, -103.23, -.07, -68.16, 34.63, 48.41]
    info = json.loads((forest.OUTPUT/"provenance.json").read_text())
    assert info["kml_40_A_to_D_cm"] == [60, 340, 50, 40]
    assert info["basal_range_general_cm"] == [10, 70]
    assert info["alternate_basal_spot_cm"] == 7
    assert info["paired_whole_1984"] == ">450"
    rows = read_csv(forest.OUTPUT/"profiles.csv")
    assert [(r["place"], r["read_cm"]) for r in rows if r["horizon"] == "Ho-Ia"] == [
        ("MK4", "50.791"), ("MK2", "50.791"), ("MK5", "49.192"),
    ]


def test_table_matches_coordinates_and_graphics():
    locations = read_csv(paper.OUTPUT/"stations.csv")
    assert [r["kml_site"] for r in locations] == ["DND", "ICHIKIZUKA", "MDN01", "SPEED"]
    rows = read_csv(paper.OUTPUT/"units.csv")
    by_unit = {(r["station"], r["unit"]): r for r in rows}
    for site, a, expected in [
        ("DND", "17.0", [35, 90, 170, 207]), ("SPEED", "3.5", [4.5, 20.5, 61.5, 31.5])
    ]:
        layer = by_unit[site, "A"]
        assert layer["table_cm"] == a
        assert layer["magill_within_half_tick"] == "True"
        assert abs(float(layer["figure3_cm"])-float(a)) < .3
        assert [float(by_unit[site, k]["table_cm"]) for k in paper.GROUPS] == expected
        assert float(by_unit[site, "HS"]["table_cm"]) == sum(expected)
        assert by_unit[site, "HS"]["magill_within_half_tick"] == "False"
    assert by_unit["SPEED", "A"]["kml_number"] == "4"
    assert by_unit["SPEED", "D"]["table_cm"] == ""
    assert by_unit["SPEED", "D"]["magill_cm"] == "2.032151"
    assert by_unit["SPEED", "Ho-II"]["phases_in_table"] == "CEF"
    assert by_unit["DND", "J"]["table_cm"] == "30.0"
    assert by_unit["DND", "J"]["kml_number"] == ""
    assert by_unit["DND", "N"]["table_cm"] == "72.0"
    assert by_unit["DND", "N"]["figure3_cm"] == "61.34"


def test_starred_intervals_and_depth_order():
    panels = paper.load()
    rows = read_csv(paper.SOURCE/"rows.csv")
    dots = read_csv(paper.SOURCE/"fig5-marks.csv")
    profile, summary = paper.profiles("6", panels, rows, dots)
    assert (summary["intervals"], summary["measured_sizes"], summary["prose_sizes"]) == (48, 43, 46)
    assert summary["n_centres_above_figure5_contact"] == ["17", "18"]
    assert [r["mid_cm"] for r in profile[16:19]] == [137, 142, 176]
    assert len([r for r in profile if r["md_phi"] == "*" and not r["fig5_x_px"]]) == 5
    assert sum(float(r["cm"]) for r in profile if r["md_phi"] == "*") == 4.5
    _, summary = paper.profiles("28", panels, rows, dots)
    assert (summary["intervals"], summary["measured_sizes"], summary["prose_sizes"]) == (31, 29, 30)
    with pytest.raises(ValueError, match="cannot be paired"):
        paper.profiles("6", panels, rows, dots[1:])
    with pytest.raises(ValueError, match="row count"):
        paper.profiles("6", panels, rows[1:], dots)
    rows[15]["cm"] = "15.0"
    with pytest.raises(ValueError, match="alignment"):
        paper.profiles("6", panels, rows, dots)
