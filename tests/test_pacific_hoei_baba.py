"""Can the 2022 field assignment and its geographic and age tests be replayed?"""
from collections import Counter
from hashlib import sha256
import json

import numpy as np

from benchmarks import pacific_hoei_baba as field
from benchmarks import pacific_hoei_baba_map as georef
from benchmarks.european_airfall import read_csv


def rows(name):
    return read_csv(field.OUTPUT/(name+".csv"))


def test_offline_alignment_and_lab_replay():
    for build, key in [(georef.build, "map"), (field.build, "unit")]:
        results = build()
        for path, data in results.items():
            assert data == path.read_bytes()
        meta = json.loads(results[field.OUTPUT/(key+"-provenance.json")])
        assert meta["tables_sha256"] == {
            p.name: sha256(b).hexdigest() for p, b in results.items() if p.suffix == ".csv"
        }


def test_geographic_controls_and_held_regions():
    info = json.loads(georef.RECEIPT.read_bytes())
    assert len(info["tiles"]) == 12
    assert info["coarse_xy"] == [411, 435]
    locations = georef.check_points(info["fits"])
    assert set(locations) == set(georef.marks()) | {"I", "II", "III"}
    assert set(info["cells_m"]) == {f"{r},{c}" for r, c in georef.neighbours(locations)}
    for pos in locations.values():
        assert np.allclose(georef.grid(*georef.ll(pos)), pos, atol=1e-8, rtol=0)
    stations = {r["symbol"]: r for r in rows("symbols")}
    opening = stations["opening"]
    assert (opening["longitude"], opening["latitude"]) == ("138.7488155", "35.3406425")
    assert float(stations["Loc2"]["elevation_m"]) < 2400 < float(stations["Loc1"]["elevation_m"])
    assert float(opening["elevation_m"]) > 2460
    assert 220 < float(stations["II"]["to_opening_m"]) < 230
    assert 700 < float(stations["III"]["to_opening_m"]) < 710
    fits = {r["mode"]: r for r in rows("alignments")}
    assert set(fits) == set(georef.PARAMETERS)
    assert float(fits["similarity"]["r"]) > float(fits["translation"]["r"])
    assert all(float(r["opening_shift_m"]) < 7 for k, r in fits.items() if k != "translation")


def test_geographic_checks_do_not_force_the_tie():
    gaps = {(r["baba"], r["comparison"]): float(r["distance_m"]) for r in rows("distances")}
    assert 120 < gaps["MK2", "KML60"] < 125
    assert 100 < gaps["Loc4", "MK2"] < 130
    assert gaps["MK5", "B065-station"] < 12
    assert gaps["MK5", "B065-block"] < 55 < gaps["MK5", "B065-published"]
    assert min(gaps["Loc5", f"KML{k}"] for k in (61, 62)) > 190


def test_chemistry_crosschecks_individual_fragments_and_distinct_coordinate_keys():
    samples = rows("normalized")
    assert len({r["sample"] for r in samples}) == len(samples) == 15
    assert Counter(r["unit"] for r in samples) == Counter("987776654433332")
    for row in samples:
        assert abs(float(row["sum_minus_total"])) <= .02
        assert abs(sum(float(row[k]) for k in field.MAJOR)-100) < .0005
    proximal = [r for r in samples if r["unit"] in ("2", "3")]
    assert [float(r["ten_oxide_sum"]) for r in proximal] == [99.13, 98.31, 98.58, 98.93, 98.97]
    assert all(float(r["to_symbol_m"]) > 190 and float(r["to_Ho05_m"]) < 6 for r in proximal[:-1])
    banded = proximal[-1]
    assert banded["chart_symbol"] == "Loc4" and 32 < float(banded["to_symbol_m"]) < 33
    assert round(float(banded["SiO2"]), 1) == 66.6
    a, b = rows("comparison")
    assert float(a["white_pct"]) > float(a["brown_pct"]) > 10
    assert float(b["brown_pct"]) > float(b["white_pct"]) > 20
    assert all(float(r["Fig1_low_SiO2"]) < float(banded["SiO2"]) < float(r["Fig1_high_SiO2"])
               for r in (a, b))
    assert float(b["Fig12_plus_SiO2"]) < float(b["Fig1_low_SiO2"])
    chart = {r["bed"]: r for r in rows("dainichido-2004")}
    assert (chart["Ho-Ia"]["min_graphic_cm"], chart["Ho-Ia"]["max_graphic_cm"]) == ("16", "21")
    assert 434 <= float(chart["All"]["chart_cm"]) <= 442


def test_no_implicit_zeros_or_surges_in_fallout():
    observations = rows("field")
    assert all(r["use_as_fall_A"] == "False" for r in observations)
    assert all(r["from_cm"] == r["to_cm"] == "" for r in observations
               if r["relation"] in ("unclear", "unconfirmed"))
    info = {(r["loc"], r["unit"]): r for r in observations}
    assert len(info) == len(observations) == 21
    assert info["Loc2", "1"]["material"] == "probable surge"
    assert info["Loc3", "3"]["from_cm"] == "600.0" and not info["Loc3", "3"]["to_cm"]
    assert info["Loc4", "2"]["from_cm"] == "20.0" and info["Loc4", "2"]["to_cm"] == "40.0"
    assert info["Loc5", "2"]["from_cm"] == "0.0" and info["Loc5", "2"]["distal_comparison"] == "B"


def test_chronology_sign_ambiguity_and_wood_age():
    analytical = rows("chronology")
    assert [float(r["omitted_minus_y"]) for r in analytical] == [-61.91, 19.43]
    assert all(r["includes_1707"] == "False" and float(r["signed_as_printed_y"]) > 750 for r in analytical)
    primary = read_csv(field.SOURCE/"charcoal.csv")
    assert all(float(r["delta13C_printed"]) > 0 for r in primary)
    fixed = {(r["sample"], r["curve"], int(r["ring_age_at_1707_y"])):
             float(r["measured_minus_expected_sd"]) for r in rows("growth-year-check")}
    for curve in ("IntCal13", "IntCal20"):
        assert fixed["181017-02", curve, 0] > 2
        assert fixed["181102-01", curve, 0] > 10
        assert abs(fixed["181017-02", curve, 25]) < .3
        assert abs(fixed["181102-01", curve, 75]) < 1
