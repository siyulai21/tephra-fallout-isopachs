"""Offline checks of the Walker source audit. No scan, GIS archive or fit."""
import csv
from collections import Counter
from hashlib import sha256
from math import exp, log, sqrt

import pytest

from benchmarks import aniakchak_1931_walker as w
from benchmarks import aniakchak_1931_walker_fines as f


def test_registered_inputs_and_full_replay(tmp_path):
    for file, digest in {
        "PLAN.md": "27a0232e43080f174bf6922ddf382506e0b171baaf8605794c8bba9e4da1a72c",
        "native-spans.csv": "ceea637f1a32614d16b7bff3fbc06b14b52b7e736fad54652a02012b42d035de",
        "contour-points.csv": "90b609f0c1f5c8d094b7da69b2283ff852d6c748c3a012961ce8ab065279fc7a",
        "../sieve/readings.csv": "2c5c68b6371c0103141b876bcffd10da07a3caa569639110d87fc9aace85890b",
        "../sieve/appendixA.csv": "86d98e12fcb4b40806e0bcc73443b585425d38a3554e7237920f4c503000ce68",
    }.items():
        assert sha256((w.OUT/file).read_bytes()).hexdigest() == digest
    path = tmp_path / "pairs.csv"
    artifacts = w.generate(details=path)
    assert len(artifacts) == 10
    for name, result in artifacts.items():
        assert (w.OUT/name).read_bytes() == result
    with path.open(encoding="utf-8") as stream:
        pairs = Counter()
        for r in csv.DictReader(stream):
            a, x, b = (float(r[k].split("@")[-1]) for k in ("thin", "target_cm", "thick"))
            assert a < x < b
            group = r["pool"], r["source"], r["refs"]
            pairs[group] += 1
            assert int(r["rank"]) == pairs[group]
    summaries = w.rows(w.OUT/"interpolation.csv")
    assert len(summaries) == 884
    assert sum(pairs.values()) == 15699
    for r in summaries:
        assert int(r["pairs"]) == pairs[r["pool"], r["source"], r["refs"]]


def test_units_and_two_line_inversion():
    refs, checks = w.levels()
    assert len(refs) == 15 and len(checks) == 21
    coeffs = {r["method"]: r for r in w.rows(w.T1/"published-volume.csv") if r["unit"] == "T1"}
    for r in checks:
        c = coeffs[r["method"]]
        assert not r["D_round"]
        assert (r["D_domain"], r["F_domain"]) == ("beyond", "inside")
        assert r["D_branch"] == r["F_branch"] == "far"
        assert r["D_far_in_branch"] == 1 and r["D_near_in_branch"] == 0
        for kind in ("D", "F"):
            k = float(c["far_k_per_km"])
            t = float(c["far_T0_cm"]) * exp(-k*sqrt(r[kind+"_area_km2"]))
            assert t == pytest.approx(r["reference_cm"]/(100 if kind == "D" else 10))
        if r["ref"].startswith("R"):
            assert r["D_area_km2"] == pytest.approx((log(100)/k)**2)
    assert checks[0]["D_area_km2"] == pytest.approx(260.3101)
    assert checks[1]["D_area_km2"] == pytest.approx(231.1119)
    assert checks[0]["exact_D_reference_cm"] == pytest.approx(421.11362)


def test_coverages_ranges_and_nonfinds():
    beds = w.indexed(w.OUT/"sites.csv")
    two = [r for r in beds.values() if r["field"] in ("measurement", "interval")]
    assert len(beds) == 95 and len(two) == 31
    assert not any("M" in r["F_components"] for r in two)
    assert [r["site"] for r in two if "M" in r["D_field"]] == ["61"]
    assert beds["62"]["T0_lo_cm"] == "0.0000000" and not beds["62"]["T0_hi_cm"]
    assert beds["62"]["map_cm"] == "1" and beds["62"]["field"] == "lower_limit"
    assert "M" in beds["62"]["F_field"] and not beds["62"]["F_local"]
    assert not beds["79"]["T0_lo_cm"] and beds["79"]["field"] == "attribution_uncertain"
    assert beds["AC-05"]["component_hi_cm"] == "0.2500000"
    assert "N1" in beds["16"]["F_field"] and not beds["16"]["F_map"]
    assert not beds["65"]["F_field"] and beds["65"]["F_rounded"] == "N1 N2 N5"
    assert "N3" in beds["65"]["F_components"]


def test_cartographic_and_origin_challenges():
    directions = w.rows(w.OUT/"directions.csv")
    lookup = {(r["origin"], r["axis"], r["site"]): r for r in directions}
    assert len(lookup) == len(directions) == 1036
    a = lookup["adopted", "north", "65"]
    assert float(a["delta_deg"]) == pytest.approx(-11.07761)
    assert float(a["cross_km"]) == pytest.approx(-1.992404)
    assert float(lookup["adopted", "max", "65"]["delta_deg"]) < -11.25
    assert float(lookup["avo", "north", "65"]["delta_deg"]) < -11.25
    assert float(lookup["avo", "max", "65"]["delta_deg"]) > -11.25
    assert float(lookup["adopted", "native-tip-10", "65"]["azimuth_deg"]) == pytest.approx(353.91837)
    assert float(lookup["adopted", "native-farthest-10", "65"]["cross_km"]) > -.22
    assert float(lookup["adopted", "farthest-10", "65"]["cross_km"]) > 2.4
    archived = w.rows(w.OUT/"contour-points.csv")
    assert float(archived[0]["northernmost_lat"]) < 56.918 < float(
        w.indexed(w.T1/"positions.csv")["45"]["adopted_lat"])
    for gate in w.rows(w.OUT/"windows.csv"):
        for s in gate["sites"].split():
            obs = lookup[gate["origin"], gate["axis"], s]
            assert abs(float(obs["delta_deg"])) <= float(gate["half_angle_deg"])+1e-7


def test_partial_sampling_and_denominators():
    labels = w.rows(w.OUT/"samples.csv")
    assert sum(r["field_status"] == "linked" for r in labels) == 21
    assert [r["id"] for r in labels if r["direct_round"] == "1"] == ["ANI-65C"]
    assert [r["id"] for r in labels if r["complement_round"] == "1"] == ["ANI-11A"]
    t = {r["variant"]: r for r in w.rows(w.OUT/"profiles.csv")
         if r["site"] == "56" and r["source"] == "map"}
    assert float(t["56B-T2"]["unknown_cm"]) == 10.
    assert float(t["56B-T1"]["unknown_cm"]) == 1.
    x, = [r for r in w.rows(w.OUT/"profiles.csv") if r["site"] == "65" and r["source"] == "map"]
    b, c = 6629.8/203.549, 7682.6/225.189
    assert float(x["gram_pct"]) == pytest.approx((6629.8+7682.6)/(203.549+225.189))
    assert float(x["equal_pct"]) == pytest.approx((b+c)/2)
    assert float(x["observed_depth_pct"]) == pytest.approx((12*b+10*c)/22)
    assert float(x["depth_lower_pct"]) == pytest.approx((12*b+10*c)/23)
    assert float(x["depth_upper_pct"]) == pytest.approx((12*b+10*c+100)/23)
    assert not f.match(float(x["observed_depth_pct"]))
    assert f.match(33.5) and f.match(34.5) and not f.match(34.501)


def test_interpolation_restrictions_and_counterexamples():
    lo = f.Point("20", "A", 1., (10.,)*5)
    hi = f.Point("20", "B", 9., (40.,)*5)
    other = f.Point("21", "C", 9., (40.,)*5)
    assert not f.brackets([lo, hi], 3.)
    assert not f.brackets([lo, other], 1.)
    assert f.interpolate(3., lo, other)["log_thickness"] == pytest.approx(25.)
    with pytest.raises(ValueError):
        f.interpolate(10., lo, other)
    data = {(r["pool"], r["source"], r["refs"]): r for r in w.rows(w.OUT/"interpolation.csv")}
    assert data["G3", "limits", "M"]["pairs"] == data["G4", "map", "M"]["pairs"] == "0"
    assert data["G4", "map", "N1"]["lin_hits"] == "0"
    assert data["G4", "map", "N2"]["lin_hits"] == "5"
    full = data["G5", "limits", "M"]
    assert (full["nearest_thin"], full["nearest_thick"]) == ("7@15", "41@17")
    assert full["lin_hits"] == "0" and full["lin_other_proxy_hits"] == "1"
    assert data["G6", "limits", "M"]["log_hits"] == "1"
