"""Arithmetic and registration of the paired Lago Teo influence check."""
import json
from shutil import copytree

import pytest

from benchmarks import andes_chaiten_teo_effect as effect


def test_lake_packet_matches_both_production_fields():
    cases = effect.verify()
    assert [x["scenario"] for x in cases] == ["omit", "2-cm", "3-cm"]
    receipt = json.loads((effect.OUT/"receipt.json").read_bytes())
    for key in ("omit", "3-cm"):
        row = receipt["production"][key]
        assert row["within_tolerance"]
        assert row["integral_max_relative_error"] <= 1e-8
        assert row["sites_and_circle_max_relative_error"] <= 1e-8
    assert receipt["production"]["omit"]["posterior_sha256"] == effect.COAST_POSTERIOR
    assert receipt["production"]["3-cm"]["input_sha256"] == effect.LAKE_INPUT
    assert all(x["regional_numerics_passed"] == x["integration_passed"] == "True" for x in cases)
    assert [float(x["median_map_km3"]) for x in cases] == pytest.approx(
        [.38122153760533, .38141663007394, .38118175578562], abs=1e-12, rel=0)


def test_lake_compares_both_exposure_laws_and_the_full_circle():
    before = effect.read_csv(effect.OUT/"before.csv")
    assert [r["process"] for r in before] == ["latent", "bed"]
    assert [float(r["p_le_3cm"]) for r in before] == pytest.approx(
        [.58138901644559, .59031863994917], rel=1e-10)
    for name in effect.CASES:
        curve = [r for r in effect.read_csv(effect.OUT/"angles.csv") if r["scenario"] == name]
        assert [int(r["bearing_deg"]) for r in curve] == list(range(0, 360, 5))
        points = [r for r in effect.read_csv(effect.OUT/"sites.csv") if r["scenario"] == name]
        assert {r["site"] for r in points} == effect.NEARBY | {"LT-LTT-1", "S18-Chumilden"}
        assert {r["site"] for r in points if 0 < float(r["gap_km"]) <= 6} == effect.NEARBY
        assert [r["lake_fit_cm"] for r in points] == ["" if name == "omit" else name[0]] + [""]*6


def test_lake_comparison_rejects_changed_curve(tmp_path):
    copytree(effect.OUT, tmp_path/"altered")
    curve = tmp_path/"altered/angles.csv"
    curve.write_bytes(curve.read_bytes().splitlines(keepends=True)[0])
    with pytest.raises(ValueError, match="Changed comparison angles"):
        effect.verify(curve.parent)
