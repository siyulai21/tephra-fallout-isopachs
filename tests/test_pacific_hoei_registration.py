"""Distinguish map registration, locality identity and stratigraphic agreement."""
from collections import Counter
from hashlib import sha256
import json

from benchmarks.european_airfall import read_csv
from benchmarks import pacific_hoei_registration as reg


def rows(name):
    return read_csv(reg.OUTPUT/(name+".csv"))


def test_registration_replay():
    files = reg.build()
    for p, data in files.items():
        assert p.read_bytes() == data
    receipt = json.loads(files[reg.OUTPUT/"provenance.json"])
    assert receipt["tables_sha256"] == {
        p.name: sha256(data).hexdigest() for p, data in files.items() if p.suffix == ".csv"
    }


def test_reciprocal_candidates_and_panel_coverage():
    original, survey = reg.load()
    pairs = reg.pairs(original, survey)
    ties = reg.controls(pairs)
    assert len(set(ties.values())) == len(ties) == 31
    assert "B065" not in ties
    assert all(sum(1 for (m, key), d in pairs.items() if (m == k or key == j) and d < 1500) == 1
               for k, j in ties.items())
    loc = {r["mark"]: r for r in rows("positions")}
    assert Counter(m[0] for m in loc) == {"A": 44, "B": 75, "T": 2}
    assert {m for m, r in loc.items() if r["reading"] == "+"} == {"T007", "T023"}
    assert not loc["A006"]["paired_panel"]
    paired = {m: p["paired_panel"] for m, p in loc.items() if p["paired_panel"]}
    assert len(paired) == 68 and all(paired[other] == m for m, other in paired.items())
    assert loc["B037"]["control_key"] == "31"
    assert loc["A029"]["control_key"] == "31"


def test_validation_exposes_mismatches_and_large_errors():
    checks = rows("held-out")
    assert len(checks) == 31*4*3
    loo = [r for r in checks if r["block_m"] == "0" and r["method"] == "affine"]
    assert all(r["training_count"] == "30" for r in loo)
    assert {r["mark"] for r in loo if r["nearest"] != r["reference"]} == {"B032", "B037", "B067"}
    assert float(max(loo, key=lambda r: float(r["error_m"]))["error_m"]) > 770
    for r in rows("validation"):
        if r["method"] == "affine":
            assert float(r["median_m"]) < 95 and float(r["rms_m"]) > 195
    terrain = rows("terrain")
    assert all(float(r["lake_median_m"]) < 70 for r in terrain if r["method"] == "affine")
    assert all(float(r["lake_median_m"]) > 200 for r in terrain if r["method"] == "graticule")


def test_makuiwa_remains_a_hypothesis():
    forest = rows("makuiwa")
    assert len(forest) == 80
    preferred = [r for r in forest if r["huber_m"] == "175.0"]
    assert len(preferred) == 20
    assert all(float(r["b065_to_mk5_m"]) < 118 for r in preferred)

    def closer(r):
        return float(r["b065_to_mk5_m"]) < min(float(r[f"b065_to_loc{i}_m"]) for i in [60, 61, 62])

    assert Counter(r["huber_m"] for r in forest if closer(r)) == {
        "100.0": 20, "175.0": 20, "300.0": 16, "ordinary": 10,
    }
    r = next(r for r in preferred if r["exclude_m"] == "2500" and r["radius_m"] == "1500")
    assert r["training_count"] == "29" and float(r["b065_to_mk5_m"]) < 22


def test_sequence_matches_do_not_imply_phase_agreement():
    seq = [r for r in rows("stations") if r["compatible_whole"] == "True" and float(r["registered_m"]) <= 750]
    assert len(seq) == 9
    same_whole = {r["mark"]: r for r in seq}
    assert same_whole["A035"]["key"] == "54" and same_whole["A035"]["a_kml"] == "10"
    assert same_whole["A037"]["key"] == "84" and same_whole["A037"]["a_kml"] == "0"
    assert same_whole["A040"]["key"] == "87" and same_whole["A040"]["a_kml"] == "0"
    assert same_whole["A041"]["key"] == "57" and same_whole["A041"]["a_kml"] == "0"
