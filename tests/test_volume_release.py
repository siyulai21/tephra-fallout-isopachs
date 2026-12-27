"""Fast integrity, scale, failure and inequality checks for the development experiment."""

from collections import Counter
import csv
import json
from math import exp

import numpy as np
import pytest

from benchmarks.wrapped_angular import volume_summary as pilot
from benchmarks.wrapped_angular.volume_trial import geometry

ROOT = pilot.ROOT


def rows(file):
    with (ROOT / file).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def only(table, **where):
    (row,) = (r for r in table if all(r[k] == v for k, v in where.items()))
    return row


def check_values(row, values):
    for k, value in values.items():
        if value is None:
            assert row[k] == ""
        elif isinstance(value, str):
            assert row[k] == value
        else:
            assert float(row[k]) == pytest.approx(value, rel=2e-10, abs=2e-11)


def test_six_full_inputs_and_scalar_archive(di_vito_replay):
    receipts = rows("receipts.csv")
    labels = rows("labels.csv")
    assert len(receipts) == len(pilot.ROSTER) == 6
    assert len(labels) == 15
    for i, j in pilot.ROSTER:
        d, info = pilot.read(ROOT / "draws", i, j)
        context = geometry(i, j)
        key = dict(case=pilot.CASES[i][0], shape=pilot.MODES[j])
        r = only(receipts, **key)
        assert len(d["id"]) == 8192
        assert r["input_hash"] == info["input"] and r["draw_hash"] == info["sha256"]
        assert int(r["distinct"]) == len(np.unique(d["id"]))
        assert info["width"] == int(r["width"]) == 119
        assert info["support"] == float(r["support"]) == context.continuation.support == 0
        assert d["selected"].sum() == int(r["n_refined"]) == 0
        assert d["failed"].sum() == int(r["n_failed"]) == 0
        assert int(r["positive"]) == pilot.N_LABEL == 225792
        assert int(r["lost_count"]) > 0 and float(r["lost_log_probability"]) < -37
        for method, result in info["exact"].items():
            check_values(
                only(labels, **key, method=method), {k: v for k, v in result.items() if k != "blocks"}
            )


def test_corrupted_receipt_and_refinement_rejected(tmp_path):
    d, _ = pilot.read(ROOT / "draws", 0, 0)
    stem = pilot.task(0, 0)
    (tmp_path / (stem + ".json")).write_bytes((ROOT / "draws" / (stem + ".json")).read_bytes())
    (tmp_path / (stem + ".npz")).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="hash"):
        pilot.read(tmp_path, 0, 0)
    with pytest.raises(ValueError, match="streams"):
        pilot.validate(dict(d, a=d["a"][:-1]))
    for field in ("selected", "failed"):
        with pytest.raises(ValueError, match="refinement"):
            pilot.validate(dict(d, **{field: ~d[field]}))
    d["coarse"][0] += 1.0
    with pytest.raises(ValueError, match="refinement"):
        pilot.validate(d)
    d["selected"][0] = True
    pilot.validate(d)
    d["final"][0] += 1.0
    with pytest.raises(ValueError, match="refinement"):
        pilot.validate(d)
    d["failed"][0] = True
    pilot.validate(d)


def test_check_values_include_failed_initial_tolerance():
    controls = json.loads((ROOT / "controls.json").read_text())
    assert len(controls["disk"]) == 29
    assert controls["max_isotropic_log_error"] < 1e-10
    assert max(controls["max_api_errors"].values()) < 1e-8
    assert 0.004 < only(controls["disk"], test="drift")["coarse"] < 0.005
    for test in controls["disk"]:
        assert abs(test["check"]) < 1e-8 and abs(test["fine"]) < 1e-8
    precision = rows("precision.csv")
    assert len(precision) == 12
    assert max(float(x["max_abs"]) for x in precision) > 1e-8
    for r in precision:
        if int(r["flagged"]):
            assert float(r["log_flagged"]) < -14509 and float(r["log_flagged_reference"]) < -14509
        assert (
            max(abs(float(r[k])) for k in ("max_relative", "tv", "max_near", "log_evidence_difference"))
            < 1e-9
        )


def test_priors_control_and_registered_flags():
    for result in pilot.priors():
        check_values(only(rows("priors.csv"), prior=result["prior"]), result)
    estimates = rows("estimates.csv")
    sensitivity = rows("sensitivity.csv")
    assert len(estimates) == 162 and len(sensitivity) == 27
    d, info = pilot.read(ROOT / "draws", 0, 0)
    key = dict(case="enco", shape=pilot.MODES[0], prior="reference")
    check_values(
        only(estimates, **key, stream="all", resolution="final"),
        pilot.estimate(d, info, "reference", "final"),
    )

    def get(stream, resolution="final"):
        r = only(estimates, **key, stream=stream, resolution=resolution)
        return {k: float(v) if v else None for k, v in r.items() if k not in (*key, "stream", "resolution")}

    flags = Counter()
    for i, j in pilot.ROSTER:
        for prior in (*pilot.CONTROLS[j], *pilot.SHIFTS):
            key = dict(case=pilot.CASES[i][0], shape=pilot.MODES[j], prior=prior)
            result = pilot.ranges(key, get("all"), [get(str(s)) for s in range(4)], get("all", "coarse"))
            # Differences of close entries incur rounding from both printed operands.
            r = only(sensitivity, **key)
            for k in result.keys() - key.keys() - {"flags"}:
                assert float(r[k]) == pytest.approx(result[k], rel=2.0e-10, abs=1.0e-8)
            assert result["flags"] == r["flags"]
            if r["flags"] != "none":
                flags.update(r["flags"].split(" | "))
    assert flags == {"log_q975": 25, "gt100": 5, "gt10000": 1, "gt1000000": 1}


def test_prior_comparisons_use_complete_original_floors_and_matching_surveys():
    bounds = rows("bounds.csv")
    original = rows("../continuous-volume/full.csv")
    assert len(bounds) == 18
    earth, mean = {}, {}
    for i, j in pilot.ROSTER:
        case, _, _, digest = pilot.CASES[i]
        if case != "caulle":
            old = only(
                original, mode="crosswind-polar", input_sha256=digest, posterior="full", components="225792"
            )
            earth[case] = float(old["probability_floor_planet"])
        if case == "enco":
            mean[case] = float(
                only(
                    rows("../enco-censored/bounded-surveys.csv"),
                    input_sha256=digest,
                    mode="crosswind-polar",
                    components="225792",
                )["bands_floor_km3"]
            )
        if case == "pollena":
            mean[case] = float(
                only(
                    rows("../enco-pollena/expectations.csv"),
                    input_sha256=digest,
                    mode="normalized-transport",
                    population="full",
                    level="0",
                )["original_tilt_512_km3"]
            )
        for prior in pilot.SHIFTS:
            row = only(bounds, case=case, shape=pilot.MODES[j], prior=prior)
            tail = [float(row[k + "_upper"]) for k in pilot.T_NAMES]
            assert 1 >= tail[0] >= tail[1] >= tail[2] >= tail[3] > 0
            assert exp(float(row["log_plateau_upper"])) < 6.1e-10
            if case in earth:
                separates = case == "enco" or prior == "small"
                assert (tail[-1] < earth[case]) == separates
                mean_separates = separates or (prior == "reference" and j == 1)
                assert (exp(float(row["log_mean_upper"])) < mean[case]) == mean_separates
            elif prior == "large":
                assert tail[-1] == 1  # Keep the uninformative result.
