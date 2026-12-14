"""Independent controls for archive screening and failure handling."""

import csv
from io import BytesIO
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit

from benchmarks.wrapped_angular.calibration_archive_screen import (
    LIMIT, PI, SEED, compare, point_screen, replay_point, source_checks,
)
from benchmarks.wrapped_angular.calibration_envelopes import TRIALS, loss_estimates, prefix
from benchmarks.wrapped_angular.calibration_runs import STUDY


def test_point_screen_sums_the_tail_without_subtraction():
    # A narrow posterior forces the minimum-size rule. Its tail would vanish
    # in a subtraction from one but has a known positive probability.
    scores = np.full((256, 882), -60.)
    scores.flat[:96] = 0.
    result, arrays = point_screen(scores)
    expected = (scores.size-96)*np.exp(-60.) / 96.
    assert result["selected"] == result["marginal_bound_selected"] == result["envelope_selected"] == 96
    assert result["estimated_loss"] > 0.
    np.testing.assert_allclose(result["estimated_loss"], expected, rtol=1e-12)
    replay_point(SimpleNamespace(**result), arrays)
    arrays["omitted"][1] = -1.e-25
    with pytest.raises(ValueError, match="ledger"):
        replay_point(SimpleNamespace(**result), arrays)


def test_archive_identity_and_control_status_are_distinct():
    ref = dict(canonical_sha256="abc", archived_upper=4, archived_intervals=1, measured=15, minima=3,
               archived_effective="crosswind-polar", archived_proposed=1000, archived_selected=111,
               archived_retained=.999991)
    row = dict(survey_sha256="abc", upper=4, intervals=1, sites=23, effective="crosswind-polar",
               proposed=1000, selected=111, screen_loss=.000009, lower_loss=.000012, upper_loss=.000013)
    control = dict(control_loss=.0000125, control_low=.000011, control_high=.000013)
    assert compare(ref, row, control)["status"] == "complete"
    for changed in (dict(selected=110), dict(screen_loss=.0000090002),
                    dict(effective="local-direction"), dict(sites=22), dict(intervals=2)):
        assert compare(ref, {**row, **changed}, control)["status"] == "identity-failure"
    miss = compare(ref, {**row, "lower_loss": .000014, "upper_loss": .000016}, control)
    assert miss["status"] == "control-failure" and not miss["control_in_range"] and not miss["control_overlap"]


def test_unresolved_rare_event_keeps_every_component():
    logs = np.broadcast_to(np.array([[-999.], [-1000.]]), (2, TRIALS))
    outcome = loss_estimates(np.array([.5, .5]), logs, LIMIT)
    assert outcome["lower_loss"] == 0. and outcome["upper_loss"] == 1.
    assert outcome["estimated_loss"] == pytest.approx(1/(1+np.e))
    assert outcome["nominal"] == outcome["numerical"] == "unresolved"
    selection = prefix(np.r_[np.full(99, 1./99.), 0.], outcome["mass_lower"])
    assert selection["envelope_selected"] == 100


def test_registered_case_numbers_and_independent_controls():
    inputs, controls = source_checks()
    assert list(inputs)[17] == PI and len(inputs) == 29
    assert set(controls) == {PI, "askja-1875", "hudson-1991", "mocho-huilo", "sakurajima-satsuma"}
    assert SEED == 904763 and np.exp(LIMIT) == pytest.approx(2*2*22/.05)


def endpoint(observed, sign):
    """Invert KL independently on the logit scale for the archived interior means."""
    assert 0. < observed < 1.
    c = 1.-observed if sign > 0 else observed

    def difference(step):
        # Shifting log odds by ±u gives KL = log(1-c + c exp(-u)) + cu.
        u = np.longdouble(step)
        return float(np.log1p(c*np.expm1(-u)) + c*u - np.log(80.*22)/32768)

    high = 1.
    while difference(high) < 0.:
        high *= 2.
    shift = brentq(difference, 0., high, xtol=2.e-16)
    return float(expit(float(np.log(observed) - np.log1p(-observed) + sign*shift)))


def test_archived_ranges_by_log_odds_and_independent_root_solver():
    """Use only archived weights and masses, without the production bound inversion."""
    path = STUDY / "screen/field"
    with (path / "summary.csv").open(encoding="utf-8") as stream:
        summary = list(csv.DictReader(stream))
    assert len(summary) == 29
    simulated = 0
    with ZipFile(path / "archive.zip") as package:
        for row in summary:
            raw = package.read(row["survey"] + ".npz")
            with np.load(BytesIO(raw), allow_pickle=False) as data:
                if int(row["intervals"]) + int(row["upper"]) == 0:
                    assert float(row["estimated_loss"]) == pytest.approx(data["omitted"].sum(), abs=1.e-16)
                    continue
                simulated += 1
                fractions = [float(row[k+"_fraction"]) for k in ("kept", "omitted")]
                odds = np.log(fractions[1]/fractions[0])
                means = np.exp(data["log_ratio"].astype(np.longdouble)).mean(axis=1)
            bounds = []
            for tag, mean in zip(("kept", "omitted"), means, strict=True):
                pair = [endpoint(mean, side) for side in (-1, 1)]
                expected = [float(row[tag+"_ratio_"+key]) for key in ("lower", "upper")]
                np.testing.assert_allclose(pair, expected, rtol=0., atol=5.e-12)
                bounds.append(np.log([pair[0], float(mean), pair[1]]))
            losses = expit(odds + bounds[1] - bounds[0][::-1])
            reported = [float(row[k+"_loss"]) for k in ("lower", "estimated", "upper")]
            np.testing.assert_allclose(losses, reported, rtol=0., atol=1.e-14)
            for level, key in ((1.e-5, "nominal"), (2.e-5, "numerical")):
                outcome = "above" if losses[0] > level else "below" if losses[2] < level else "unresolved"
                assert outcome == row[key]
    assert simulated == 22
