"""Check the independent Decimal replay of the remote Hudson interval."""

import csv
from decimal import Decimal as D, localcontext
from pathlib import Path

import pytest

from benchmarks.wrapped_angular.enco_roundoff import (
    GROUP, INPUT, LABEL, MODE, PI, PRECISIONS, SHAPE, SLUG, decimal_condition, log_interval, log_tail,
)

STUDY = Path(__file__).resolve().parents[1] / "comparisons/wrapped-angular-covariance/enco-censored"


def test_decimal_conditioning_matches_the_two_variable_formula():
    k = [[D(4)], [D(1), D(2)]]
    mu, sigma = decimal_condition(k, [5., 0.], [1., -3.])
    assert mu == -2 and sigma == D("1.75").sqrt()


def test_asymptotic_normal_tail_against_a_separate_continued_fraction():
    with localcontext() as ctx:
        ctx.prec = 76
        for x in (D(300), D("399.10847"), D("400.18345")):
            # Laplace's continued fraction for the Gaussian Mills ratio.
            q = D(0)
            for j in range(36, 0, -1):
                q = D(j)/(x+q)
            alternate = (-x*x-(2*PI).ln())/2-(x+q).ln()
            assert abs(alternate-log_tail(x)) < D("1e-65")
        assert log_interval(D(399), D(400)) == log_interval(D(-400), D(-399))
        with pytest.raises(ValueError):
            log_tail(D(25))
        with pytest.raises(ArithmeticError):
            log_tail(D(399), order=2)


def test_stage_totals_and_independent_precision_control():
    with (STUDY / "hudson-roundoff.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (STUDY / "bounded-surveys.csv").open() as stream:
        floor = next(D(r["log_event_floor"]) for r in csv.DictReader(stream)
                     if r["slug"] == SLUG and r["mode"] == MODE)
    assert len(rows) == 18
    for r in rows:
        assert (r["slug"], r["mode"], r["input_sha256"]) == (SLUG, MODE, INPUT)
        assert int(r["component"]) == LABEL and int(r["group_id"]) == GROUP and int(r["shape_id"]) == SHAPE
        assert D(r["log_probability"])-floor < -79647
        assert D(r["standardized_lower"]) > 399
    for a, b in zip(rows[:9], rows[9:], strict=True):
        assert (int(a["digits"]), int(b["digits"])) == PRECISIONS
        assert (a["stage"], a["route"]) == (b["stage"], b["route"])
        assert abs(D(a["log_probability"])-D(b["log_probability"])) < D("1e-40")
    with localcontext() as ctx:
        ctx.prec = 80
        for digits in PRECISIONS:
            part = [r for r in rows if int(r["digits"]) == digits]
            assert part[0]["stage"] == "reassembled" and part[0]["route"] == "common"
            start = D(part[0]["log_probability"])
            by = {}
            for route in ("calibration", "event_box"):
                arm = [r for r in part if r["route"] == route]
                assert [r["stage"] for r in arm] == ["assembled", "conditioned", "standardized", "evaluated"]
                last = start
                for r in arm:
                    assert abs(last+D(r["log_increment"])-D(r["log_probability"])) < D("1e-42")
                    last = D(r["log_probability"])
                by[route] = arm
            assert by["calibration"][0]["log_probability"] == by["event_box"][0]["log_probability"]
            a, b = by["calibration"], by["event_box"]
            assert D(b[-1]["log_probability"]) < start < D(a[-1]["log_probability"])
            mismatch = D(a[-1]["log_probability"])-D(b[-1]["log_probability"])
            conditioning = D(a[1]["log_increment"])-D(b[1]["log_increment"])
            assert D("1.00e-8") < mismatch < D("1.01e-8")
            assert abs(mismatch-conditioning) < D("2e-11")
