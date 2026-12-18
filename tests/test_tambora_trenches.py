"""Independent controls on the northwest field comparison and threshold calculations."""

import math

import numpy as np
import pytest
from scipy.special import ndtr

from benchmarks import tambora_trenches as study
from benchmarks.tambora_trench_figure import draw
from benchmarks.wrapped_angular.tambora_joint import event_cdf
from benchmarks.wrapped_angular.tambora_minima import bounds
from benchmarks.wrapped_angular.tambora_trenches import BACKGROUNDS, READINGS, add_minimum, design, legacy
from src.empirical_isopach.core.distributions import Marginals


def test_shared_contacts_and_cancellation():
    g, t = study.intervals()
    assert g == [5, 16, 3, 20] and t == [2, 16, 6]
    rows = list(study.blocks(g[:3], t))
    assert sum(r["difference_cm"] == 0 for r in rows) == 2
    assert max(r["required_cm"] for r in rows) == 1
    # A feasible witness at one cm per entry including shared road depths.
    depths = np.array([225, 222, 206, 201])
    assert max(abs(depths - [226, 221, 205, 202])) == 1
    assert max(abs(-np.diff(depths) - t)) == 1
    # Same-direction rounding errors can fail jointly even if the individual beds pass.
    other = list(study.blocks([8, 8, 8], [7, 7, 7]))
    assert all(r["required_cm"] < .5 for r in other if "+" not in r["local_units"])
    assert max(r["required_cm"] for r in other) == .6


def test_orientation_and_rounding_without_gis():
    bearing, distance, lo, hi = study.pit_geometry()
    assert study.offsets() == (30, 0)
    assert 159 < bearing < 160 and 26 < distance < 27
    assert 20.5 < lo and hi < 31
    # Even the minimum meridional radius of curvature excludes 20.5 m.
    assert 6_335_000 * math.radians(.7 / 3600) > 20.5


def test_exactly_one_minimum_and_no_background_substitutions():
    rows = list(design())
    assert len(rows) == len(set(rows)) == 22
    controls = {k: d for k, d, _ in legacy.surveys() if k in BACKGROUNDS}
    assert [len(d.xy) for d in controls.values()] == [26, 20]
    for name, scope, _, point in rows:
        base = controls[name]
        data = add_minimum(base, point, READINGS[scope]) if point else base
        keep = ~data.reported_minimum
        np.testing.assert_array_equal(data.row_ids[keep], base.row_ids)
        np.testing.assert_array_equal(data.xy[keep], base.xy)
        np.testing.assert_array_equal(data.log_value[keep], base.log_value)
        assert not data.censored.any() and not set(data.row_ids) & {28, 29}
        if scope != "omit":
            assert data.row_ids[~keep].tolist() == [30]
            assert np.exp(data.log_value[~keep][0]) == pytest.approx(READINGS[scope])


def test_changed_evidence_and_missing_cases_fail():
    rows = study.records(study.AUDIT / "fits.csv")
    with pytest.raises(ValueError):
        study.check_inputs(rows[:-1])
    for key, value in [("minimum_cm", "40"), ("x_km", "0"), ("position", "north"),
                       ("evidence", rows[0]["evidence"]), ("posterior_checks", "False")]:
        damaged = [rows[0], {**rows[1], key: value}, *rows[2:]]
        with pytest.raises(ValueError):
            study.check_inputs(damaged)


def test_joint_event_sign_and_component_weighting():
    weights = np.array([.25, .75])
    zero = np.zeros(2)
    for rho in (-.85, 0., .75):
        # P(X<=0 | Y>=0) = 1/2 - arcsin(rho)/pi.
        value = event_cdf(zero, zero, np.full(2, rho), weights, 32)
        assert value == pytest.approx(.5 - math.asin(rho)/math.pi, abs=1e-12)
    x, y = np.array([1., -1.]), np.array([2., -2.])
    expected = (weights @ (ndtr(x)*ndtr(-y))) / (weights @ ndtr(-y))
    assert event_cdf(x, y, zero, weights, 32) == pytest.approx(expected)
    assert abs(expected - weights @ ndtr(x)) > .1


def test_exceedance_bounds_and_direction():
    normal = Marginals([1.], [[0.]], [[1.]])
    for rank, excluded in ((.1, True), (.25, False), (.5, False), (.9, True)):
        result = bounds(normal, normal, 1., math.exp(normal.quantile(rank)[0]))
        assert result["excluded"] is excluded
    study.verify()
    rows = study.records(study.AUDIT / "minima.csv")
    joint = study.records(study.AUDIT / "joint.csv")
    assert sum(r["excluded"] == "True" for r in rows) == 10
    assert len(rows) == len(joint) == 12
    assert all(float(r["point_pct"]) < -10 for r in rows)
    assert all(float(r["event_pct"]) > 0 for r in joint)
    assert sum(float(r["event_pct"]) > 10 for r in joint) == 3


def test_figure_tracks_the_checked_surveys():
    assert draw() == (study.AUDIT / "sections.svg").read_bytes()
