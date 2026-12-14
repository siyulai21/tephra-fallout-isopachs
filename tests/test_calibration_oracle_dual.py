"""Closed witnesses distinguish an optimum from feasible, infeasible and singular alternatives."""

import numpy as np
import pytest

from benchmarks.wrapped_angular.calibration_design import FIELDS, SEEDS
from benchmarks.wrapped_angular.calibration_oracle import grid
from benchmarks.wrapped_angular.calibration_oracle_dual import target, witness


@pytest.mark.parametrize("shape", list(FIELDS))
def test_linear_density_replication_of_each_analytic_field(shape):
    g = grid(shape, SEEDS[1], 48)
    xy, logs, weights = target(shape, SEEDS[1], g.radii)
    np.testing.assert_allclose(xy, g.points, atol=1.e-10, rtol=1.e-13)
    np.testing.assert_allclose(logs, g.target, atol=1.e-11, rtol=1.e-13)
    np.testing.assert_allclose(weights, g.roots**2, atol=1.e-17, rtol=1.e-12)


def test_stationary_boundary_and_loose_witness():
    x = np.array([3., 4.])
    args = (x, np.ones(2), np.eye(2))
    exact = witness(*args, .6*x, 2./3., 3., 2., 2.)
    assert exact["passed"] and exact["support_lower"] == pytest.approx(2.)
    assert exact["feasible_upper"] == pytest.approx(2.)
    loose = witness(*args, np.array([.5, 1.]), .1, 3., 2., 2.)
    assert loose["support_lower"] < 2. < loose["feasible_upper"]
    assert not loose["passed"] and loose["stationarity"] > .001
    infeasible = witness(*args, .8*x, .25, 3., 2., 2.)
    assert not infeasible["passed"] and infeasible["feasibility"] > .3
    assert infeasible["feasible_upper"] == pytest.approx(2.)


def test_singular_interior_zero_residual_and_false_archived_endpoint():
    x = np.array([3., 0.])
    args = (x, np.ones(2), np.diag([3., 0.]), np.array([1., 0.]), 0., 3.)
    assert witness(*args, 0., 0.)["passed"]
    suspect = witness(*args, 0., .5)
    assert not suspect["passed"] and suspect["endpoint_distance"] == .5
