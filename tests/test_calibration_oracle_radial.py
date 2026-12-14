"""Radial preconditioning checks on prescribed matrices and the actual wrapped basis."""

from decimal import Decimal as D, localcontext

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular.geometry import Continuation, basis
from benchmarks.wrapped_angular.calibration_design import EARTH, polar
from benchmarks.wrapped_angular.calibration_oracle_radial import (
    Pair, Projection, limits, orthogonalize, precondition,
)


def test_second_column_hidden_by_binary_rounding_and_exact_zero_ignored():
    with localcontext() as context:
        context.prec = 48
        a = (D(1), D(1), D(1))
        eps = D("1e-26")
        b = (1+eps, 1-eps, D(1))
        assert np.array_equal(np.asarray(a, float), np.asarray(b, float))
        q, orth, reconstruction = orthogonalize([a, (D(0),)*3, b])
        assert len(q) == 2 and orth < D("1e-40") and reconstruction < D("1e-40")
        np.testing.assert_allclose(np.asarray(q[1], float), np.array([1., -1., 0.])/np.sqrt(2.), atol=1.e-20)
        with pytest.raises(ValueError, match="Lost radial rank"):
            orthogonalize([(D(1), D(0))]*2)


@pytest.mark.parametrize("scale,power,support", [(3., 1., .25), (48., 2., .25), (192., 1., 0.)])
def test_central_continuation_and_local_harmonics_match_cartesian_columns(scale, power, support):
    radii = np.geomspace(.2, 9500., 15)
    angles = np.arange(36)*2.*np.pi/36+.7
    points = polar(np.repeat(radii, len(angles)), np.tile(angles, len(radii)))
    mode = "local-direction" if support else "crosswind-polar"
    context = Continuation(mode, 25., (.5,)*16, support)
    direct = basis(points, EARTH.axis_scale, scale, 2., power, "wrapped", context)
    nominal, stable, checks = precondition(radii, angles, scale, power, context)
    np.testing.assert_allclose(nominal, direct, atol=3.e-14, rtol=3.e-14)
    rank = 126 if support and scale != 3. else 120
    assert stable.shape == (len(points), rank)
    # Before target weighting, the radial and trigonometric bases are both orthogonal.
    normalized = stable / np.linalg.norm(stable, axis=0)
    np.testing.assert_allclose(normalized.T @ normalized, np.eye(rank), atol=1.e-13)
    assert max(checks.values()) < 1.e-18
    np.testing.assert_allclose(normalized @ (normalized.T @ nominal), nominal, atol=1.e-13)


def test_projection_envelope_allows_a_different_best_component_and_primary_replay_error():
    a = Projection(np.eye(3)[:, [0]])
    b = Projection(np.eye(3)[:, [1]])
    target = np.array([[1., 0., 2.], [0., 3., 4.], [2., 1., 5.]])
    saved = np.array([2.1, np.sqrt(10.), np.sqrt(41.)])
    check = limits(saved, target, Pair(a, b, {}))
    assert check["original_index"] == 0 and check["stable_index"] == 1
    assert check["stable_min"] == 1. and check["replay"] == pytest.approx(.1)
    assert check["largest_delta"] == pytest.approx(np.sqrt(20.))
    assert check["lower"] <= check["stable_min"] <= check["upper"]
    assert check["outside"] == 0. and check["rank"] == 1 and not check["pivot_difference"]
