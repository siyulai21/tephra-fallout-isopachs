"""Check the alternative integration rule against the frozen out-of-family transfer cases."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from benchmarks.wrapped_angular.calibration_quadrature import (
    BASE, LEVELS, SCALES, SHIFT, fields, grid, stage, target, transfer_tests,
)
from benchmarks.wrapped_angular.calibration_runs import STUDY


@pytest.mark.parametrize("shape", SCALES)
def test_lens_intersection_by_direct_slice_integration(shape):
    s = SCALES[shape]
    area, score, total = target(shape)
    assert total == pytest.approx(.002 * np.pi * s**2)
    for level, a, iou in zip(LEVELS, area, score, strict=True):
        radius = s * np.sqrt(2. * np.log(100. / level))
        distance = np.hypot(6. * s * np.sin(SHIFT), 6. * s * (1. - np.cos(SHIFT)))
        half, _ = quad(lambda x: 2. * np.sqrt(radius**2 - x**2), distance / 2., radius)
        assert a == pytest.approx(np.pi * radius**2)
        assert iou == pytest.approx(half / (a - half), rel=1e-9)


def test_transfer_fields_match_cartesian_gaussians():
    r, theta, _ = grid(2048, "lattice-mixture", 620003)
    xy = np.column_stack((r * np.sin(theta), r * np.cos(theta)))
    bearing = .39
    angles = bearing + np.array([0., SHIFT, -SHIFT])
    for shape, s in SCALES.items():
        y = fields(shape, r, theta, bearing)
        centres = 6. * s * np.column_stack((np.sin(angles), np.cos(angles)))
        squared = ((xy - centres[:, None, :])**2).sum(axis=-1)
        np.testing.assert_allclose(y, 100. * np.exp(-squared / (2. * s**2)), atol=1e-12, rtol=1e-11)


def test_transfer_criteria_apply_per_scale():
    root = STUDY / "resolution"
    selection = stage(root)
    checks = stage(root, choices=selection)
    assert all(row["passed"] for row in checks.values())
    scores = pd.read_csv(root / "transfer.csv")
    broad = (scores.points == 2048) & (scores["shape"] == "gaussian-200")
    original = scores.loc[broad & (scores.method == BASE), "iou_rmse"].item()
    scores.loc[broad & (scores.method != BASE), "iou_rmse"] = original * 1.11
    failed = transfer_tests(scores, selection)
    assert not failed["2048"]["passed"] and failed["8192"]["passed"]
