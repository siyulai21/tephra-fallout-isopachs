"""Direction, polar regularity and known-field checks for sector covariance."""

import numpy as np
import pytest

from benchmarks.compare_transport import contour_controls, contour_scores
from src.empirical_isopach.models.wrapped_angular.geometry import (
    DISPERSED, INCREMENT_FACTOR, SECTOR, Continuation, basis, sector_weights,
)


def ring(radius, phase=0.):
    angles = np.arange(72) * np.pi / 36 + phase
    return radius * np.column_stack((np.sin(angles), np.cos(angles)))


@pytest.mark.parametrize("power,order", [(1., 8), (2., 4)])
def test_sector_kernel_and_local_response(power, order):
    angles = np.linspace(0, 2*np.pi, 361)
    weights = sector_weights(power)
    kernel = np.cos(np.outer(angles, np.arange(len(weights)))) @ (weights**2)
    np.testing.assert_allclose(kernel, np.cos(angles/2)**(2*order), atol=2.e-15)

    def gram(mode, phase=0.):
        law = Continuation(mode, upwind_variance=(1.,)*16)
        features = basis(ring(12., phase), 1., 192., 2., power, continuation=law)
        return features[:, 1:] @ features[:, 1:].T

    new, old = gram(SECTOR), gram(DISPERSED)
    np.testing.assert_allclose(new, gram(SECTOR, .343), atol=1.e-13)
    np.testing.assert_allclose(new.diagonal(), old.diagonal(), atol=1.e-13)
    assert np.linalg.eigvalsh(new).min() > -1.e-12
    # Remove the shared radial signal and compare opposite-bearing contrasts.
    for cov, expected in ((old, (-1.01, -.9)), (new, (-.6, 0.))):
        contrast = cov[0] - cov[0].mean()
        assert expected[0] < contrast[36] / contrast[0] < expected[1]


def test_sector_poles_and_prior_ratio_bound():
    xy = np.vstack((ring(0.), ring(2*6371.007180918), ring(1.), ring(125.)))
    law = Continuation.from_training(SECTOR, ring(60.), 1.)
    assert law.support == 0 and law.inner_radius_km == pytest.approx(60.)
    f = basis(xy, 1., 12., 2., 1., continuation=law)
    for pole in (0, 72):
        assert np.max(np.abs(f[pole:pole+72] - f[pole])) < 1.e-7
    assert np.max(np.sum((f - f[0])**2, axis=1)) <= 2*np.log(INCREMENT_FACTOR)


def test_contour_experiment_has_matched_surveys_and_direction_free_control():
    samples = list(contour_controls(72437))
    assert len(samples) == 10
    for shape, arm, data, target, truth in samples:
        assert len(data.xy) == 72 and target.shape == (360, 2)
        reference = next(row[2] for row in samples if row[:2] == ("single", arm))
        np.testing.assert_array_equal(data.xy, reference.xy)
        if shape == "circular":
            assert (np.ptp(truth.reshape(72, 5), axis=0) == 0.).all()
        assert contour_scores(truth, truth)["mae_log_cm"] == 0.
    result = contour_scores(np.log([4., 8., 15.]), np.log([3., 4., 16.]))
    assert result["missed_4cm"] == result["missed_8cm"] == result["extra_16cm"] == 1
    assert result["extra_4cm"] == result["extra_8cm"] == result["missed_16cm"] == 0
    with pytest.raises(ValueError, match="probes"):
        contour_scores(np.ones(1), np.array([np.nan]))
