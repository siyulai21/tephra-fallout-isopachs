"""Regression checks for extrapolation from the first station and separate mapped outlets."""

import numpy as np
import pytest

from src.empirical_isopach.models.wrapped_angular.fitting import regional_source, source_mask
from src.empirical_isopach.models.wrapped_angular.geometry import (
    BANDS,
    SHAPES,
    Continuation,
    basis,
    transported_mean,
)


def test_radial_continuation_changes_only_the_unsampled_inner_disk():
    axis = 1.003
    points = np.array([[0.0, 0.0], [2.0, 0.0], [8.0, 0.0], [13.0, 0.0]]) * [axis, 1 / axis]
    continuation = Continuation.from_training("sampling-gap", points[2:], axis)
    assert continuation.inner_radius_km == pytest.approx(8.0)
    new = basis(points, axis, 12.0, 1.0, 1.0, continuation=continuation)
    old = basis(points, axis, 12.0, 1.0, 1.0)
    np.testing.assert_array_equal(new[2:], old[2:])
    np.testing.assert_array_equal(new[:, len(BANDS) + 1 :], old[:, len(BANDS) + 1 :])
    np.testing.assert_array_equal(new[:, 0], old[:, 0])
    # Independent value / slope / curvature continuation in u=r².
    u0 = continuation.inner_radius_km**2
    b = BANDS**2
    f, slope, half_curvature = u0 / (u0 + b), b / (u0 + b) ** 2, -b / (u0 + b) ** 3
    # At the vent the angular normalization cancels a0. Use absolute tolerance
    # for cancellation in the independent Taylor calculation at the widest bands.
    expected = (f - slope * u0 + half_curvature * u0**2) / np.sqrt(3.0)
    np.testing.assert_allclose(new[0, 1 : len(BANDS) + 1], expected, atol=3e-18)


def test_upwind_term_respects_wind_and_both_poles():
    geometry = Continuation("finite-source", 1.0)
    # For a northward branch, the eastern and northern points are crosswind and downwind.
    points = np.array(
        [[0.0, 0.0], [0.0, 12.0], [12.0, 0.0], [0.0, -12.0], [0.0, -6000.0], [0.0, -2 * 6371.007180918]]
    )
    original = transported_mean(points, 1.0, 12.0)
    current = transported_mean(points, 1.0, 12.0, geometry)
    i = SHAPES.index((100.0, 0.9, 0.0))
    np.testing.assert_array_equal(current[i, [0, 1, 2, 5]], original[i, [0, 1, 2, 5]])
    assert (current - original)[i, 3] < (current - original)[i, 4] < 0
    isotropic = [k for k, (_, eccentricity, _) in enumerate(SHAPES) if eccentricity == 0.0]
    np.testing.assert_array_equal(current[isotropic], original[isotropic])


def test_event_envelope_with_unknown_output_is_separate_from_an_areal_source():
    source = dict(
        basis="event-envelope",
        source_role="outlet-locations",
        area_km2=2.0,
        centroid_km=[0.0, 0.0],
        covariance_km2=[[1.0, 0.6], [0.6, 1.0]],
    )
    resolved = regional_source(source, "finite-source")
    assert resolved["mapped_area_km2"] == source["area_km2"]
    assert resolved["area_km2"] is None
    xy = np.zeros((1, 2))
    assert not source_mask(xy, resolved).any()
    assert source_mask(xy, regional_source(source, "original")).all()
    continuous = {k: v for k, v in source.items() if k != "source_role"}
    assert regional_source(continuous, "finite-source") == continuous


def test_upwind_coverage_is_fixed_by_exterior_training_bearings():
    east = np.array([[1.0, 0.0], [3.0, 0.0]])
    local = np.array([[-0.2, 0.0]])
    geom = Continuation.from_training("upwind-continuation", np.vstack((local, east)), 1.0, east)
    assert geom.inner_radius_km == pytest.approx(0.2)
    # An eastward wind has unobserved upwind ground to the west. A westward
    # wind has observations on the opposing ray. Duplicate rays add no support.
    assert geom.upwind_variance[4] > 0.5 and geom.upwind_variance[12] < 2.0e-12
    rotated = Continuation.from_training("upwind-continuation", east[:, ::-1], 1.0)
    np.testing.assert_allclose(rotated.upwind_variance, np.roll(geom.upwind_variance, -4), atol=2.0e-12)
    q = Continuation.from_training("upwind-continuation", east[:1], 1.0)
    np.testing.assert_allclose(geom.upwind_variance, q.upwind_variance, atol=2.0e-12)
