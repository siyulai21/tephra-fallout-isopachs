"""Geometry, finite-source dilution, rotation and posterior replay at the vent meridian."""

import numpy as np

from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation,
    LOGPRIOR,
    SHAPES,
    transported_mean,
)


def test_dilution_mixture_preserves_mass_and_the_two_spherical_poles():
    mode = Continuation("finite-angular-mixture")
    n = len(SHAPES)
    np.testing.assert_allclose(np.logaddexp(mode.log_shape_prior[:n], mode.log_shape_prior[n:]), LOGPRIOR)
    radius = 2 * 6371.007180918
    xy = np.array([[0.0, 0.0], [2.0, 4.0], [0.0, radius], [radius, 0.0]])
    mean = transported_mean(xy, 1.0, 12.0, mode)
    native = transported_mean(xy, 1.0, 12.0)
    np.testing.assert_array_equal(mean[:n], native)
    np.testing.assert_allclose(mean[n:, 0], native[:, 0])
    np.testing.assert_allclose(mean[:, 2], mean[:, 3], atol=1.0e-11)
    isotropic = [i for i, (_, e, _) in enumerate(SHAPES) if not e]
    np.testing.assert_array_equal(mean[n:][isotropic], native[isotropic])
    assert np.isfinite(mean).all()


def test_both_sides_of_crosswind_turn_and_rotate_together():
    mode = Continuation("finite-angular-mixture")
    n = len(SHAPES)
    east = SHAPES.index((100.0, 0.6, np.pi / 2))
    north = SHAPES.index((100.0, 0.6, 0.0))
    xy = np.column_stack((np.linspace(-0.2, 0.2, 5), np.full(5, 12.0)))
    counterclockwise = np.column_stack((-xy[:, 1], xy[:, 0]))
    means = transported_mean(xy, 1.0, 12.0, mode)
    rotated = transported_mean(counterclockwise, 1.0, 12.0, mode)
    np.testing.assert_allclose(means[[east, n + east]], rotated[[north, n + north]], rtol=1.0e-13)
    change = means[n + east] - means[east]
    assert np.all(np.diff(change) > 0.0)
    # Each finite-core ray has the same leading distal thickness law as its parent.
    transect = transported_mean(np.array([[-100.0, 0.0], [-3000.0, 0.0]]), 1.0, 12.0, mode)
    assert abs(transect[n + east, -1] - transect[east, -1]) < abs(transect[n + east, 0] - transect[east, 0])


def test_full_range_reference_agrees_with_the_archived_teal_kernel():
    s = 12.0
    xy = np.array([[-9.0, 4.0], [-3.0, -2.0], [8.0, 12.0], [48.0, 0.0]])
    mode = Continuation("unweighted-dilution-mixture")
    n = len(SHAPES)
    i = SHAPES.index((100.0, 0.9, np.pi / 2))
    q = np.hypot(s, np.linalg.norm(xy, axis=1))
    along = xy[:, 0] * np.sqrt(1.0 - np.sum(xy**2, axis=1) / (2 * 6371.007180918) ** 2)
    means = transported_mean(xy, 1.0, s, mode)
    np.testing.assert_allclose(
        means[n + i] - means[i], -3 * np.log1p(9.0 * (1.0 - s / q) * (1.0 - along / q))
    )


def test_crosswind_prior_transports_only_unresolved_angular_mass():
    points = np.array([[1.0, 0.0], [6.0, 0.0], [-1.0, -2.0], [0.0, -4.0]])
    geom = Continuation.from_training("crosswind-scales", points, 1.0)
    ordinary, finite, extended = np.split(np.exp(geom.log_shape_prior), 3)
    np.testing.assert_allclose(ordinary + finite + extended, np.exp(LOGPRIOR))
    np.testing.assert_array_equal(finite, extended)
    n = len(SHAPES)
    reference = transported_mean(points, 1.0, 12.0, Continuation("finite-angular-mixture"))
    unbounded = transported_mean(points, 1.0, 12.0, Continuation("unweighted-dilution-mixture"))
    all_scales = transported_mean(points, 1.0, 12.0, geom)
    np.testing.assert_allclose(all_scales[: 2 * n], reference, rtol=2.0e-14)
    np.testing.assert_array_equal(all_scales[2 * n :], unbounded[n:])
    for fraction in (0.0, 1.0):
        edge = Continuation("crosswind-scales", 0.0, (fraction,) * 16)
        weights = np.exp(edge.log_shape_prior).reshape(3, n)
        np.testing.assert_allclose(weights.sum(axis=0), np.exp(LOGPRIOR))
        assert np.isfinite(weights).all()


def test_polar_continuation_carries_base_thinning_through_each_transport_alternative():
    n = len(SHAPES)
    variances = tuple(np.linspace(0.0, 1.0, 16))
    polar = Continuation("crosswind-polar", 0.0, variances)
    scales = Continuation("crosswind-scales", 0.0, variances)
    xy = np.array([[0.0, 0.0], [-12.0, 0.0], [0.0, 12.0], [12.0, 0.0], [0.0, 12742.014361836]])
    scale = 12.0
    index = SHAPES.index((100.0, 0.6, np.pi / 2.0))
    bearing = 4
    q = np.hypot(scale, np.linalg.norm(xy, axis=1))
    t = (
        xy[:, 0]
        * np.sqrt(np.maximum(0.0, 1.0 - (np.linalg.norm(xy, axis=1) / (2 * 6371.007180918)) ** 2))
        / q
    )
    expected = -3.0 * np.log1p(
        variances[bearing] * 1.5 * scale / q * (1.0 - scale / q) * ((1.0 - t) / 2) ** 3
    )
    differences = transported_mean(xy, 1.0, scale, polar) - transported_mean(xy, 1.0, scale, scales)
    for offset in (0, n, 2 * n):
        np.testing.assert_allclose(differences[offset + index], expected, atol=5.0e-11)
    ordinary, finite, persistent = np.split(np.exp(polar.log_shape_prior), 3)
    np.testing.assert_allclose(ordinary + finite + persistent, np.exp(LOGPRIOR))
    np.testing.assert_array_equal(finite, persistent)
    np.testing.assert_allclose((finite[index] + persistent[index]) / ordinary[index], variances[bearing])
    assert np.all(ordinary > 0)
