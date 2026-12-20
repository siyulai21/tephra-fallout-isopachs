"""Geometry, likelihood and replay checks for the anchored wrapped continuation."""

import numpy as np
import pytest

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import registry
from src.empirical_isopach.models.wrapped_angular import anchored, packet
from src.empirical_isopach.models.wrapped_angular.field import Deposit, RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import SHAPES


def polar(degrees, km):
    theta = np.deg2rad(degrees)
    return np.column_stack((np.sin(theta), np.cos(theta))) * np.asarray(km)[..., None]


def warp(sites, azimuth=180., eccentricity=.8):
    east, north = polar([azimuth], eccentricity)[0]
    return anchored.AnchoredReach(anchored.open_arcs(sites), (eccentricity, east, north),
                                  EarthDomain.wgs84(40.).rho_max)


def test_shoreline_and_persistent_gap():
    # Terrestrial sampling ends at 5 km, apart from one long transect.
    ring = polar(np.arange(0., 360., 45.) + 22.5, 5.)
    assert not anchored.open_arcs(np.vstack([ring, ring[0] * 30]))
    assert not anchored.open_arcs(np.vstack([ring[:3], ring[:3], [0., 0.]]))
    south = polar([125., 150., 180., 220.], 20.)
    near = warp(np.vstack([south, [0., 5.]]))
    far = warp(np.vstack([south, [0., 150.]]))
    points = polar([0., 0., 0.], [5., 50., 100.])
    np.testing.assert_array_equal(far.transform(points), points)
    assert near.transform(points)[0, 1] == 5.
    assert 100 < near.transform(points)[-1, 1] < warp(south).transform(points)[-1, 1]
    np.testing.assert_array_equal(warp(south, eccentricity=0.).transform(points), points)
    np.testing.assert_array_equal(warp(south, azimuth=0.).transform(points), points)


@pytest.mark.parametrize("angles", [[358., 0., 1., 2.], [52., 100., 198., 236., 301.]])
def test_integral_against_independent_midpoints(angles):
    # Include an open interval longer than 240 degrees and a gap across north.
    radii = np.arange(1, len(angles) + 1) * 16.
    field = warp(polar(angles, radii))
    phi = (np.arange(65536) + .5) * 360 / 65536
    dist = np.abs((phi[:, None] - angles + 180) % 360 - 180)
    height = np.where(dist <= 60, radii, 0.).max(axis=1)
    vacant = dist.min(axis=1) > 22.5
    for angle, radius in [(0., 120.), (179., 23.), (304., 300.), (35., 58.)]:
        delta = (phi - angle + 180) % 360 - 180
        weight = np.where(abs(delta) < 60, 1 + np.cos(np.deg2rad(3 * delta)), 0.)
        excess = np.maximum(0., radius - height)**2
        fraction = np.average(vacant * excess / (excess + height**2 + 144), weights=weight)
        dilation = 1 + .4 * (1 + np.cos(np.deg2rad(angle))) * fraction
        expected = dilation / np.sqrt(1 + (dilation**2 - 1) * (radius / field.rim_km)**2)
        actual = np.linalg.norm(field.transform(polar([angle], radius))) / radius
        assert actual == pytest.approx(expected, abs=1.e-4)


def test_rotation_radial_order_and_alignment():
    angles = np.array([74., 120., 180., 228., 242., 359., 359.])
    distances = [4., 13., 55., 77., 8., 2., 36.]
    sites = polar(angles, distances)
    field = warp(sites)
    np.testing.assert_array_equal(field.transform(sites), sites)
    radii = np.r_[0., np.geomspace(1.e-6, field.rim_km, 512)]
    for angle in [0., 83., 183., 299.]:
        xy = polar(np.full(len(radii), angle), radii)
        mapped = field.transform(xy)
        length = np.linalg.norm(mapped, axis=1)
        assert np.all(np.diff(length) > 0)
        np.testing.assert_allclose(mapped[[0, -1]], xy[[0, -1]])
        assert np.all((length >= radii - 1.e-10) & (length <= 2 * radii))
    probe = polar(np.arange(360), 100.)
    baseline = np.linalg.norm(field.transform(probe), axis=1)
    for shift in [3.4, 80., 181.]:
        moved = polar(angles + shift, distances)
        repeated = warp(np.vstack([moved[::-1], moved, [0., 0.]]), 180. + shift)
        rotated = repeated.transform(polar(np.arange(360) + shift, 100.))
        np.testing.assert_allclose(np.linalg.norm(rotated, axis=1), baseline, atol=1.e-10, rtol=0.)
    angles[-1] += .00001
    perturbed = warp(polar(angles, distances)).transform(probe)
    np.testing.assert_allclose(np.linalg.norm(perturbed, axis=1), baseline, atol=1.e-4, rtol=0.)


def test_conditional_distribution_and_draws(tmp_path):
    latitude = 40.
    axis = EarthDomain.wgs84(latitude).axis_scale
    stretch = [axis, 1 / axis]
    sites = polar([95., 110., 125., 138., 158., 175., 210.], [6., 18., 40., 10., 60., 13., 20.])
    obs = Observations(sites * stretch, np.log([9., 18., 2., 30., 1., 10., 3.]),
                       np.zeros(7, bool), np.zeros(7), np.arange(7))
    models = registry()
    with using_numerics("accelerated"):
        parent = models["wrapped-angular-covariance"].fit(obs, latitude)
        fit = models["anchored-reach"].fit(obs, latitude)
        reach = fit.continuation.reach
        assert models["anchored-reach"].check(fit)
        np.testing.assert_array_equal(parent.weights, fit.weights)
        np.testing.assert_array_equal(parent.distribution(obs.xy, True).quantile(.5),
                                      fit.distribution(obs.xy, True).quantile(.5))
        # Check all dilution blocks against the direct posterior expectation.
        e, a = np.tile(np.asarray(SHAPES), (3, 1))[[j for _, j, _ in fit.parts], 1:].T
        mean, east, north = reach.drift
        expected = fit.weights @ (e * (1 - np.cos(.7 - a)))
        assert mean - east * np.sin(.7) - north * np.cos(.7) == pytest.approx(expected)
        xy = polar([0., 35., 260., 320.], 90.)
        target = reach.transform(xy) * stretch
        assert np.max(np.linalg.norm(target, axis=1)) > 91
        old, new = map(RegionalField.from_fit, (parent, fit))
        np.testing.assert_allclose(old.distribution(target).quantile(.5),
                                   fit.distribution(xy * stretch).quantile(.5))
        np.testing.assert_allclose(old.coherent(8)(target), new.coherent(8)(xy * stretch))
        with pytest.raises(ValueError, match="angular reach"):
            packet.write(tmp_path / "posterior.npz", Deposit(new, None, None), {})
