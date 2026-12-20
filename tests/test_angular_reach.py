"""Broad directional gaps, radial truncation and posterior geometry."""

from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import registry
from src.empirical_isopach.models.wrapped_angular import geometry, packet
from src.empirical_isopach.models.wrapped_angular.field import Deposit, RegionalField
from src.empirical_isopach.models.wrapped_angular.reach import AngularReach


def rays(degrees, radius=1.):
    theta = np.deg2rad(degrees)
    return np.column_stack((np.sin(theta), np.cos(theta))) * np.asarray(radius)[..., None]


def test_radial_truncation_and_sparse_directions():
    earth = EarthDomain.wgs84(0.)
    # A coastline cuts off all long transects, leaving full angular coverage.
    stretch = np.array([earth.axis_scale, 1 / earth.axis_scale])
    ring = rays(np.arange(0, 360, 15), 5.) * stretch
    assert AngularReach.from_training(np.vstack([ring, 10 * ring[:6]]), earth) is None
    assert AngularReach.from_training(ring, earth) is None
    assert AngularReach.from_training(np.zeros((1, 2)), earth) is None
    assert AngularReach.from_training(ring[:3], earth) is None
    # Even the two-step arcs here span exactly the 120 degree threshold.
    assert AngularReach.from_training(ring[::4], earth) is None
    assert AngularReach.from_training(ring[4::4], earth) is not None
    assert AngularReach.from_training(ring[:4], earth) is not None
    for slug, active in (("tajogaite-2021", False), ("vesuvius-1631", True)):
        data, meta = audited_data(resolve_dataset(slug))
        gap = AngularReach.from_training(data.xy, EarthDomain.wgs84(meta["vent_lonlat"][1]))
        assert (gap is not None) == active


def test_rotation_seam_and_duplicate_rays():
    angles = np.arange(90., 280., 10.)
    earth = EarthDomain.wgs84(61.)
    stretch = np.array([earth.axis_scale, 1 / earth.axis_scale])
    xy = rays(angles) * stretch
    gap = AngularReach.from_training(xy, earth)
    repeated = AngularReach.from_training(np.vstack([xy[::-1], xy, 2 * xy[-1], [0., 0.]]), earth)
    probes = np.arange(360.)
    length = np.linalg.norm(gap.transform(rays(probes, 100.)), axis=1)
    np.testing.assert_allclose(repeated.transform(rays(probes)), gap.transform(rays(probes)))
    assert length[0] == length.max() and length[0] > length[90] > length[180]
    for shift in (13.7, 180., 289.):
        rotated = AngularReach.from_training(rays(angles + shift) * stretch, earth)
        np.testing.assert_allclose(
            np.linalg.norm(rotated.transform(rays(probes + shift, 100.)), axis=1), length, atol=1.e-11)
    # Retaining one spoke across the gap lowers the prior even with multiple beds on it.
    retained = AngularReach.from_training(np.vstack([xy, rays([0, 0], [1., 10.])]), earth)
    assert 100 < retained.transform(rays([0], 100.))[0, 1] < length[0]


def test_radial_order_poles_and_wrapped_features():
    earth = EarthDomain.wgs84(0.)
    xy = rays(np.arange(10, 161, 10), 8.)
    a = AngularReach.from_training(xy * [earth.axis_scale, 1 / earth.axis_scale], earth)
    parent = geometry.Continuation.from_training(geometry.DEFAULT_CONTINUATION, xy, 1.)
    with pytest.raises(ValueError, match="wrapped parent"):
        geometry.Continuation(reach=a)
    option = replace(parent, reach=a)
    radii = np.r_[0., np.geomspace(1.e-5, earth.rho_max, 1000)]
    for angle in (0., 90., 180., 255., 359.):
        p = rays(np.full(len(radii), angle), radii)
        q = a.transform(p)
        z = np.linalg.norm(q, axis=1)
        np.testing.assert_allclose(p[[0, 1, -1]], q[[0, 1, -1]], rtol=1.e-10)
        assert np.all(np.diff(z) > 0)
        np.testing.assert_allclose(q[1:] / z[1:, None], p[1:] / radii[1:, None])
    # Training and prediction use identical deformations in both model terms.
    q = a.transform(xy)
    for func, args in [(geometry.transported_mean, (12.,)), (geometry.basis, (12., 2., 1.))]:
        np.testing.assert_allclose(func(xy, 1., *args, continuation=option),
                                   func(q, 1., *args, continuation=parent))


def test_thin_and_thick_sections_at_same_two_positions(tmp_path):
    xy = np.vstack([rays(np.arange(90., 271., 15.), r) for r in (5., 15.)] + [rays([0, 0], [5., 15.])])
    axis = EarthDomain.wgs84(0.).axis_scale
    xy *= [axis, 1 / axis]
    n = len(xy)
    values = np.repeat([60., 20.], (n - 2) // 2)
    model = registry()["angular-reach"]
    fits = []
    with using_numerics("accelerated"):
        for flank in ([6., 2.], [180., 60.]):
            obs = Observations(xy, np.log(np.r_[values, flank]), np.zeros(n, bool), np.zeros(n), np.arange(n))
            fit = model.fit(obs, 0.)
            fits.append(fit)
            np.testing.assert_array_equal(fit.data.xy, obs.canonical().xy)
            assert model.check(fit)
        thin, thick = [np.exp(f.distribution(rays([0], 10.) / axis).quantile(.5)[0]) for f in fits]
    assert fits[0].continuation == fits[1].continuation
    assert thin < 20 < thick
    with pytest.raises(ValueError, match="angular reach"):
        packet.write(tmp_path / "posterior.npz", Deposit(RegionalField.from_fit(fits[0]), None, None), {})
    with pytest.raises(ValueError, match="minimum"):
        model.fit(replace(obs, reported_minimum=np.arange(n) == 0).reported_bounds(), 0.)
