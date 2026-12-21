"""Broad directional gaps, radial truncation and posterior geometry."""

from dataclasses import replace

import numpy as np
import pytest

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import resolve_dataset
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import registry, with_transport
from src.empirical_isopach.models.wrapped_angular import geometry, packet
from src.empirical_isopach.models.wrapped_angular.field import Deposit, RegionalField
from src.empirical_isopach.models.wrapped_angular.reach import AngularReach, ProtectedReach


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


@pytest.mark.parametrize("transport", geometry.LOCALIZED_MODES)
@pytest.mark.parametrize("gap", [0., 36.])
def test_localized_reach_is_bounded_on_physical_disk(gap, transport):
    rim = EarthDomain.wgs84(0.).rho_max
    radii = np.r_[0., np.geomspace(.001, rim, 80)]
    points = rays(np.linspace(-30., 300., len(radii)), radii)
    warp = AngularReach(((np.pi, 1., .9),), rim)
    mode = geometry.Continuation(transport, gap, (.5,)*16, reach=warp)
    # Even in the deformed coordinates the dispersed upper envelope
    # applies on the original physical Earth, where we integrate.
    for scale in geometry.SCALES:
        means = geometry.transported_mean(points, 1., scale, mode)
        q = np.hypot(radii, scale)
        reach = np.array(geometry.SHAPES)[:, 0, None]
        envelope = np.log(100. * (scale / q)**2 / (1. + (q - scale) / reach))
        assert np.all(means <= np.tile(envelope, (3, 1)) + 1.e-12)
    for power in (1., 2.):
        b = geometry.basis(points, 1., 12., 2., power, continuation=mode)
        np.testing.assert_allclose(b[0, 1:8], (gap**2 / (gap**2 + geometry.BANDS**2))**3 / np.sqrt(3.))
        assert not b[0, 8:].any()
        assert np.linalg.eigvalsh(b @ b.T).min() > -1.e-9
        assert np.all(np.exp(np.sum((b-b[0])**2, axis=1)/2) <= geometry.INCREMENT_FACTOR)
        reference = geometry.basis(points, 1., 12., 2., power, "three-harmonic", mode)
        assert reference.shape[1] < b.shape[1]
        np.testing.assert_allclose(np.sum(reference**2, axis=1), np.sum(b**2, axis=1), rtol=1.e-13)
        assert np.max(np.abs(reference @ reference.T - b @ b.T)) > 1.e-7
    with pytest.raises(ValueError, match="Unknown angular covariance"):
        geometry.basis(points, 1., 12., 2., 1., "unsupported", mode)


@pytest.mark.parametrize("transport", geometry.LOCALIZED_MODES)
def test_localized_angular_covariance_and_identity_warp(transport):
    rim = EarthDomain.wgs84(0.).rho_max
    mode = geometry.Continuation(transport, 3., (.5,)*16, reach=AngularReach((), rim))
    angles = np.array([0., 180., 0., 180., 0., 180.])
    radii = [12., 12., 15., 15., 3072., 3072.]

    def contrasts(rotation):
        xy = rays(angles + rotation, radii)
        np.testing.assert_array_equal(mode.reach.transform(xy), xy)
        b = geometry.basis(xy, 1., 48., 1., 1., continuation=mode)
        delta = b[::2] - b[1::2]
        delta /= np.linalg.norm(delta, axis=1, keepdims=True)
        return delta @ delta.T

    gram = contrasts(0.)
    np.testing.assert_allclose(gram, contrasts(71.8), atol=1.e-12)
    assert gram[0, 1] > .95 and abs(gram[0, 2]) < .01


def test_full_bearings_retain_localized_prior():
    xy = rays(np.arange(0., 360., 30.), 12.)
    n = len(xy)
    obs = Observations(xy, np.log(np.linspace(5., 20., n)), np.zeros(n, bool), np.zeros(n), np.arange(n))
    with using_numerics("accelerated"):
        fit = with_transport(registry()["angular-reach"], geometry.LOCALIZED).fit(obs, 0.)
        assert fit.continuation.mode == geometry.LOCALIZED
        assert fit.continuation.reach is None
        field = RegionalField.from_fit(fit)
        probes = rays([0., 30., 170., 270.], [0., 3., 30., 150.])
        np.testing.assert_allclose(field.distribution(probes).quantile(.5),
                                   fit.distribution(probes).quantile(.5), atol=1.e-9)


def test_dispersed_warp_cannot_contract_coordinates_or_change_earth():
    rim = EarthDomain.wgs84(62.).rho_max
    for bump in ((0., 1., -.8), (0., -1., .8), (0., 1., 1.2), (np.nan, 1., 0.)):
        with pytest.raises(ValueError, match="bump"):
            AngularReach((bump,), rim)
    with pytest.raises(ValueError, match="WGS84"):
        AngularReach((), 10.)
    with pytest.raises(ValueError, match="deficit"):
        geometry.Flank(1., (-.1,)*24)
    warp = AngularReach(((0., 1., .8),), rim)
    mode = geometry.Continuation(geometry.LOCALIZED, 3., (.5,)*16, reach=warp)
    neutral = replace(mode, reach=AngularReach((), rim))
    xy = rays([0., 15., 180., 300.], [2., 12., 55., 340.])
    for fn, args in [(geometry.transported_mean, (12.,)), (geometry.basis, (12., 1., 2.))]:
        np.testing.assert_allclose(fn(xy, 1., *args, continuation=mode),
                                   fn(warp.transform(xy), 1., *args, continuation=neutral))


def test_narrow_prior_resolves_distal_crosswind_contrasts():
    # Compare the variance of two point differences across a six degree transect.
    def spread(mode, radius):
        xy = rays([10., 16.], radius)
        prior = geometry.Continuation(mode, 0., (1.,)*16)
        b = geometry.basis(xy, 1., 12., 1., 1., continuation=prior)
        return np.linalg.norm(b[0] - b[1])

    assert spread(geometry.NARROW, 300.) > 2 * spread(geometry.LOCALIZED, 300.)
    assert spread(geometry.NARROW, 2.) == pytest.approx(spread(geometry.LOCALIZED, 2.))


@pytest.mark.parametrize("family", ["angular-reach", "sparse-flank"])
def test_localized_variant_fit_and_packet_guard(family, tmp_path, monkeypatch):
    from src.empirical_isopach.models.wrapped_angular import regional

    monkeypatch.setattr(regional, "SCALES", (12.,))
    monkeypatch.setattr(regional, "GEOMETRIES", ((2., 1.),))
    monkeypatch.setattr(regional, "NOISES", (.55,))
    monkeypatch.setattr(regional, "ARCHIVES", ((0., 1., 1.),))
    xy = rays(np.linspace(50., 100., 14), np.linspace(100., 380., 14))
    n = len(xy)
    obs = Observations(xy, np.linspace(1., -2., n), np.zeros(n, bool), np.zeros(n), np.arange(n))
    model = with_transport(registry()[family], geometry.NARROW)
    fit = model.fit(obs, 0.)
    assert model.name == family + "+narrow-transport"
    if family == "angular-reach":
        assert isinstance(fit, ProtectedReach) and model.check(fit)
        with pytest.raises(ValueError, match="no joint"):
            RegionalField.from_fit(fit)
        fit = fit.narrow
    assert fit.continuation.mode == geometry.NARROW
    probes = np.vstack(([0., 0.], xy))
    b = geometry.basis(probes, fit.axis, 12., 2., 1., continuation=fit.continuation)
    assert np.all(np.exp(np.sum((b-b[0])**2, axis=1)/2) <= geometry.INCREMENT_FACTOR)
    field = RegionalField.from_fit(fit)
    np.testing.assert_allclose(fit.distribution(probes).quantile(.5),
                               field.distribution(probes).quantile(.5), atol=1.e-9)
    with pytest.raises(ValueError, match="Experimental"):
        packet.write(tmp_path / "posterior.npz", Deposit(field, None, None), {})


def test_transport_overrides_are_explicit():
    with pytest.raises(ValueError, match="Unsupported transport"):
        with_transport(registry()["angular-reach"], "unknown")
    with pytest.raises(ValueError, match="Unsupported transport"):
        with_transport(registry()["log-radius-gp"], geometry.LOCALIZED)


def test_empty_sector_preserves_full_distribution_including_across_seam(monkeypatch):
    from src.empirical_isopach.core.mixture_quantiles import LOG_ATOL
    from src.empirical_isopach.models.wrapped_angular import regional

    monkeypatch.setattr(regional, "SCALES", (12.,))
    monkeypatch.setattr(regional, "GEOMETRIES", ((2., 1.),))
    monkeypatch.setattr(regional, "NOISES", (.55,))
    monkeypatch.setattr(regional, "ARCHIVES", ((0., 1., 1.),))
    earth = EarthDomain.wgs84(46.)
    axes = [earth.axis_scale, 1 / earth.axis_scale]
    xy = rays(np.arange(-60., 61., 15.), 100.) * axes
    n = len(xy)
    data = Observations(xy, np.linspace(-1., 2., n), np.zeros(n, bool), np.zeros(n), np.arange(n))
    fitted = with_transport(registry()["angular-reach"], geometry.NARROW).fit(data, 46.)
    probes = rays([179., -179., 0., 30., 0.], [8., 500., 200., 200., 24.]) * axes
    w = fitted.narrow_weight(probes)
    np.testing.assert_allclose(w, [0., 0., 1., .5, .5], atol=1.e-9)
    np.testing.assert_array_equal(w[:3], [0., 0., 1.])
    poles = rays([0., 0., 120.], [0., earth.rho_max, earth.rho_max]) * axes
    np.testing.assert_allclose(fitted.narrow_weight(poles), 0., atol=1.e-12)
    obs = Observations(probes, np.zeros(5), np.array([False, True, True, True, True]), np.full(5, .2),
                       np.arange(5), lower_censored=[False, False, True, False, True],
                       interval_log_upper=[np.nan, np.nan, np.nan, np.nan, 1.])
    for noisy in (False, True):
        pooled, orig, narrow = [f.distribution(probes, noisy, obs.log_sd)
                                for f in (fitted, fitted.original, fitted.narrow)]
        np.testing.assert_allclose(np.exp(pooled.score(obs)),
                                   (1. - w) * np.exp(orig.score(obs)) + w * np.exp(narrow.score(obs)))
        for prob in [.025, .5, .975]:
            q = pooled.quantile(prob)
            np.testing.assert_allclose(pooled.cdf(q), prob, atol=1.e-9)
            np.testing.assert_allclose(q[:2], orig.quantile(prob)[:2], rtol=0., atol=LOG_ATOL)
            np.testing.assert_allclose(q[2:3], narrow.quantile(prob)[2:3], rtol=0., atol=LOG_ATOL)


def test_transition_between_separated_predictions_uses_full_mixture():
    from src.empirical_isopach.core.distributions import Marginals
    from src.empirical_isopach.models.wrapped_angular.reach import _Pool

    a = Marginals([1.], [[-100.]], [[1.]])
    b = Marginals([1.], [[100.]], [[1.]])
    q = _Pool(a, b, np.array([.5])).quantiles([.25, .5, .75])
    np.testing.assert_allclose(q[:, 0], [-100., 0., 100.], atol=1.e-9)
