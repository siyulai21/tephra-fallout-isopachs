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
from src.empirical_isopach.models.wrapped_angular.reach import AngularReach, CrosswindSupport, ProtectedReach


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


def cross_sections(latitude=0., angle=0., radii=(24., 120., 240.)):
    axis = EarthDomain.wgs84(latitude).axis_scale
    azimuth = np.array([-60., -20., -10., 0., 10., 20., 60.]) + angle
    xy = np.vstack([rays(azimuth, r) for r in radii]) * [axis, 1 / axis]
    y = np.tile([1., 1., 1.5, 4., 1., 1.5, 1.], len(radii))
    return Observations(xy, np.log(y), np.zeros(len(y), bool), np.zeros(len(y)), np.arange(len(y)))


def test_crosswind_requires_replication_and_distinct_measured_flanks():
    earth = EarthDomain.wgs84(0.)
    data = cross_sections()
    support = CrosswindSupport.from_training(data, earth)
    assert len(support.far) == 2 and len(support.near) == 1
    # Keep both centres, but remove one inner flank at the second distal ring.
    partial = data.subset(np.arange(len(data.xy)) != 15)
    duplicated = partial.subset(np.r_[np.arange(len(partial.xy)), 15, 15, 15])
    minimum = replace(data, reported_minimum=data.row_ids == 15)
    upper = replace(data, censored=data.row_ids == 15)
    for invalid in (partial, duplicated, minimum, upper, cross_sections(radii=(40., 120., 135.)),
                    replace(data, log_value=np.zeros(len(data.xy)))):
        assert CrosswindSupport.from_training(invalid, earth) is None


def test_support_rotates_across_seam_and_fades_out_of_unresolved_waist():
    earth = EarthDomain.wgs84(46.)
    azimuth = np.array([0., 0., 0., 0., 0., 0., 45., 90., 180.])
    radius = np.array([0., 24., 60., 96., 144., 192., 240., 240., 240.])
    for shift in (0., 179., -179., 265.):
        d = cross_sections(46., shift)
        d = d.subset(np.arange(len(d.xy))[::-1])
        a = CrosswindSupport.from_training(d, earth)
        weight = a.weight(np.deg2rad(azimuth + shift), radius)
        np.testing.assert_allclose(weight[:6], [0., 1., 0., 0., .5, 1.], atol=1e-12)
        assert 0. < weight[6] < 1. and np.all(weight[7:] == 0.)
        b = CrosswindSupport.from_training(d.subset(d.row_ids >= 7), earth)
        assert b.weight(np.deg2rad(azimuth + shift), radius)[1] == 0.


def test_crosswind_inclusive_limits_are_rotation_invariant():
    earth = EarthDomain.wgs84(46.)
    for rotation in (0., 2., 4., 17., 171., 285.):
        # Exactly the distance, contrast, angular and replication cutoffs.
        angles = np.array([-22.5, -4., 0., 4., 22.5]) + rotation
        xy = np.vstack((rays(angles, 96.), rays(angles + 15., 144.)))
        xy *= [earth.axis_scale, 1 / earth.axis_scale]
        y = np.log([2., 2., 4., 2., 2.] * 2)
        obs = Observations(xy, y, np.zeros(10, bool), np.zeros(10), np.arange(10))
        assert len(CrosswindSupport.from_training(obs, earth).far) == 2


def test_st_helens_training_support_and_unresolved_surveys():
    from src.empirical_isopach.models.wrapped_angular.validation import partitions

    path = resolve_dataset("mount-st-helens-1980")
    data, meta = audited_data(path)
    earth = EarthDomain.wgs84(meta["vent_lonlat"][1])
    _, train, withheld = next(iter(partitions(data, meta, path, "distal")))
    assert (len(train.xy), len(withheld.xy)) == (154, 52)
    support = CrosswindSupport.from_training(train, earth)
    x, y = (withheld.xy * [1 / earth.axis_scale, earth.axis_scale]).T
    # The new support test must retain the old distal distribution.
    np.testing.assert_array_equal(support.weight(np.arctan2(x, y), np.hypot(x, y)), 1.)
    # Full survey. Keep the measured secondary high near 41 km, return to
    # the parent before the old 2 cm spur, and retain the distal fan only
    # downwind. The old north-side notch gets a partial contribution.
    full = CrosswindSupport.from_training(data, earth)
    weights = full.weight(np.deg2rad([59., 69., 69., 225., 45.]),
                          np.array([41., 90., 411., 411., 62.]))
    np.testing.assert_array_equal(weights[:4], [1., 0., 1., 0.])
    assert 0. < weights[4] < .5
    for slug in ("vesuvius-1631", "hudson-1991", "tajogaite-2021"):
        observations, metadata = audited_data(resolve_dataset(slug))
        domain = EarthDomain.wgs84(metadata["vent_lonlat"][1])
        assert CrosswindSupport.from_training(observations, domain) is None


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
    if family == "angular-reach":
        original = registry()[family].fit(obs, 0.)
        fallback = model.fit(obs, 0.)
        np.testing.assert_array_equal(fallback.distribution(xy).quantile(.5),
                                      original.distribution(xy).quantile(.5))
        obs = cross_sections()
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
    data = cross_sections(46.)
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


def test_trend_protection_includes_one_ray_arcs_and_respects_rotation():
    from src.empirical_isopach.models.wrapped_angular.trend import protected_arcs

    # Even a ring of four bearings leaves only one spoke in each 180° arc.
    assert protected_arcs(np.arange(4) * np.pi / 2) == ((0., 2*np.pi),)
    assert protected_arcs(np.arange(6) * np.pi / 3) == ()
    for turn in [0., .1, 91., 187., 351.]:
        angles = np.r_[np.arange(-100., 101., 20.), 180.] + turn
        rays0 = np.sort(np.angle(np.exp(1j*np.deg2rad(angles))))
        (arc,) = protected_arcs(rays0)
        centre, width = arc
        assert np.rad2deg(width) == pytest.approx(160.)
        assert np.cos(centre - np.deg2rad(turn)) == pytest.approx(-1.)


@pytest.fixture
def trend_model(monkeypatch):
    from src.empirical_isopach.models.wrapped_angular import regional

    monkeypatch.setattr(regional, "SCALES", (12.,))
    monkeypatch.setattr(regional, "GEOMETRIES", ((2., 1.),))
    monkeypatch.setattr(regional, "NOISES", (.55,))
    monkeypatch.setattr(regional, "ARCHIVES", ((0., 1., 1.),))
    return with_transport(registry()["angular-reach"], "transport-trend")


def test_trend_keeps_supported_narrow_and_falls_back_on_sparse_surveys(trend_model):
    for name in ("sparse-flank", packet.FAMILY):
        with pytest.raises(ValueError, match="Unsupported"):
            with_transport(registry()[name], "transport-trend")
    fit = trend_model.fit(cross_sections(), 0.)
    assert isinstance(fit, ProtectedReach)
    for n in (3, 4):
        obs = Observations(rays(np.arange(n) * 360 / n, 100.), np.arange(n, dtype=float),
                           np.zeros(n, bool), np.zeros(n), np.arange(n))
        baseline = registry()["angular-reach"].fit(obs, 0.)
        fallback = trend_model.fit(obs, 0.)
        assert fallback.continuation == baseline.continuation
        np.testing.assert_array_equal(fallback.distribution(obs.xy).quantile(.5),
                                      baseline.distribution(obs.xy).quantile(.5))


def test_trend_median_and_bed_are_the_same_spatial_shift(trend_model):
    from src.empirical_isopach.models.review import Median
    from src.empirical_isopach.models.wrapped_angular.trend import TransportTrend

    earth = EarthDomain.wgs84(46.)
    axes = [earth.axis_scale, 1 / earth.axis_scale]
    xy = rays(np.r_[np.arange(-100., 101., 20.), 180., 180.], [120.]*12 + [24.]) * axes
    n = len(xy)
    obs = Observations(xy, np.linspace(2., -1., n), np.zeros(n, bool), np.zeros(n), np.arange(n))
    with using_numerics("accelerated"):
        fit = trend_model.fit(obs, 46.)
        assert isinstance(fit, TransportTrend) and trend_model.check(fit)
        assert len(fit.rays) == 12
        with pytest.raises(ValueError, match="no joint"):
            RegionalField.from_fit(fit)
        probes = rays([180., -118., 100., 70., 0., 0., 0., 0.],
                      [200., 600., 50., 240., 120., 30., 0., earth.rho_max]) * axes
        shift, weight = fit.adjustment(probes)
        np.testing.assert_allclose(weight, [0., 0., 0., .25, .5, .5, 0., 0.], atol=1.e-12)
        np.testing.assert_array_equal(shift[:3], 0.)
        assert abs(shift[4]) > 1.e-4
        assert np.max(abs(shift)) <= np.log(4.)
        # A very large contrast still fades smoothly over the inner survey.
        huge = replace(fit, difference=np.full_like(fit.difference, 1.e4))
        np.testing.assert_allclose(huge.adjustment(probes)[0][4:6],
                                   [np.log(2.), np.log(4.)/257.], atol=1.e-12)
        a, b = [model.distribution(probes).quantile(.5) for model in (fit.original, fit.narrow)]
        latent = fit.distribution(probes)
        np.testing.assert_allclose(latent.cdf(a + shift), .5, atol=1.e-8)
        np.testing.assert_allclose(Median(fit).central(probes)*np.log(10.),
                                   latent.quantile(.5), atol=1.e-8)
        sd = np.linspace(.1, .4, len(probes))
        bed = fit.distribution(probes, noise=True, log_sd=sd)
        y = np.linspace(-3., 1., len(probes))
        original = fit.original.distribution(probes, True, sd)
        narrow = fit.narrow.distribution(probes, True, sd)
        expected = ((1. - weight) * original.cdf(y - shift)
                    + weight * narrow.cdf(y - shift - a + b))
        np.testing.assert_allclose(bed.cdf(y), expected, atol=1.e-10)
        np.testing.assert_array_equal(bed.cdf(y)[:3], original.cdf(y)[:3])


def test_trend_collapses_in_very_narrow_corridors(trend_model):
    earth = EarthDomain.wgs84(0.)
    axes = [earth.axis_scale, 1 / earth.axis_scale]
    xy = rays(np.arange(5.), 100.) * axes
    obs = Observations(xy, np.arange(5, dtype=float), np.zeros(5, bool), np.zeros(5), np.arange(5))
    fit = trend_model.fit(obs, 0.)
    # Only a 2° opening between the overlapping single-spoke protections.
    # Even an extreme contrast must not create a full-height narrow spur.
    huge = replace(fit, difference=np.full_like(fit.difference, 1.e4))
    delta, weight = huge.adjustment(rays([1., 2., 3.], 250.) * axes)
    np.testing.assert_array_equal(delta[[0, 2]], 0.)
    assert 0. < delta[1] < .005 and 0. < weight[1] < .002


def test_trend_map_handles_separated_mixtures_on_reference_backend():
    from src.empirical_isopach.core.distributions import Marginals
    from src.empirical_isopach.models.wrapped_angular.trend import TransportTrend

    class Separated:
        def distribution(self, xy):
            return Marginals([.5, .5], np.tile([[-100.], [100.]], (1, len(xy))),
                             np.tile([[1.], [4.]], (1, len(xy))))

    earth = EarthDomain.wgs84(0.)
    xy = rays(np.arange(0., 360., 30.), 100.)
    angles = AngularReach.directions(xy, earth)
    with using_numerics("reference"):
        model = TransportTrend.from_training(Separated(), Separated(), earth, angles, (), xy)
        probes = np.array([[0., 0.], [0., 250.]])
        expected = model.distribution(probes).quantile(.5)
        # Keep the original reference quantile at the vent. In the pool
        # the plateau guard resolves the unequal tails of the components.
        assert expected[0] == 0.
        assert expected[1] == pytest.approx(-100./3)
        np.testing.assert_allclose(model.median(probes), expected, atol=1.e-9)
