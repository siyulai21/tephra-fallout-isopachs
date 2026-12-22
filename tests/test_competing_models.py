"""Physical checks and common holdout contracts for competing fallout models."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import log_ndtr

from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.distributions import LogMixture
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import Model, registry, settling
from src.empirical_isopach.models.benchmark import METRICS, check_reference, evaluate, scores, summary
from src.empirical_isopach.models.review import Median, support
from src.empirical_isopach.models.wrapped_angular import fitting
from src.empirical_isopach.visualization.deposit_field import PolarField, sample_field


def mixed():
    return Observations(
        xy=[[0, 0], [6, 5], [-3, 4], [9, -20], [4, -1], [30, 7]],
        log_value=np.log([100, 42, 20, 3, 60, 9]), log_sd=np.arange(6)*.08,
        censored=[0, 0, 1, 1, 0, 0], row_ids=np.arange(2, 8),
        lower_censored=[0, 0, 0, 1, 0, 0], reported_minimum=[0, 1, 0, 0, 0, 0],
        interval_log_upper=[np.nan]*3 + [np.log(4), np.nan, np.nan],
    )


def test_first_passage_matches_direct_time_integration():
    # Independent product of hitting-time and horizontal displacement densities.
    h, w, diffusion = 7., .3, 1.5
    u = np.array([.7, -.4])
    xy = np.array([[0., 0.], [2., -1.], [-5., -3.], [24., 12.], [0., 17.]])

    def density(log_t, point):
        t = np.exp(log_t)
        first = h / np.sqrt(4*np.pi*diffusion*t**3) * np.exp(-(h-w*t)**2/(4*diffusion*t))
        spread = np.exp(-np.sum((point-u*t)**2)/(4*diffusion*t)) / (4*np.pi*diffusion*t)
        return t * first * spread

    integrated = np.array([quad(density, -25., 25., args=(x,), epsabs=1.e-18)[0] for x in xy])
    params = np.r_[0., np.log(h), np.log(w/(2*diffusion)), u/(2*diffusion), 0.]
    mu, _ = settling._kernel((np.linalg.norm(xy, axis=1), xy), params)
    np.testing.assert_allclose(mu, np.log(integrated/integrated[0]), atol=1.e-9, rtol=0.)
    # Integrating over the plane gives unit mass. At 1 cm vent
    # thickness the volume in km³ is 10^-5 divided by vent density.
    np.testing.assert_allclose(np.exp(settling._log_volume(params)[0]), 1.e-5 / integrated[0])


@pytest.mark.parametrize("wind", [(0., 0.), (.01, -.12), (1.e-9, 0.)])
def test_settling_volume_gradient_and_rotation(wind):
    theta = np.r_[np.log([30., 250., .05]), wind, 0.]
    v, gradient = settling._log_volume(theta)
    assert settling._log_volume(np.r_[theta[:3], -wind[1], wind[0], 0.])[0] == pytest.approx(v)
    epsilon = 1.e-6
    numeric = [(settling._log_volume(theta+d)[0] - settling._log_volume(theta-d)[0]) / (2*epsilon)
               for d in epsilon*np.eye(6)]
    np.testing.assert_allclose(gradient, numeric, atol=1.e-7)


@pytest.mark.parametrize("slug", ["aso-4", "vesuvius-1631"])
def test_settling_no_longer_hits_height_cap_or_invents_distant_peak(slug):
    from src.empirical_isopach.core.audit import audited_data
    case = next(item for item in datasets() if item["slug"] == slug)
    data, meta = audited_data(case["path"])
    lat = meta["vent_lonlat"][1]
    fit = settling.fit(data, lat)
    assert settling.check(fit)
    grid = sample_field(Median(fit), data, lat)
    report = support(grid, data, {}, [1., 2., 4., 8., 16.])
    assert not report["geological_screen"]["extreme_extension_cm"]
    if slug == "vesuvius-1631":
        assert report["grid_peak"]["radius_km"] < 20.
        sectors = report["contours"][2]["footprint"]["sectors"]
        assert sectors["E"]["reach_km"] > sectors["S"]["reach_km"]
    else:
        assert report["grid_peak"]["cm"] >= 16.


def test_mixed_objective_gradient_and_minimum_policy():
    data = mixed()
    chart = settling._chart(data.xy, EarthDomain.wgs84(45.))
    theta = settling.CENTRE + [0., .2, -.1, .14, -.06, .15]

    def value(x):
        return settling._objective(x, chart, data)[0]

    epsilon = 1.e-6
    numeric = [(value(theta+d)-value(theta-d))/(2*epsilon) for d in epsilon*np.eye(6)]
    np.testing.assert_allclose(settling._objective(theta, chart, data)[1], numeric, atol=1.e-7)
    f = settling.fit(data, 45.)
    other = settling.fit(replace(data, reported_minimum=None).subset(np.arange(5, -1, -1)), 45.)
    np.testing.assert_allclose(f.parameters, other.parameters)
    assert settling.check(f) and not settling.check(replace(f, at_bound=True))
    assert not settling.check(replace(f, converged_starts=2))
    with pytest.raises(ValueError, match="minimum"):
        settling.fit(data.reported_bounds(), 45.)


def test_scatter_rotation_and_antipode():
    domain = EarthDomain.wgs84(50.)
    stretch = np.array([domain.axis_scale, 1/domain.axis_scale])
    rays = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]]) * stretch
    calm = settling.Plume(domain, settling.CENTRE, np.eye(5)*.01, 3, False)
    xy = 20*rays
    np.testing.assert_allclose(calm.distribution(xy).means, calm.distribution(xy).means[0, 0])
    east = replace(calm, parameters=calm.parameters + [0, 0, 0, .1, 0, 0])
    north = replace(calm, parameters=calm.parameters + [0, 0, 0, 0, .1, 0])
    latent = east.distribution(xy)
    assert latent.means[0, 0] > latent.means[0, 1] > latent.means[0, 2]
    np.testing.assert_allclose(north.distribution(xy).means, np.roll(latent.means, 1, axis=1))
    errors = np.arange(4)*.2
    bed = east.distribution(xy, True, errors)
    np.testing.assert_allclose(bed.variances-latent.variances, np.array([[.8**2], [2.4**2]])+errors**2)
    rim = east.distribution(domain.rho_max*rays)
    np.testing.assert_allclose(rim.means, rim.means[0, 0])
    with pytest.raises(ValueError, match="outside"):
        east.distribution(1.1*domain.rho_max*rays)


def test_recover_direction_and_flag_missing_contour():
    d = mixed()
    angles = np.arange(12)*np.pi/6
    xy = np.vstack([r*np.column_stack((np.sin(angles), np.cos(angles))) for r in (5., 15., 40.)])
    truth = settling.CENTRE + [0, 0, 0, .1, -.05, 0]
    z, _ = settling._kernel(settling._chart(xy, EarthDomain.wgs84(0)), truth)
    data = Observations(xy, z, np.zeros(36), np.zeros(36), np.arange(36))
    field = settling.fit_single(data, 0)
    np.testing.assert_allclose(field.parameters[3:5], truth[3:5], atol=.002)
    # Multiple winds can describe this field. Check the observable total at each radius.
    joint = settling.fit(data, 0)
    predicted = joint.distribution(xy).means[0]
    np.testing.assert_allclose(predicted, z, atol=.025)
    np.testing.assert_array_equal(predicted.reshape(3, -1).argmax(1), z.reshape(3, -1).argmax(1))
    grid = sample_field(Median(field), d, 0.)
    detail = support(grid, d, {"full": {"visible_levels_cm": [4.]}}, [4., 1024.])
    assert detail["contours"][0]["views"] == ["full"]
    assert detail["contours"][1]["views"] == []
    assert detail["contours"][1]["longest_radius_km"] is None
    assert detail["contours"][1]["largest_loop_turns"] is None
    assert detail["grid_peak"]["radius_km"] > 0.


def test_vent_population_averages_directions_without_displacing_the_peak():
    xy = np.array([[-120., 0.], [0., 0.], [100., 100.], [-110., 8.], [500., -100.]])
    b = np.array([.1, 0.])
    angle = np.arange(512)*2*np.pi/512
    winds = .1*np.column_stack((np.cos(angle), np.sin(angle)))
    direct = np.average(np.exp(xy @ winds.T), weights=np.exp(12*np.cos(angle)), axis=1)
    drift, db = settling._wind_average(xy, b)
    np.testing.assert_allclose(drift, np.log(direct), atol=1.e-12)
    np.testing.assert_allclose(db[0], 0., atol=1.e-12)  # exact Bessel cancellation

    chart = (np.linalg.norm(xy, axis=1), xy)
    p = np.r_[np.log([2., 40., .02]), b]
    mu = settling._population(chart, p, True)[0]
    assert mu.argmax() == 1
    assert mu[1] == pytest.approx(settling._central_scales(p[None, :])[0][0])
    # Free drift still has the normalized first-passage density.
    single = np.r_[0., p[1:], 0.]
    single[0] = p[0] - settling._log_volume(single)[0]
    np.testing.assert_allclose(settling._population(chart, p, False)[0],
                               settling._kernel(chart, single)[0], atol=1.e-12)


def test_survey_weights_respect_rotation_repeated_sites_and_vent():
    domain = EarthDomain.wgs84(45.)
    stretch = np.array([domain.axis_scale, 1 / domain.axis_scale])
    xy = np.array([[0., 0.], [0., 1.], [1., 0.], [2., 0.], [1., 0.]])
    survey = settling._survey(xy*stretch, domain)
    np.testing.assert_allclose(survey.resultant, [2/3, 1/3])
    assert survey.weights.mean() == pytest.approx(1.)
    assert survey.weights[1] > survey.weights[2]
    np.testing.assert_allclose(survey.weights[2:], survey.weights[0])
    turn = np.array([[.6, -.8], [.8, .6]])
    rotated = settling._survey((xy[::-1] @ turn)*stretch, domain)
    np.testing.assert_allclose(rotated.weights[::-1], survey.weights)
    np.testing.assert_allclose(rotated.resultant, survey.resultant @ turn)
    vent = settling._survey(xy[:1], domain)
    np.testing.assert_array_equal(vent.weights, [1.])
    np.testing.assert_array_equal(vent.resultant, [0., 0.])


@pytest.mark.parametrize("regularize, tapered", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("turning", [False, True])
def test_joint_total_likelihood_gradient_and_conditional_information(turning, regularize, tapered):
    data = mixed()
    domain = EarthDomain.wgs84(45.)
    chart = settling._chart(data.xy, domain)
    survey = settling._survey(data.xy, domain) if regularize else None
    prior = settling._prior(turning)
    theta = prior[0] + np.linspace(.14, -.1, len(prior[0]))
    if turning:
        theta[-2] = .48
    taper = (settling._Taper(np.array([.6, .8]), np.array([9., 12.]), np.array([.3, 1.2]))
             if tapered else None)

    def objective(x):
        return settling._joint(x, chart, data, turning, prior, survey=survey, taper=taper)

    epsilon = 1.e-6
    numeric = [(objective(theta+d)[0] - objective(theta-d)[0]) / (2*epsilon)
               for d in epsilon*np.eye(len(theta))]
    np.testing.assert_allclose(objective(theta)[1], numeric, rtol=1.e-6, atol=2.e-7)
    info = settling._joint(theta, chart, data, turning, prior,
                           information=True, survey=survey, taper=taper)
    assert info.shape == (len(theta)-1,)*2
    np.linalg.cholesky(info)


def test_vent_taper_is_directional_and_needs_a_broad_term_and_a_wind():
    domain = EarthDomain.wgs84(0.)
    rays = np.array([[1., 0.], [0., 1.], [-1., 0.]])
    xy = np.vstack([np.zeros(2), 10*rays, domain.rho_max*rays])
    stretch = [domain.axis_scale, 1/domain.axis_scale]
    chart = settling._chart(xy*stretch, domain)
    training = tuple(x[:4] for x in chart)
    theta = settling._prior(False)[0].copy()
    theta[13:15] = rays[0]*.35
    assert settling._vent_taper(training, theta, rays[0]) is None
    theta[[1, 6, 11]] = np.log([2., 80., 6.])
    assert settling._vent_taper(training, theta, np.zeros(2)) is None
    calm = theta.copy()
    calm[13:15] = 0.
    assert settling._vent_taper(training, calm, rays[0]) is None
    taper = settling._vent_taper(training, theta, rays[0])
    unchanged, loss = taper.loss(chart)
    np.testing.assert_array_equal(unchanged, 0.)
    assert loss[0] == 0 and 0 <= loss[1] < loss[2] < loss[3]
    np.testing.assert_array_equal(loss[-3:], loss[-1])
    theta[13:15] = rays[1]*.35
    rotated = settling._chart(xy[:, ::-1]*stretch, domain)
    turn = settling._vent_taper(tuple(x[:4] for x in rotated), theta, rays[1])
    np.testing.assert_allclose(turn.loss(rotated)[1], loss)


@pytest.mark.parametrize("slug, cm", [
    ("mocho-neltume", 8.), ("mount-st-helens-1980", 1.), ("vesuvius-pollena-472", .25),
    ("mocho-pirehueico", .25), ("aniakchak-1931-t1", .25),
])
def test_vent_flare_contracts_without_truncating_transport(slug, cm):
    from src.empirical_isopach.core.audit import audited_data

    case = next(item for item in datasets() if item["slug"] == slug)
    data, meta = audited_data(case["path"])
    lat = meta["vent_lonlat"][1]
    old = registry()[settling.FAMILY].fit(data, lat)
    new = registry()[settling.TAPERED].fit(data, lat)
    np.testing.assert_array_equal(old.parameters[10:], new.parameters[10:])
    assert old.taper is None and new.taper is not None
    x, y = new.taper.axis
    rays = np.array([[-x, -y], [-y, x], [y, -x], [x, y]])
    distance = np.r_[0., np.geomspace(.1, 1200., 512)]
    points = rays[:, None, :]*distance[:, None]
    points *= [new.domain.axis_scale, 1/new.domain.axis_scale]

    def exits(fit):
        log_cm = fit.distribution(points.reshape(-1, 2)).means[0].reshape(4, -1)
        assert np.all(log_cm[:, 0] > np.log(cm))
        assert np.all(log_cm[:, -1] < np.log(cm))
        return distance[np.argmax(log_cm < np.log(cm), axis=1)]

    before, after = exits(old), exits(new)
    assert after[0] < .8*before[0]
    assert after[1:3].sum() < .9*before[1:3].sum()
    assert .95 < after[3]/before[3] < 1.05


def test_turning_preserves_annular_mass_and_antipode():
    theta = settling._prior(True)[0].copy()
    theta[18:20] = [.23, -.15]
    domain = EarthDomain.wgs84(50.)
    angle = np.arange(512)*2*np.pi/512
    rays = np.column_stack((np.sin(angle)*domain.axis_scale, np.cos(angle)/domain.axis_scale))
    chart = settling._chart(np.vstack([r*rays for r in [0., 50., 300., 500., domain.rho_max]]), domain)
    plain = settling._total(chart, theta, True)[0].reshape(5, -1)
    theta[-2] = .8
    bent = settling._total(chart, theta, True)[0].reshape(5, -1)
    np.testing.assert_allclose(np.exp(plain).mean(1), np.exp(bent).mean(1), rtol=1.e-11)
    np.testing.assert_allclose(bent[[0, 2, 4]], plain[[0, 2, 4]])
    np.testing.assert_allclose(bent[-1], bent[-1, 0])
    assert bent[1].argmax() < plain[1].argmax() and bent[3].argmax() > plain[3].argmax()


def test_free_drift_is_partially_pooled_but_the_turn_remains_independent():
    theta = settling._prior(True)[0].copy()
    theta[13:15] = [.06, -.1]
    r, j = settling._drift_penalty(theta, True, np.zeros(2))
    assert r[0] > 0
    assert not r[1:].any()
    assert not j[:, 15:].any()
    x = np.array([[0., 0.], [130., -250.], [900., 0.]])
    free = settling._population((np.linalg.norm(x, axis=1), x), theta[10:15], False)[0]
    assert np.max(free-free[0]) <= 3*r[0]
    theta[18:21] = [.1, -.1, .52]
    active, jac = settling._drift_penalty(theta, True, np.array([.72, -.35]))
    assert active[0] == pytest.approx(r[0])
    assert active[1:].any()
    assert not jac[:, 15:].any()


@pytest.mark.parametrize("slug, sector, maximum", [
    ("hunga-2022", "S", 200.),
    ("taupo-232", "N", 45.),
    ("askja-1875", "W", 20.),
])
def test_contracts_unsupported_reach_without_losing_vent(slug, sector, maximum):
    from src.empirical_isopach.core.audit import audited_data

    case = next(item for item in datasets() if item["slug"] == slug)
    data, meta = audited_data(case["path"])
    lat = meta["vent_lonlat"][1]
    for fit in (settling.fit_joint, settling.fit):
        grid = sample_field(Median(fit(data, lat)), data, lat)
        footprint = support(grid, data, {}, [1.])["contours"][0]["footprint"]
        reach = footprint["sectors"][sector]["reach_km"]
        if fit is settling.fit_joint:
            assert reach > maximum
        else:
            assert 0 < reach < maximum
            assert footprint["vent_inside"]
            assert not footprint["detached"]


def test_sparse_arc_counts_distinct_sites_across_seam_and_ignores_radial_cutoff():
    domain = EarthDomain.wgs84(65.)
    stretch = np.array([domain.axis_scale, 1/domain.axis_scale])
    angles = np.radians(np.r_[np.linspace(-65, 65, 19), 180.])
    xy = np.column_stack((np.sin(angles), np.cos(angles)))
    span, rear = settling._sparse_arc(xy*stretch, domain)
    assert np.degrees(span) == pytest.approx(230.)
    np.testing.assert_allclose(rear, [0., -1.], atol=1.e-12)
    rotate = np.array([[.6, -.8], [.8, .6]])
    other = np.vstack((xy[::-1], np.repeat(xy[-1:], 30, axis=0), [0., 0.]))
    width, direction = settling._sparse_arc((other @ rotate)*stretch, domain)
    assert width == pytest.approx(span)
    np.testing.assert_allclose(direction, rear @ rotate)
    # With only 19 sites the isolated southern ray separates two narrow gaps.
    assert settling._sparse_arc(np.delete(xy, 9, axis=0)*stretch, domain) is None
    assert settling._sparse_arc(xy[:3]*stretch, domain) is None
    ring = np.vstack((xy[:19], -xy[:19]))
    ring[ring[:, 0] < 0] *= .02
    assert settling._sparse_arc(ring*stretch, domain) is None


def test_shared_loss_keeps_the_vent_and_antipode_and_weakens_toward_transport():
    domain = EarthDomain.wgs84(43.)
    stretch = np.array([domain.axis_scale, 1/domain.axis_scale])
    axis = np.array([1., 0.])
    term = settling._SharedThinning(axis, np.radians(180.), .4)
    xy = np.array([[0., 0.], [-1., 0.], [-50., 0.], [0., 50.], [50., 0.],
                   [domain.rho_max, 0.], [0., -domain.rho_max]])
    v = term.basis(settling._chart(xy*stretch, domain), domain.rho_max)
    np.testing.assert_allclose(v[[0, 5, 6]], 0., atol=1.e-14)
    assert v[2] > v[3] > v[1] > v[4] >= 0.
    rotated = replace(term, axis=axis[::-1])
    chart = settling._chart(xy[:, ::-1]*stretch, domain)
    np.testing.assert_allclose(rotated.basis(chart, domain.rho_max), v)


def test_thick_bed_in_a_sparse_sector_can_veto_thinning():
    domain = EarthDomain.wgs84(0.)
    angles = np.radians(np.r_[np.linspace(-60., 60., 19), 180.])
    xy = 30*np.column_stack((np.sin(angles), np.cos(angles)))
    theta = settling._prior(False)[0].copy()
    theta[[4, 9, 14]] = .15
    theta[-1] = np.log(.2)
    pilot = settling.Populations(domain, theta, np.eye(15), 3, False, False)
    cm = pilot.distribution(xy).means[0].copy()
    data = Observations(xy, cm, censored=np.zeros(20, bool), log_sd=np.zeros(20),
                        row_ids=np.arange(20))
    assert settling._share_thinning(pilot, data).thinning is not None
    high = cm.copy()
    high[-1] += 2.
    assert settling._share_thinning(pilot, replace(data, log_value=high)) is pilot
    calm = replace(pilot, parameters=settling._prior(False)[0])
    assert settling._share_thinning(calm, data) is calm


@pytest.mark.parametrize("slug", ["tajogaite-2021", "hudson-1991", "aso-4"])
def test_shared_rate_uses_training_coverage_and_keeps_the_pilot(slug):
    from src.empirical_isopach.core.audit import audited_data

    case = next(item for item in datasets() if item["slug"] == slug)
    data, meta = audited_data(case["path"])
    lat = meta["vent_lonlat"][1]
    pilot = settling.fit_tapered(data, lat)
    field = settling.fit_shared(data.subset(np.arange(len(data.xy))[::-1]), lat)
    np.testing.assert_array_equal(field.parameters, pilot.parameters)
    before = pilot.distribution(data.xy)
    after = field.distribution(data.xy)
    assert np.all(after.means <= before.means)
    if slug == "tajogaite-2021":
        assert field.thinning is None
        np.testing.assert_array_equal(field.covariance, pilot.covariance)
        np.testing.assert_array_equal(after.means, before.means)
        return
    assert field.thinning is not None
    if slug == "hudson-1991":
        assert field.thinning.strength > .4
    else:
        assert field.thinning.strength < .2
    np.testing.assert_array_equal(field.covariance[:-1, :-1], pilot.covariance)
    assert field.covariance[-1, -1] > 0
    loss = field.thinning.basis(settling._chart(data.xy, field.domain), field.domain.rho_max)
    np.testing.assert_allclose(before.means[0] - after.means[0], field.thinning.strength*loss,
                               atol=1.e-12)
    np.testing.assert_allclose(after.variances[0] - before.variances[0],
                               field.covariance[-1, -1]*loss**2, atol=1.e-12)


@pytest.mark.parametrize("method", [settling.fit, settling.fit_tapered, settling.fit_shared])
def test_repeated_transects_resolve_st_helens_but_are_required_for_a_turn(method):
    from src.empirical_isopach.core.audit import audited_data

    case = next(item for item in datasets() if item["slug"] == "mount-st-helens-1980")
    data, meta = audited_data(case["path"])
    lat = meta["vent_lonlat"][1]
    fit = method(data, lat)
    assert fit.turning and settling.check(fit)
    radius, _ = settling._chart(data.xy, fit.domain)
    distal = (radius >= 200.) & ~data.censored & ~data.reported_minimum
    cm = np.exp(data.log_value[distal])
    pred = np.exp(fit.distribution(data.xy[distal]).means[0])
    assert np.count_nonzero((cm >= 1.) & (pred >= 1.)) >= 29
    assert np.count_nonzero((cm < 1.) & (pred >= 1.)) <= 1
    assert np.count_nonzero((cm >= 2.) & (pred >= 2.)) >= 9
    assert not np.any((cm < 2.) & (pred >= 2.))
    assert not method(data.subset(radius < 90.), lat).turning


@pytest.mark.parametrize("family", [settling.FAMILY, settling.TAPERED, settling.SHARED])
def test_joint_review_reports_its_own_grid_and_turn(family):
    from src.empirical_isopach.models.review import pair

    case = next(item for item in datasets() if item["slug"] == "mount-st-helens-1980")
    _, _, fields, receipt = pair(case, registry()[family], "eruptions",
                                 baseline="wrapped-angular-covariance")
    assert "crosswind_support" not in receipt  # reserved for Angular Reach diagnostics
    if family == settling.SHARED:
        thinning = receipt["settling"].pop("shared_thinning")
        assert 220 < thinning["gap_degrees"] < 240
        assert thinning["strength"] > 0 and thinning["conditional_sd"] > 0
        assert np.linalg.norm(thinning["axis_east_north"]) == pytest.approx(1.)
    if family in (settling.TAPERED, settling.SHARED):
        taper = receipt["settling"].pop("vent_taper")
        assert taper["strength"][0] == 0 < taper["strength"][1]
        assert np.linalg.norm(taper["axis_east_north"]) == pytest.approx(1.)
    assert receipt["settling"] == dict(populations=4, turning=True, radii=385, bearings=1440)
    assert fields[1].log10_cm.shape == (385, 1440)


def test_turns_separate_a_north_facing_indentation_from_a_convex_tip():
    radii = np.linspace(0., 5., 101)
    angles = np.arange(360)*np.pi/180

    def turns(reach, scale=1.):
        field = PolarField(radii*scale, 1 - radii[:, None]/reach, 1.2)
        rows = support(field, mixed().subset(slice(1)), {}, [1.])["contours"]
        return rows[0]["largest_loop_turns"]

    circle = turns(np.full_like(angles, 2.05))
    for row in circle:
        assert row["max_inward_deg"] == 0.
        assert row["inward_at"] is None
        assert row["max_outward_deg"] == pytest.approx(360*row["arc_fraction"], abs=.05)

    # A dimple straddling the angular seam. Rotating and rescaling preserves
    # the turn, but moves the maximum from north to east.
    notch = 2. - 1.75*np.cos(angles)
    for north, east in zip(turns(notch), turns(np.roll(notch, 90), 2.), strict=True):
        assert north["max_inward_deg"] > 45
        assert north["inward_at"]["north_km"] == pytest.approx(.25, abs=.01)
        assert north["inward_at"]["nearest_row"] == 2
        assert east["inward_at"]["east_km"] == pytest.approx(.50, abs=.01)
        assert east["max_inward_deg"] == pytest.approx(north["max_inward_deg"], abs=.5)
        assert east["arc_km"] == pytest.approx(2*north["arc_km"])


class Standard:
    def distribution(self, xy, noise=False, log_sd=0.):
        assert noise and len(log_sd) == len(xy)
        return LogMixture([1.], np.zeros((1, len(xy))), np.ones((1, len(xy))))


def test_scores_restore_one_sided_evidence_and_separate_coverage():
    d = mixed()
    d.log_value[:] = [0, 45, -45, 0, 2, -2]
    result = scores(Standard(), d)
    assert result["measured"] == 3
    assert result["minimum"] == result["upper"] == result["interval"] == 1
    assert result["upper_nll"] == pytest.approx(-log_ndtr(-45))
    assert result["minimum_nll"] == pytest.approx(-log_ndtr(-45))
    assert result["interval_nll"] == pytest.approx(-np.log(np.exp(log_ndtr(np.log(4)))-.5))
    assert result["coverage50"] == result["coverage95"] == pytest.approx(1/3)
    assert scores(Standard(), d.subset([1, 2]))["coverage95"] is None


def test_wrapped_adapter_replays_production_predictions():
    train = mixed().subset([0, 1, 4, 5])
    test = mixed().subset([2, 3])
    wrapped = registry()["wrapped-angular-covariance"].fit(train, 25.)
    bed = wrapped.distribution(test.xy, True, test.log_sd)
    _, _, ref, _ = fitting.fit(train, 25., target=test)
    np.testing.assert_allclose(bed.score(test), ref["log_score"])
    np.testing.assert_allclose(bed.cdf(test.log_value), ref["cdf"])


def test_custom_model_sees_only_signed_training_ids():
    seen = []

    def fit(data, latitude):
        seen.append(data.row_ids.tolist())
        return Standard()

    model = Model("constant", "Test only", fit)
    assert registry(model)["constant"] is model
    with pytest.raises(ValueError, match="unique"):
        registry(model, model)
    case = next(r for r in datasets() if r["slug"] == "vesuvius-1631")
    root = Path("eruptions")
    ref = root / case["slug"] / "results/wrapped-angular-covariance"
    published = json.loads((ref / "partitions.json").read_bytes())
    rows = list(evaluate(case, [model], root))
    assert len(seen) == len(rows) == len(published)
    for ids, row in zip(seen, rows, strict=True):
        split = published[f"{row['design']}-{row['fold']}"]
        assert ids == split["train"] and set(ids).isdisjoint(split["test"])
        assert row["withheld"] == len(split["test"])


def test_check_reference_rejects_edited_splits(tmp_path):
    raw = b'{"geographic-1": {"train": [3], "test": [4]}}'
    meta = {"input_sha256": "test"}
    (tmp_path / "partitions.json").write_bytes(raw)
    (tmp_path / "report.json").write_text(json.dumps(
        dict(**meta, artifacts_sha256={"partitions.json": sha256(raw).hexdigest()})))
    with pytest.raises(ValueError, match="membership"):
        check_reference(tmp_path, meta, {"geographic-1": {"train": [4], "test": [3]}})
    (tmp_path / "partitions.json").write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="receipt"):
        check_reference(tmp_path, meta, json.loads(raw))


def test_equal_case_summary_skips_empty_evidence_only():
    rows = pd.DataFrame(dict(design="geographic", model="predictor", eruption=["a", "a", "a", "b"],
                             **{key: [1., 3., np.nan, 6.] for key in METRICS}))
    assert (summary(rows) == 4.).all().all()


def test_missing_thickness_is_not_an_upwind_label(monkeypatch):
    from src.empirical_isopach.models import review

    # The same lack of fitted thickness may hide a visit or a coastline.
    inventory = {"sites": [{"latitude": .13, "longitude": 0, "reading": "inspected_no_bed"}]}
    monkeypatch.setattr(review, "load_inventory", lambda path: (inventory, None))
    monkeypatch.setattr(review.shorelines, "local_mask",
                        lambda x, y, *args, **kwargs: y[:, None] > np.abs(x))
    local = mixed().subset([0, 1, 2, 4])  # one station at the vent has no bearing
    detail = review.survey_context({"path": None}, local, (0., 0.), 1.)
    north, west = detail["sectors"][16], detail["sectors"][22]
    assert north["fitted"] == west["fitted"] == {}
    assert north["land_fraction"] == 1 and west["land_fraction"] == 0
    assert north["archive"] == {"inspected_no_bed": 1} and west["archive"] == {}
    assert sum(sum(cell["fitted"].values()) for cell in detail["sectors"]) == 3


def check_paired_snapshot(table, surveys, folds, families):
    keys = ["eruption", "design", "fold"]
    assert table.eruption.nunique() == surveys and not table.duplicated([*keys, "model"]).any()
    assert set(table.model) == families
    groups = table.groupby(keys)
    assert len(groups) == folds and (groups.size() == len(families)).all()
    kinds = ["measured", "minimum", "upper", "interval"]
    identity = ["training", "withheld", "input_sha256", "split_sha256", *kinds]
    assert (groups[identity].nunique() == 1).all().all()
    assert (table[kinds].sum(axis=1) == table.withheld).all()
    for key in METRICS:
        kind = "measured" if key.startswith("coverage") else key.removesuffix("_nll")
        assert (table[key].isna() == (table[kind] == 0)).all()
    assert np.isfinite(table[METRICS].fillna(0)).all().all()


def test_paired_benchmark_snapshot():
    # The 37-case development snapshot remains tied to its original input editions.
    table = pd.read_csv("comparisons/model-holdouts.csv")
    check_paired_snapshot(table, 37, 312, {"wrapped-angular-covariance", "advective-settling", "sparse-flank"})
    assert (table.groupby("model").withheld.sum() == 10202).all()
    primary = summary(table).loc["geographic"]
    assert primary.loc["wrapped-angular-covariance", "measured_nll"] == pytest.approx(1.36861, abs=1.e-5)
    assert primary.loc["advective-settling", "measured_nll"] == pytest.approx(1.99928, abs=1.e-5)
    assert primary.loc["sparse-flank", "measured_nll"] == pytest.approx(1.369112, abs=1.e-6)
    flank = table[table.model == "sparse-flank"]
    assert flank.checks.all()
    # The outer quarter at Tajogaite is withheld with full bearing coverage.
    # Sparse flank must delegate to the unchanged wrapped fit on that design.
    distal = table[(table.eruption == "tajogaite-2021") & (table.design == "distal")].set_index("model")
    pd.testing.assert_series_equal(distal.loc["sparse-flank", METRICS],
                                   distal.loc["wrapped-angular-covariance", METRICS],
                                   check_names=False, check_exact=True)


def test_angular_reach_snapshot():
    # Frozen at 38 editions, with St Vincent and the expanded Tambora table.
    table = pd.read_csv("comparisons/angular-reach.csv")
    parent = "wrapped-angular-covariance"
    check_paired_snapshot(table, 38, 320, {parent, "angular-reach"})
    assert table.checks.all()
    assert (table.groupby("model").withheld.sum() == 10461).all()
    result = summary(table).measured_nll.unstack()
    for name, expected in [(parent, [1.357208, 1.826885, 1.782532]),
                           ("angular-reach", [1.362468, 1.876746, 1.752136])]:
        np.testing.assert_allclose(result.loc[["geographic", "quadrants", "distal"], name], expected,
                                   rtol=0., atol=1.e-6)
    palm = table[table.eruption == "tajogaite-2021"].set_index(["model", "design", "fold"])
    pd.testing.assert_frame_equal(palm.loc[parent], palm.loc["angular-reach"], check_exact=True)
    # The apparent distal gain reverses without El Reventador.
    distal = summary(table[table.eruption != "reventador-2002"]).loc["distal", "measured_nll"]
    assert distal[parent] < distal["angular-reach"]


def test_log_radius_snapshot_against_frozen_wrapped():
    ref = pd.read_csv("comparisons/angular-reach.csv")
    parent = "wrapped-angular-covariance"
    table = pd.concat([ref[ref.model == parent], pd.read_csv("comparisons/log-radius-gp.csv")])
    check_paired_snapshot(table, 38, 320, {parent, "log-radius-gp"})
    assert table.checks.all()
    result = summary(table).xs("log-radius-gp", level="model")
    np.testing.assert_allclose(result.loc[["geographic", "quadrants", "distal"], "measured_nll"],
                               [1.300418, 1.679591, 1.597576], rtol=0., atol=1.e-6)
    # The improvement in aggregate loss coexists with poor distal coverage.
    assert result.loc["distal", "coverage95"] == pytest.approx(.849591, abs=1.e-6)
