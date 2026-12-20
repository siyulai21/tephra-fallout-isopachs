"""Independent checks on the Gaussian footprints and the training-only gap prior."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad, quad_vec

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import overlap, registry


def _positions(radius, angle, domain):
    return np.column_stack((radius*np.sin(angle)*domain.axis_scale,
                            radius*np.cos(angle)/domain.axis_scale))


def test_overlaps_are_inner_products_of_normalized_gaussian_windows():
    domain = EarthDomain.wgs84(-45.)
    geometry = overlap.OverlapGeometry(1., np.zeros(2))
    x = _positions(np.array([0., 2., 7., 11.]), np.arange(4), domain)
    a = geometry(x[:2], domain, 2., .4)
    b = geometry(x[2:], domain, 2., .4)

    def window(u, centre, width):
        return np.exp(-.5*((u-centre)/width)**2) / np.sqrt(width*np.sqrt(np.pi))

    # Factor the three-dimensional white-noise integral by Cartesian coordinate.
    actual = np.ones((2, 2))
    for i, j in np.ndindex(2, 2):
        for p, q in zip(a.centre[i], b.centre[j], strict=True):
            actual[i, j] *= quad(lambda u: window(u, p, a.width[i])*window(u, q, b.width[j]),
                                 -np.inf, np.inf, epsabs=1.e-12)[0]
    np.testing.assert_allclose(a.overlap(b), actual, atol=1.e-10, rtol=1.e-10)
    np.testing.assert_allclose(a.covariance(b), b.covariance(a).T)


@pytest.mark.parametrize("width", overlap.WIDTHS)
def test_chord_poles_and_covariance(width):
    earth = EarthDomain.wgs84(78.)
    geometry = overlap.OverlapGeometry(4., np.array([.3, -.5]))
    r, az = np.meshgrid([0., .01, 4., 45., 1600., earth.rho_max], np.arange(12)*np.pi/6)
    x = _positions(r.ravel(), az.ravel(), earth)
    z = geometry(x, earth, 2., width)
    gram = z.covariance(z)
    np.testing.assert_allclose(np.diag(gram), z.variance())
    assert np.linalg.eigvalsh(gram).min() > -1.e-10
    assert np.all(np.diff(z.width[:6]) > 0)
    for i in (0, 5):
        np.testing.assert_allclose(gram[i::6], np.tile(gram[i], (12, 1)), atol=1.e-11)
        np.testing.assert_allclose(z.mean[i::6], z.mean[i])
    # Orthogonal approach derivatives agree with the diagonal derivative at the vent.
    u = _positions(1.e-5, np.array([0., np.pi/4, np.pi/2]), earth)
    delta = geometry(u, earth, 2., width).covariance(z) - gram[0]
    np.testing.assert_allclose(delta[1], (delta[0]+delta[2])/np.sqrt(2.), atol=1.e-10, rtol=0.)


def test_uncovered_bearings_cross_north_without_counting_repeats():
    # The missing arcs are [110, 135] and [225, 375] degrees.
    angles = np.deg2rad([60., 65., 180., 65.])
    target = sum(quad_vec(lambda a: np.array([np.sin(a), np.cos(a)])/2,
                          *np.deg2rad(limits))[0] for limits in [(110, 135), (225, 375)])
    np.testing.assert_allclose(overlap._uncovered_moment(angles), target, atol=1.e-14)
    np.testing.assert_allclose(overlap._uncovered_moment(angles[:3]+2*np.pi), target, atol=1.e-14)
    np.testing.assert_array_equal(overlap._uncovered_moment([]), np.zeros(2))
    np.testing.assert_allclose(overlap._uncovered_moment(np.array([0., np.pi])), 0., atol=1.e-15)


def test_gap_tilt_uses_training_angles_and_changes_only_the_mean():
    domain = EarthDomain.wgs84(32.)
    theta = np.arange(12)*np.pi/6
    xy = _positions(np.arange(1., 13.), theta, domain)
    data = Observations(xy, 4+np.sin(theta), np.zeros(12, bool), np.zeros(12), np.arange(12))
    full = overlap.fit(data, 32.)
    neutral = overlap.fit(data, 32., gap_prior=False)
    np.testing.assert_array_equal(full.weights, neutral.weights)
    np.testing.assert_array_equal(full.distribution(xy).means, neutral.distribution(xy).means)
    # Retain the northern ray and its two neighbours. South is now uncovered.
    partial = data.subset([11, 0, 1])
    fit = overlap.fit(partial, 32.)
    geom = fit.feature_map
    assert geom.core == pytest.approx(1.)
    assert geom.gap[1] < 0
    query = _positions(20., np.array([0., np.pi]), domain)
    a = geom(query, domain, 2., .7)
    b = replace(geom, gap=np.zeros(2))(query, domain, 2., .7)
    np.testing.assert_array_equal(a.covariance(a), b.covariance(b))
    assert a.mean[0] > b.mean[0] and a.mean[1] < b.mean[1]
    assert a.mean.sum() == pytest.approx(b.mean.sum())


def test_isolated_flank_bed_can_reverse_the_prior():
    # Keep the other 15 measurements and all bearings fixed. A thick observation
    # on the sparse side must remain free to put that site inside the 4 cm line.
    earth = EarthDomain.wgs84(0.)
    theta = np.deg2rad(np.repeat(np.arange(30., 151., 30.), 3))
    east = _positions(np.tile([5., 20., 80.], 5), theta, earth)
    west = _positions(20., np.array([1.5*np.pi]), earth)
    xy = np.vstack((east, west))
    values = np.r_[np.tile([64., 8., .5], 5), .5]
    data = Observations(xy, np.log(values), np.zeros(16, bool), np.zeros(16), np.arange(16))
    thin = overlap.fit(data, 0.)
    values[-1] = 32.
    thick = overlap.fit(replace(data, log_value=np.log(values)), 0.)
    assert thin.feature_map.gap[0] < 0
    np.testing.assert_array_equal(thin.feature_map.gap, thick.feature_map.gap)
    assert thin.distribution(west).quantiles([.5]).item() < np.log(4.)
    assert thick.distribution(west).quantiles([.5]).item() > np.log(4.)


def test_rotation_with_tied_points_limits_and_ranges():
    earth = EarthDomain.wgs84(63.)
    r = np.array([4., 4., 9., 14., 40.])
    theta = np.deg2rad([355., 355., 2., 20., 76.])
    data = Observations(_positions(r, theta, earth), np.log([90., 105., 65., 4., 1.]),
                        [0, 0, 0, 1, 1], [.1, .2, 0., .05, .12], np.arange(5),
                        lower_censored=[0, 0, 0, 0, 1], reported_minimum=[0, 1, 0, 0, 0],
                        interval_log_upper=[np.nan]*4 + [np.log(2.)])
    model = registry()[overlap.FAMILY]
    fit = model.fit(data, 63.)
    assert model.check(fit)
    other = replace(data, xy=_positions(r, theta+1.4, earth), reported_minimum=None)
    turned = model.fit(other.subset([4, 1, 3, 0, 2]), 63.)
    levels = [.1, .5, .9]
    post = fit.distribution(data.xy, True, data.log_sd)
    q = turned.distribution(other.xy, True, other.log_sd).quantiles(levels)
    np.testing.assert_allclose(post.quantiles(levels), q, atol=1.e-9, rtol=0.)
    assert np.isfinite(post.score(data.reported_bounds())).all()
    with pytest.raises(ValueError, match="minimum"):
        model.fit(data.reported_bounds(), 63.)
    with pytest.raises(ValueError, match="training"):
        model.fit(data.subset([]), 63.)
