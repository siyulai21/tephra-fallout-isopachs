"""Geometry, directional coverage and inference checks for directional thinning."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models import directional as dt, registry


def _xy(r, angle, domain):
    return np.column_stack((r*np.sin(angle)*domain.axis_scale, r*np.cos(angle)/domain.axis_scale))


def _mixed():
    return Observations([[0, 0], [5, 4], [5, 4], [2, 11], [18, 8], [38, 4]], np.log([91, 42, 38, 8, 3, 1]),
                        [0, 0, 0, 1, 1, 0], [0., .1, .3, 0., .1, .2], np.arange(6),
                        lower_censored=[0, 0, 0, 0, 1, 0], reported_minimum=[0, 1, 0, 0, 0, 0],
                        interval_log_upper=[np.nan]*4 + [np.log(5), np.nan])


def test_gap_convolution_matches_direct_integration_and_seam():
    # Two uncovered arcs, one straddling north, with repeated and nearby rays.
    bearings = np.deg2rad([72., 72., 72.000001, 210., 272.])
    theta = np.linspace(-np.pi, np.pi, 81)
    basis = dt._basis(theta)
    np.testing.assert_allclose(basis @ basis.T, np.cos((theta[:, None]-theta)/2)**12, atol=2.e-14)
    adjusted = basis @ dt._gap_coefficients(bearings)
    denominator = quad(lambda t: np.cos(t/2)**12, 0, 2*np.pi)[0]
    exact = [sum(quad(lambda x: np.cos((x-t)/2)**12, *np.deg2rad(arc))[0]
                 for arc in [(117.000001, 165.), (317., 387.)])/denominator for t in theta]
    np.testing.assert_allclose(adjusted, exact, atol=2.e-14)
    np.testing.assert_allclose(basis @ dt._gap_coefficients(bearings+2*np.pi), adjusted, atol=2.e-14)
    np.testing.assert_array_equal(dt._gap_coefficients([]), np.zeros(dt.BASIS_SIZE))
    np.testing.assert_array_equal(dt._gap_coefficients(np.arange(4)*np.pi/2), np.zeros(dt.BASIS_SIZE))


def test_warp_increases_to_one_common_antipode_and_keeps_kernel_psd():
    domain = EarthDomain.wgs84(57.)
    adjust = np.log(3.)*dt._gap_coefficients(np.deg2rad([10., 20., 60.]))
    geometry = dt.DirectionalGeometry(2., adjust)
    r, angle = np.meshgrid(np.linspace(0., domain.rho_max, 101), np.arange(8)*np.pi/4)
    xy = _xy(r.ravel(), angle.ravel(), domain)
    features = geometry(xy, domain, 8., (.8, .45))
    q = features.spatial[:, 0].reshape(r.shape)*1.5*.8
    radius = np.hypot(8., 2.)*np.sqrt(np.expm1(2*q))
    assert (np.diff(radius, axis=1) > 0).all()
    np.testing.assert_allclose(radius[:, 0], 0.)
    np.testing.assert_allclose(radius[:, -1], domain.rho_max)
    assert radius[5, 1] > 2*radius[1, 1]
    subset = geometry(xy.reshape(8, 101, 2)[:, ::25].reshape(-1, 2), domain, 8., (.8, .45))
    matrix = subset.covariance(subset)
    np.testing.assert_allclose(np.diag(matrix), subset.variance())
    assert np.linalg.eigvalsh(matrix).min() > -1.e-10
    for pole in (0, 4):
        np.testing.assert_allclose(matrix[pole::5], np.tile(matrix[pole], (8, 1)), atol=1.e-11)


def test_training_only_geometry_and_rotation_equivariance_with_bounds():
    data = _mixed()
    model = registry()[dt.FAMILY]
    field = model.fit(data, 64.)
    assert model.check(field) and field.feature_map.core == 0.
    axis = [field.domain.axis_scale, 1/field.domain.axis_scale]

    def rotate(xy):
        return ((xy/axis) @ np.array([[.6, -.8], [.8, .6]]))*axis

    other = replace(data, xy=rotate(data.xy), reported_minimum=None).subset(np.arange(5, -1, -1))
    test = np.array([[0., 0.], [20., 11.], [-8., -4.]])
    np.testing.assert_allclose(dt.fit(other, 64.).distribution(rotate(test)).quantiles([.1, .5, .9]),
                               field.distribution(test).quantiles([.1, .5, .9]), atol=1.e-9)
    observed = field.distribution(data.xy, True, data.log_sd)
    assert np.isfinite(observed.score(data.reported_bounds())).all()
    with pytest.raises(ValueError, match="minimum"):
        dt.fit(data.reported_bounds(), 64.)
    with pytest.raises(ValueError, match="training"):
        dt.fit(data.subset([]), 64.)
    with pytest.raises(ValueError, match="factor"):
        dt.fit(data, 64., gap_factor=.5)


def test_radial_truncation_and_sector_omission_are_different():
    domain = EarthDomain.wgs84(32.)
    theta = np.arange(12)*np.pi/6
    data = Observations(_xy(np.linspace(1., 25., 12), theta, domain), 3+np.sin(theta),
                        np.zeros(12, bool), np.zeros(12), np.arange(12))
    base = dt.fit(data, 32., gap_factor=1.)
    adjusted = dt.fit(data, 32.)
    np.testing.assert_array_equal(base.weights, adjusted.weights)
    np.testing.assert_array_equal(base.distribution(data.xy).means, adjusted.distribution(data.xy).means)
    subset = dt.fit(data.subset(np.arange(6, 12)), 32.)
    assert np.linalg.norm(subset.feature_map.adjustment) > 0
    assert subset.feature_map.core == pytest.approx(1 + 6*24/11)


def test_reventador_near_stationary_event_fit():
    # Roundoff can mask the last Newton improvement on this small training set.
    from src.empirical_isopach.core.audit import audited_data
    from src.empirical_isopach.core.catalog import resolve_dataset
    from src.empirical_isopach.models.wrapped_angular.validation import partitions

    path = resolve_dataset("reventador-2002")
    data, meta = audited_data(path)
    _, train, test = next(row for row in partitions(data, meta, path) if row[0] == 1)
    field = dt.fit(train, meta["vent_lonlat"][1])
    assert dt.check(field)
    assert np.isfinite(field.distribution(test.xy, True, test.log_sd).score(test.reported_bounds())).all()
