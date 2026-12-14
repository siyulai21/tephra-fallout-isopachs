"""Independent small-system controls of paired marginal conditioning and geometry."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular.field import Coefficients, RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import Continuation, basis
from benchmarks.wrapped_angular.calibration_marginal_gaussian import (
    completion, conditional, single_control,
)
from benchmarks.wrapped_angular.calibration_marginal_sites import (
    FIXED, MODEL_DISK, QUANTILES, SHAPE, locations, packet_cdf,
)
from benchmarks.wrapped_angular.calibration_tilt import proposal


def geometry(xy):
    return Observations(np.array(xy), np.ones(6), [False, False, False, False, True, False],
                        np.zeros(6), [91, 44, 8, 20, 14, 31],
                        reported_minimum=[False, False, True, False, False, True])


def test_measured_roles_exclude_bounds_gap_counts_all_positions_once_and_stays_on_disk():
    axis = EarthDomain.wgs84(47.).axis_scale
    data = geometry(np.array([[0., 10.], [0., 10.], [0., 3.], [30., 0.],
                              [0., -9000.], [0., 0.]])*[axis, 1./axis])
    xy, sites = locations(data, 47.)
    assert [sites[i]["row"] for i in range(2)] == [44, 20]
    assert sites[2]["bearing_deg"] is None and sites[2]["nearest_km"] == 0.
    # Distinct nonzero station radii 3, 10, 30, 9000. A duplicate contributes once.
    assert sites[3]["radius_km"] == pytest.approx(20.)
    np.testing.assert_allclose(xy[3], [-20.*axis, 0.], atol=1.e-10)
    assert sites[4]["radius_km"] == pytest.approx((9000.+MODEL_DISK)/2.)
    assert sites[4]["largest_gap_deg"] == pytest.approx(180.)
    assert 9000. < sites[4]["radius_km"] < sites[4]["disk_km"]
    data.xy[:] = MODEL_DISK
    with pytest.raises(ValueError, match="radial"):
        locations(data, 47.)


def test_tied_gaps_start_at_smallest_bearing_and_one_distinct_ray_wraps():
    data = geometry([[0., 2.], [2., 0.], [0., -2.], [-2., 0.], [0., 0.], [0., 2.]])
    data.xy *= [EarthDomain.wgs84(0.).axis_scale, 1./EarthDomain.wgs84(0.).axis_scale]
    _, sites = locations(data, 0.)
    assert sites[3]["bearing_deg"] == pytest.approx(45.)
    data.xy[:] = [0., 1.]
    _, sites = locations(data, 0.)
    assert sites[3]["bearing_deg"] == pytest.approx(180.)
    assert sites[3]["largest_gap_deg"] == pytest.approx(360.)
    assert sites[4]["radius_km"] == pytest.approx(2.*sites[3]["radius_km"])


def test_packet_mixture_with_repeated_labels_zero_weights_and_known_quantiles():
    xy = np.array([[0., 0.], [1., 3.], [4., 5.], [20., 50.], [-120., 80.]])
    context = Continuation("local-direction", 5., (.3,)*16, .1)
    design = (12., 1., 2.)
    length = basis(xy, 1., *design, "wrapped", context).shape[1]
    beta = np.zeros((3, length))
    beta[:, 0] = [-.9, .2, 2.]
    group = Coefficients(design, np.array([2, 0, 1]), np.array([42, 42, 1]), beta, np.eye(length)*.02)
    field = RegionalField(1., np.array([.2, .3, .5]), [group], continuation=context)
    cuts, mass, diag = packet_cdf(field, xy)
    distribution = field.distribution(xy)
    assert cuts.shape == mass.shape == SHAPE and diag["packet_cdf_error"] < 1.e-12
    for i, p in enumerate(QUANTILES):
        np.testing.assert_allclose(cuts[:, len(FIXED)+i], distribution.quantile(p), atol=1.e-8)
    for v, c in zip(cuts.T, mass.T, strict=True):
        np.testing.assert_allclose(distribution.cdf(v), c)
    field.weights = np.array([.5, 0., .5])
    _, _, diag = packet_cdf(field, xy)
    assert diag["packet_zero_weights"] == 1


def test_mixed_innovations_equal_direct_completed_solve_with_archive_and_sensor_noise():
    # The first two co-located rows carry unequal sensor variances.
    data = Observations([[0., 0.], [0., 0.], [1., 2.], [2., 4.], [0., 3.]],
                        [.4, .8, -.1, -.5, 1.], [False, False, False, True, True],
                        [.1, .3, .2, .15, .4], np.arange(5),
                        lower_censored=[False, False, False, False, True],
                        interval_log_upper=[np.nan, np.nan, np.nan, np.nan, 1.5],
                        reported_minimum=[True, False, False, False, False])
    matrix = np.array([[1., .5], [1., .5], [1., .9], [1., -.7], [1., -.3]])
    probe = np.array([[1., .5], [1., -.1]])
    signal = matrix@matrix.T+.04*np.ones((5, 5))
    noise = .3
    k = signal+np.diag(noise**2+data.log_sd**2+1.e-9)
    means = np.array([[.3, .3, .2, .5, -.5], [.1, .1, .3, .6, 1.]])
    raw = np.array([[1., -1.], [2., -3.]])
    law = conditional(data, means, signal, noise, np.log([.3, .7]), matrix, probe, raw)
    c = np.linalg.inv(k)
    var = np.diag(probe@(np.eye(2)-matrix.T@c@matrix)@probe.T)
    np.testing.assert_allclose(law.variance, var, atol=1.e-13)
    r = np.tril(law.factor/law.factor.diagonal()[:, None], -1)
    panel = proposal(*law.limits(), r)
    rows = np.array([0, 0, 1, 1])
    uniforms = np.array([[.01, .7], [.98, .001], [.5, .4], [.9, .75]])
    result, logs, error, violation = completion(law, panel, rows, uniforms)
    assert error <= 1.e-12 and violation <= 1.e-12 and np.all(logs <= 0.)
    for i, j in enumerate(rows):
        # Recover the two innovations by a square solve using the observed latent shift.
        z = np.linalg.solve(law.innovation.T, result[i]-law.mean[j])
        completed = data.log_value.copy()
        completed[np.flatnonzero(data.censored)[law.order]] = law.event[j]+law.factor@z
        assert completed[3] <= -.5 and 1. <= completed[4] <= 1.5
        direct = raw[j]+probe@matrix.T@c@(completed-means[j])
        np.testing.assert_allclose(result[i], direct, atol=2.e-13)


def test_deterministic_one_event_check_recovers_integrated_conditional_normal():
    lo, hi = -.7, .4
    v, mu, slope = .6, -.4, 1.1
    cuts = np.ones(SHAPE)*.2
    group = (np.ones(1), np.array([lo]), np.array([hi]), np.full((1, 5), mu),
             np.full(5, slope), np.full(5, v))
    value = single_control([group], cuts, 48)

    def f(z):
        return np.exp(-.5*z*z)/np.sqrt(2.*np.pi)*ndtr((.2-mu-slope*z)/np.sqrt(v))

    direct = quad(f, lo, hi, epsabs=1.e-13)[0]/(ndtr(hi)-ndtr(lo))
    np.testing.assert_allclose(value, direct, atol=1.e-12, rtol=1.e-12)
