"""Independent one-location Gaussian and event-integral controls for the K14 experiment."""

from math import asin, exp, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr, roots_legendre

from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import geometry as geo
from benchmarks.wrapped_angular import calibration_kostenki_unscreened_gaussian as g
from benchmarks.wrapped_angular.calibration_marginal_gaussian import completion
from benchmarks.wrapped_angular.calibration_tilt import SLACK


def sample(n, interval=False):
    flags = np.zeros(n, bool)
    flags[2:] = True
    two = flags.copy()
    if not interval:
        two[2:] = False
    two[3:] = False
    means = np.zeros(n)
    errors = np.array([.15, .3, .25, .35])[:n]
    if interval:
        means[:3] = (.4, -.25, -.3)
    return Observations(np.zeros((n, 2)), means, flags, errors, np.arange(n),
                        lower_censored=two, interval_log_upper=np.where(two, .475, np.nan))


def repeated(data, fraction):
    n = len(data.xy)
    return g.group(data, np.zeros((1, n)), np.zeros(1), np.tile([4., .5], (n, 1)),
                   np.array([4., .5]), np.ones((n+1, n+1)), .7, fraction, np.zeros(1), .2)


def solution(data, fraction):
    prior = 16.25+fraction*.7**2
    var = (1.-fraction)*.7**2+data.log_sd**2+1.e-9
    conditional = 1./(1./prior+1./var[0]+1./var[1])
    centre = conditional*(data.log_value[:2]/var[:2]).sum()
    return centre, conditional, var


@pytest.mark.parametrize("fraction", [0., .5])
def test_repeated_position_shares_regional_and_local_but_no_sensor_noise(fraction):
    data = sample(2)
    group = repeated(data, fraction)
    mean, variance, _ = solution(data, fraction)
    assert group.panel is None
    assert abs(variance-group.law.variance[0]) < 1.e-13
    assert abs(mean-group.law.mean[0, 0]) < 1.e-13
    with pytest.raises(ValueError, match="proposal"):
        _ = group.log_weight


def integrate(group, n):
    # Transform a smooth cosine grid in the conditional truncated reading.
    x, w = roots_legendre(n)
    angle = .5*pi*(x+1.)
    v = .5*(1.-np.cos(angle))
    law, panel = group.law, group.panel
    m, logs, error, violation = completion(law, panel, np.zeros(n, int), v[:, None])
    np.testing.assert_allclose(logs, -SLACK, rtol=0., atol=1.e-14)
    assert error <= 1.e-12 and violation <= 1.e-12
    return (.25*pi*w*np.sin(angle))@ndtr(m[:, 0]/sqrt(law.variance[0]))


def test_analytic_orthant_after_conditioning():
    data = sample(3)
    model = repeated(data, .5)
    _, v, var = solution(data, .5)
    # P(C > 0 | Y <= 0): centred bivariate normal after exact zero readings.
    expected = .5-asin(sqrt(v/(v+var[2])))/pi
    assert abs(integrate(model, 64)-expected) < 1.e-10
    assert abs(exp(model.log_weight[0]-model.law.point[0]-SLACK)-.5) < 1.e-12


def test_finite_interval_by_integrating_over_the_common_field_directly():
    data = sample(3, True)
    model = repeated(data, .5)
    m, v, var = solution(data, .5)
    sd = sqrt(var[2])

    def density(c):
        return exp(-.5*(c-m)**2/v)/sqrt(2.*pi*v)*(ndtr((.475-c)/sd)-ndtr((-.3-c)/sd))

    mass = quad(density, -np.inf, np.inf, epsabs=1.e-12, epsrel=1.e-12)[0]
    joint = quad(density, 0., np.inf, epsabs=1.e-12, epsrel=1.e-12)[0]
    assert abs(integrate(model, 48)-joint/mass) < 1.e-11
    assert abs(exp(model.log_weight[0]-model.law.point[0]-SLACK)-mass) < 1.e-12


def test_dependent_upper_and_interval_with_shifted_proposal():
    data = sample(4, True)
    model = repeated(data, .5)
    assert model.panel.r[1, 0] > 0.
    rng = np.random.default_rng(128)
    m, logs, err, outside = completion(model.law, model.panel, np.zeros(256, int), rng.random((256, 2)))
    assert np.all(logs <= 0.) and err < 1.e-12 and outside < 1.e-12
    assert np.ptp(m) > 0.
    assert sum(model.checks[name] for name in ("sequential", "zero", "untilted")) == 1


def test_intercept_and_full_transport_prior():
    continuation = geo.Continuation("crosswind-polar", 2., tuple(np.linspace(.02, .99, 16)))
    p = np.exp(g.shapes(continuation)).reshape(3, 294)
    np.testing.assert_allclose(p.sum(axis=0), np.exp(geo.LOGPRIOR), atol=1.e-15, rtol=0.)
    np.testing.assert_array_equal(p[1], p[2])
    with pytest.raises(ValueError):
        g.shapes(geo.Continuation("crosswind-polar", 1., (0.,)*16))
