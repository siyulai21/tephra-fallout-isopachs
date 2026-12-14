"""Check tilted integration independently of high-dimensional survey outcomes."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import qmc

from benchmarks.wrapped_angular.calibration_envelopes import TRIALS, loss_estimates, prefix
from benchmarks.wrapped_angular.calibration_tilt import (
    SLACK, anchor, log_mass_mean, proposal, simulate, tangent, truncated_draw,
)


def test_mass_mean_and_inverse_cdf_in_both_tails():
    a = np.array([-np.inf, 41., -43., -.35, .8])
    b = np.array([-45., 41.3, -42.8, .7, 3.2])
    mass, mean = log_mass_mean(a, b)
    assert (a < mean).all() and (mean < b).all()
    delta = 1.e-5
    gradient = (log_mass_mean(a-delta, b-delta)[0] - log_mass_mean(a+delta, b+delta)[0]) / (2.*delta)
    np.testing.assert_allclose(gradient, mean, atol=2.e-7, rtol=1.e-8)
    u = np.array([.2, .3, .8, .9, .63])
    z = truncated_draw(a, b, u)
    assert (a < z).all() and (z < b).all()
    part = np.exp(log_mass_mean(a, z)[0]-mass)
    np.testing.assert_allclose(part, np.where(a > 0., 1.-u, u), atol=1.e-9, rtol=1.e-10)


def test_backward_recursion_and_global_supporting_plane():
    rng = np.random.default_rng(61837)
    r = np.tril(rng.normal(0., .8, (7, 7)), -1)
    b = rng.normal(size=(100, 7))
    a = b - rng.uniform(.02, 1., size=b.shape)
    a[:, 2::3] = -np.inf
    x = anchor(a, b, r)
    eta, ceiling = tangent(a, b, r, x)
    shift = x @ r.T + eta
    mass, mean = log_mass_mean(a-shift, b-shift)
    np.testing.assert_allclose(eta, mean @ r, atol=2.e-10)
    np.testing.assert_allclose(ceiling, mass.sum(axis=1) + ((.5*eta-x)*eta).sum(axis=1))
    for _ in range(5):
        z = rng.standard_normal(b.shape)
        shift = z @ r.T + eta
        m = log_mass_mean(a-shift, b-shift)[0]
        values = m.sum(axis=1) + ((.5*eta-z)*eta).sum(axis=1)
        assert (values <= ceiling + 1.e-10).all()


@pytest.mark.parametrize("rho", [-.9, -.2, .55, .95])
def test_bounded_weights_recover_known_pair_probabilities(rho):
    scale = np.sqrt(1.-rho*rho)
    r = np.array([[0., 0.], [rho/scale, 0.]])
    lo, hi = np.array([[-np.inf, -np.inf], [.5, -np.inf]]), np.array([[0., 0.], [1.2, -.3/scale]])
    proposal_set = proposal(lo, hi, r)
    u = qmc.Sobol(2, seed=9983, scramble=True).random_base2(14)
    targets = [.25 + np.arcsin(rho)/(2*np.pi),
               quad(lambda z: np.exp(-.5*z*z)*ndtr((-.3-rho*z)/scale)/np.sqrt(2.*np.pi), .5, 1.2)[0]]
    for index, target in enumerate(targets):
        ratios = simulate(proposal_set, np.full(len(u), index), u)
        assert ratios.max() < 0.
        assert np.exp(ratios + proposal_set.log_upper[index]).mean() == pytest.approx(target, abs=1.e-5)


def test_independence_and_stratum_normalization():
    a = np.full((1, 5), -np.inf)
    b = np.linspace(-4., 4., 5)[None, :]
    exact = np.log(ndtr(b)).sum()
    p = proposal(a, b, np.zeros((5, 5)))
    assert p.log_upper[0] == pytest.approx(exact+SLACK)
    logx = np.full((2, TRIALS), -SLACK)
    ratio = loss_estimates(np.array([.99, .01]), logx)
    assert ratio["lower_loss"] < .01 < ratio["upper_loss"]
    assert ratio["nominal"] == ratio["numerical"] == "above"
    needed = prefix(np.full(100, .01), ratio["mass_lower"])
    assert needed["envelope_selected"] == 100 and needed["outside_fraction"] == 0.
