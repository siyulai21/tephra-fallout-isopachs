"""Manufactured Gaussian shifts, mixed bounds and direct density checks."""

from math import exp, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from benchmarks.wrapped_angular import calibration_component_gaussian as gaussian


def model(shift, *, coincident=True, strong=False, zero=False):
    matrix = np.array([[4., .2], [4., 1.2], [4., -.7], [4., .8], [4., -.02]])
    noise = .15
    prior = np.log([.36, .64])
    k = matrix@matrix.T+np.diag(noise+np.array([0., .09, 0., .04, .06]))
    probes = matrix[[1, 2]].copy()
    if not coincident:
        probes[0, 1] = -.1
    cross, margin = matrix@probes.T, np.sum(probes**2, axis=1)+noise
    z = np.zeros(3) if zero else np.array([0., 1., 0.])
    if strong:
        # Change of a point predicts a nearly parallel bounded reading.
        k[1, 1] -= .08
        k[4, 4] -= .14
    values = np.array([.8, .5, -.1])
    p = np.array([[.1, 0., .2], [-.3, .2, -.4]])
    e = np.array([[-.8, .3], [.6, -.1]])
    x = np.array([[2., 1.], [.4, -.3]])
    args = (values, z, p, e, x, k, cross, margin, prior)
    law = gaussian.condition(*args, shift)
    lo, hi = np.array([-.6, -np.inf]), np.array([.9, .4])
    return law, args, lo, hi


def test_density_ratio_and_probe_location():
    origin = gaussian.node(32)
    for zero in (True, False):
        for strong in (True, False):
            base, args, lo, hi = model(origin, zero=zero, strong=strong)
            values, z, p, e, x, k, cross, margin, prior = args
            proposal = gaussian.prepare(base, lo, hi, np.array([4, 9]), True)
            assert (proposal.x == 0.) == zero
            rng = np.random.default_rng(411)
            innovations = rng.normal(size=(128, 2))
            ids = rng.integers(0, 2, 128)
            samples = proposal.event.event[ids]+innovations@proposal.event.factor.T
            completed = samples[:, np.argsort(proposal.order)]
            for i in (0, 1, 17, 32, 47, 64):
                t = gaussian.node(i)
                direct = gaussian.condition(*args, t)
                predicted, changes, error = proposal.completed(ids, t, innovations)
                row = np.column_stack((np.tile(values+t*z, (len(ids), 1)), completed))
                reference = x[ids]+(row-np.column_stack((p, e))[ids])@np.linalg.solve(k, cross)
                np.testing.assert_allclose(predicted, reference, rtol=0., atol=1.e-11)
                np.testing.assert_allclose(base.likelihood(t), direct.point, rtol=0., atol=1.e-11)
                c0 = completed-direct.event[ids]
                expected = -.5*np.sum(c0*np.linalg.solve(direct.covariance, c0.T).T, axis=1)
                expected -= .5*np.linalg.slogdet(direct.covariance)[1]
                expected += np.log(np.diag(proposal.event.factor)).sum()+.5*np.sum(innovations**2, axis=1)
                assert np.all(changes <= 0.) and error < 1.e-11
                np.testing.assert_allclose(changes+proposal.bound(t), expected, rtol=0., atol=1.e-10)
            direct = gaussian.prepare(base, lo, hi, np.array([4, 9]), False)
            if not zero:
                with pytest.raises(ValueError):
                    direct.bound(0.)


def test_linear_shift_direction_and_augmented_precision():
    law, args, lo, hi = model(0.)
    values, z, p, e, x, k, cross, margin, prior = args
    selected = np.r_[z, 0., 0.]
    ctrl = gaussian.check_curvature(k, cross, margin, selected, .15)
    expected = []
    for j in range(2):
        cov = np.block([[k, cross[:, j, None]], [cross[None, :, j], np.array([[margin[j]]])]])
        c = np.r_[selected, 0.]
        expected.append(c@np.linalg.solve(cov, c))
    assert abs(max(expected)-ctrl["largest_curvature"]) < 1.e-11
    np.testing.assert_allclose(law.direction, k[3:, :3]@np.linalg.solve(k[:3, :3], z), atol=1.e-12)
    np.testing.assert_allclose(law.variance, margin-(cross*np.linalg.solve(k, cross)).sum(axis=0), atol=1.e-12)
    with pytest.raises(ValueError):
        gaussian.check_curvature(k, cross, margin-1., selected, .15)


def test_strong_location_response_and_zero_change_limit():
    # One exact point and one bounded reading share a strong latent component.
    k = np.array([[20., 20.], [20., 20.08]])
    data = (np.array([0.]), np.array([1.]), np.zeros((1, 1)), np.zeros((1, 1)),
            np.zeros((1, 1)), k, np.array([[1.], [1.]]), np.array([2.]), np.array([0.]))
    law = gaussian.condition(*data, gaussian.node(32))
    proposal = gaussian.prepare(law, np.array([-np.inf]), np.array([2.]), np.array([1]), True)
    assert proposal.x > 5 and proposal.norm > 3
    for i in (0, 32, 64):
        t = gaussian.node(i)
        ref = gaussian.condition(*data, t)
        exact = ndtr((2.-ref.event[0, 0])/sqrt(ref.covariance[0, 0]))
        wide = proposal.event.factor[0, 0]
        end = (2.-proposal.event.event[0, 0])/wide

        def density(u):
            _, adjustment, _ = proposal.completed(np.array([0]), t, np.array([[u]]))
            return exp(proposal.bound(t)+adjustment[0]-.5*u*u)/sqrt(2*pi)

        integral, err = quad(density, -11., end, epsabs=1.e-12, epsrel=1.e-12)
        assert err < 1.e-10 and abs(integral-exact) < 1.e-10


def test_joint_completion_identity_and_uniform_checks():
    law, args, lo, hi = model(gaussian.node(32))
    labels = np.repeat([0, 1], 100)
    uniforms = np.random.default_rng(47).uniform(size=(len(labels), 2))
    broad = gaussian.prepare(law, lo, hi, np.array([4, 9]), True)
    for i in (0, 32, 64):
        u = gaussian.node(i)
        sums, estimates, errors = broad.draw(u, labels, uniforms, np.array([-.2, .3]))
        assert np.isfinite(sums).all() and sums.max() <= 0.
        assert estimates.shape == (200, 2) and errors.max() < 1.e-10
    uniforms[0, 0] = 1.
    with pytest.raises(ValueError):
        broad.draw(u, labels, uniforms, np.zeros(2))
