"""Known answers for the mixed-resolution projection, without field data."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm

from benchmarks.phase_projection import predict, processes, softplus_moments


def test_hermite_against_direct_bivariate_rule():
    m = np.array([-1.7, .6])
    sd = np.array([.83, 1.72])
    xx, w = np.polynomial.hermite.hermgauss(110)
    xx *= np.sqrt(2.)
    w /= np.sqrt(np.pi)
    for rho in [-.92, 0., .45, .99]:
        a, b, g = softplus_moments(m, np.outer(sd, sd)*[[1., rho], [rho, 1.]], 80, 40)
        z1 = m[0]+sd[0]*xx[:, None]
        z2 = m[1]+sd[1]*(rho*xx[:, None]+np.sqrt(1-rho**2)*xx)
        raw = w @ (np.logaddexp(0., z1)*np.logaddexp(0., z2)) @ w
        reconstructed = a.prod()+b.prod()*sd.prod()*rho+g[0, 1]
        assert abs(raw-reconstructed) < 1.e-8
        assert np.linalg.eigvalsh(g).min() >= -1.e-12


def test_all_totals_identical_and_order_invariant():
    xy = np.array([[0., 2.], [4., 6.], [-1., 8.], [0., 4.]])
    missing = np.full(4, np.nan)
    t = np.array([8., np.nan, 1., np.nan])
    a = predict(xy, missing, missing, t, law="joint")
    b = predict(xy[::-1], missing, missing, t[::-1], law="fractions")
    np.testing.assert_allclose(a.log_sum, b.log_sum[::-1], atol=1.e-11)
    np.testing.assert_allclose(a.log_ratio, b.log_ratio[::-1], atol=1.e-11)
    np.testing.assert_allclose(a.log_ratio, processes(xy, 3., -1.)[2][a.index], atol=1.e-12)
    with pytest.raises(ValueError, match="alongside"):
        predict(xy, t, missing, t, law="joint")
    with pytest.raises(ValueError, match="positive"):
        predict(xy, missing, missing, t*0., law="joint")


def test_observed_pair_recovers_exact_joint_conditional_mean():
    xy = np.array([[2., 1.], [1.5, -.7]])
    n = np.nan
    out = predict(xy, [10., n], [1., n], [n, n], law="joint")
    mu, k, m, ell = processes(xy, 3., -1.)
    # Independently integrate the observed and conditional log-sums.
    def expectation(f, mean, var):
        return quad(lambda t: norm.pdf(t)*f(mean+t*np.sqrt(var)), -12., 12., epsabs=1.e-12)[0]

    def soft(z):
        return np.logaddexp(z, 0.)

    a = [expectation(soft, v, s) for v, s in zip(m, ell.diagonal())]
    b = [expectation(expit, v, s) for v, s in zip(m, ell.diagonal())]
    x = a[0] + b[0]*(np.log(10.)-m[0])
    mz = m[1] + (np.log(10.)-m[0])*ell[1, 0]/ell[0, 0]
    var = ell[1, 1]-ell[1, 0]**2/ell[0, 0]
    y = mu[1] + (x-mu[0])*k[0, 1]/k[0, 0] + expectation(soft, mz, var)-a[1]-b[1]*(mz-m[1])
    np.testing.assert_allclose(out.log_ratio, mz, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(out.log_sum, y, atol=1.e-10, rtol=0.)


def test_fraction_split_does_not_change_total_and_mixed_changes_can_matter():
    xy = np.array([[1., 0.], [2., 0.], [3., 0.], [4., 0.]])
    n = np.nan
    empty = [n]*4
    pairs = predict(xy, [1., 3., n, n], [8., 1., n, n], [n, n, 4., n], law="fractions")
    sums = predict(xy, empty, empty, [9., 4., 4., n], law="fractions")
    np.testing.assert_allclose(pairs.log_sum, sums.log_sum, atol=1.e-12, rtol=0.)
    for law in ("joint", "fractions"):
        one = predict(xy, [1., n, n, n], empty, [n, 4., 4., n], law=law)
        two = predict(xy, empty, [1., n, n, n], [n, 4., 4., n], law=law)
        assert abs(one.log_sum[0]-two.log_sum[0]) > 1.e-5
        assert one.log_ratio[0] < two.log_ratio[0]


def test_phase_first_against_one_observation_integral():
    # Log U1 is affine in X and Z. Work in the bivariate law of log U1
    # and the target ratio, then average the nonlinear part of the sum.
    xy = np.array([[2.1, -1.], [3., .8]])
    mu, k, m, ell = processes(xy, 3., -1.)
    n = np.nan
    for depth in [.02, 40.]:
        def avg(f, mean, var):
            return quad(lambda t: norm.pdf(t)*f(mean+t*np.sqrt(var)), -12., 12.)[0]

        def soft(z):
            return np.logaddexp(z, 0.)

        a = [avg(soft, v, s) for v, s in zip(m, ell.diagonal())]
        b = [avg(expit, v, s) for v, s in zip(m, ell.diagonal())]
        variance = k[0, 0]+(1-b[0])**2*ell[0, 0]
        alpha = (np.log(depth)-mu[0]+a[0]-m[0])/variance
        cov = ell[0, 1]*(1-b[0])
        z = m[1]+cov*alpha
        y = mu[1]+k[0, 1]*alpha+avg(soft, z, ell[1, 1]-cov**2/variance)-a[1]-b[1]*(z-m[1])
        args = xy, [depth, n], [n, n], [n, n]
        out = predict(*args, law="joint", phase_first=True)
        np.testing.assert_allclose([out.log_sum[0], out.log_ratio[0]], [y, z], atol=1.e-9, rtol=0.)
        assert abs(predict(*args, law="joint").log_sum[0]-y) > 1.e-3


def test_full_gaussian_update_matches_separate_pair_conditioning():
    xy = np.array([[1., -2.], [2., 0.], [-3., 2.], [0., 0.], [1., 2.]])
    n = np.nan
    for value in [n, 4.]:
        args = (xy, [1., 3., n, n, n], [8., .5, n, n, n], [n, n, value, n, n])
        a = predict(*args, law="joint", phase_first=True)
        b = predict(*args, law="joint")
        np.testing.assert_array_equal(a.index, b.index)
        np.testing.assert_allclose([a.log_sum, a.log_ratio], [b.log_sum, b.log_ratio], atol=1.e-11, rtol=0.)
