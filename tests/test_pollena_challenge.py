"""A two-observation case where locally accurate integration can miss posterior mass."""

import numpy as np
from scipy.special import expit, log_expit, ndtr, roots_hermitenorm, roots_legendre
from scipy.stats import multivariate_normal

from benchmarks.pollena_challenge import alternative
from benchmarks.pollena_fields import combine, processes, score

LOCATIONS = np.array([[12., 0.], [27., 0.], [29., 0.]])
TRAIN = np.log([3., 100.])
TRUTH = np.log([30., 2.])


def reference(sign, order):
    """Condition exactly on log main at site one and (U,Z) at site two."""
    (mu, k), (m, v) = processes(LOCATIONS, sign)
    slope = 1.-expit(m[0])
    mean = np.array([mu[0]+log_expit(m[0]), mu[1], m[1]])
    covariance = np.array([[k[0, 0]+slope**2*v[0, 0], k[0, 1], slope*v[0, 1]],
                           [k[0, 1], k[1, 1], 0.],
                           [slope*v[0, 1], 0., v[1, 1]]])
    cross = np.array([[k[2, 0], k[2, 1], 0.], [slope*v[2, 0], 0., v[2, 1]]])
    gain = np.linalg.solve(covariance, cross.T).T
    cov = np.diag([k[2, 2], v[2, 2]])-gain@cross.T

    def excess(i, z):
        return np.logaddexp(0., z) - np.logaddexp(0., m[i]) - expit(m[i])*(z-m[i])

    nodes, weights = roots_legendre(8*order)
    z = nodes*15.
    state = np.column_stack([np.full_like(z, TRAIN[0]), TRAIN[1]-excess(1, z), z])
    mass = 15.*weights*multivariate_normal.pdf(state, mean, covariance)
    mean_u, mean_z = (np.array([mu[2], m[2]])+(state-mean)@gain.T).T
    normal, weight = roots_hermitenorm(order)
    delta = normal*np.sqrt(cov[1, 1])
    total = mean_u[:, None] + delta*cov[0, 1]/cov[1, 1] + excess(2, mean_z[:, None]+delta)
    sd = np.sqrt(cov[0, 0]-cov[0, 1]**2/cov[1, 1])
    return [(total.ravel(), sd, np.outer(mass, weight/np.sqrt(2*np.pi)).ravel()),
            (mean_z, np.sqrt(cov[1, 1]), mass)]


def integral(order):
    """Integrate squared tail probabilities separately on either side of each truth."""
    a, b = (reference(sign, order) for sign in (-1, 1))
    results = []
    x, w = roots_legendre(4*order)
    for actual, left, right in zip(TRUTH, a, b, strict=True):
        mass = left[2].sum() + right[2].sum()
        value = 0.
        for direction in (-1, 1):
            cdf = np.zeros(len(x))
            for centres, sd, weights in (left, right):
                use = weights > mass*1e-18
                distance = direction*(centres[use]-actual) - 10.*(x[:, None]+1.)
                cdf += ndtr(distance/sd) @ weights[use]/mass
            value += 10.*w @ (cdf**2)
        results.append(value)
    return results


def test_manufactured_tail():
    expected = integral(32)
    np.testing.assert_allclose(integral(24), expected, rtol=0., atol=1e-6)
    np.testing.assert_allclose(expected, [.375389, .630193], rtol=0., atol=1e-6)
    forecast, _ = combine(*(alternative(LOCATIONS, "joint", sign, TRAIN, np.array([1, 0]), 15)
                            for sign in (-1, 1)))
    actual = [score(draws[:, 0], forecast.weight, y)["crps"]
              for draws, y in zip((forecast.total, forecast.ratio), TRUTH, strict=True)]
    np.testing.assert_allclose(actual, expected, rtol=0., atol=.005)
