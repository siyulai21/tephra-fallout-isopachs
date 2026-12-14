"""Allocate the local Gaussian covariance without changing any bed prediction.

The observed covariance is always K + J + D. The latent deposition target
gets K + share*J, the remaining local term stays with preservation, and D
is always independent. No observation score can estimate the share.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular

from src.empirical_isopach.core.distributions import Marginals
from src.empirical_isopach.core.earth import earth_cells
from src.empirical_isopach.models.wrapped_angular.geometry import basis, local_kernel, transported_mean
from src.empirical_isopach.models.wrapped_angular.integrate import RULES

SHARES = (0., .5, 1.)


@dataclass
class Latent:
    weights: np.ndarray
    centre: np.ndarray
    increment: np.ndarray
    variance: np.ndarray
    linear: np.ndarray
    quadratic: np.ndarray

    def distribution(self, share):
        if not 0. <= share <= 1.:
            raise ValueError("The allocated local covariance fraction must be in [0, 1]")
        v = self.variance + share * (self.linear - share*self.quadratic)
        if np.any(v < -1.e-8):
            raise ArithmeticError("Negative conditional variance")
        return Marginals(self.weights, self.centre + share*self.increment, np.maximum(v, 1.e-12))

    def median(self):
        return np.array([self.distribution(share).quantile(.5) for share in SHARES])


def latent(posterior, xy):
    """Expand the Schur complement in the local share, once per covariance group."""
    p = posterior
    xy = np.asarray(xy)
    n = len(xy)
    shape = (len(p.weights), n)
    centre, variance = np.empty(shape), np.empty(shape)
    increment, linear, quadratic = np.zeros((3, *shape))
    metric = np.array([1./p.axis, p.axis])
    means, bases, local = {}, {}, {}
    for gid, (index, labels, chol, alpha, beta, cov) in p.geometry.items():
        g = p.groups[gid]
        key = (g.scale, g.amplitude, g.power)
        if g.scale not in means:
            means[g.scale] = transported_mean(xy, p.axis, g.scale, p.continuation)
        if key not in bases:
            bases[key] = basis(xy, p.axis, *key, p.covariance, p.continuation)
        b = bases[key]
        centre[index] = means[g.scale][labels] + beta @ b.T
        variance[index] = ((b @ cov) * b).sum(axis=1)
        if not g.fraction:
            continue
        if g.length not in local:
            local[g.length] = local_kernel(xy*metric, p.data.xy*metric, g.length)
        q = g.noise**2 * g.fraction
        j = q*local[g.length]                    # J_*, before splitting
        increment[index] = alpha @ j.T
        x = solve_triangular(chol, (b @ g.basis.T).T, lower=True)
        z = solve_triangular(chol, j.T, lower=True)
        linear[index] = q - 2.*np.sum(x*z, axis=0)
        quadratic[index] = np.sum(z*z, axis=0)
    return Latent(p.weights, centre, increment, variance, linear, quadratic)


def check_endpoints(posterior, xy, log_sd):
    """Compare each component against the independent regional and full bed APIs."""
    observed = posterior.distribution(xy, True, log_sd)
    regional = posterior.distribution(xy)
    family = latent(posterior, xy)
    diffs = {}
    for share, target in ((0., regional), (1., observed)):
        np.testing.assert_array_equal(family.weights, target.weights)
        candidate = family.distribution(share)
        v = target.variances.copy()
        if share:
            for gid, (index, *_) in posterior.geometry.items():
                v[index] -= posterior.groups[gid].independent**2 + np.asarray(log_sd)**2
        for label, left, right in (("mean", candidate.means, target.means),
                                   ("variance", candidate.variances, v)):
            np.testing.assert_allclose(left, right, atol=1.e-8, rtol=0.)
            diffs[f"share_{int(share)}_{label}"] = float(np.max(np.abs(left-right)))
    return family.median(), observed.quantile(.5), diffs


def shells(domain, xy):
    last = float(domain.rho(xy).max())
    if last > domain.rho_max:
        raise ValueError("Station outside the physical domain")
    return np.unique([0., 3., 30., 300., last, domain.rho_max]), last


def integrate_medians(domain, xy, evaluate, rules=RULES, batch=96):
    """Integrate a row for every log-median law on the same positive Earth cells."""
    edges, last = shells(domain, xy)
    if batch < 1 or len(rules) < 2:
        raise ValueError("Expected a positive batch size and at least two rules")
    previous, history = None, []
    for order, angles, phase in rules:
        layers = []
        area = 0.
        for points, weights in earth_cells(domain, edges, order, angles, 8., phase):
            area += weights.sum()
            total = 0.
            for start in range(0, len(points), batch):
                sl = slice(start, start+batch)
                z = evaluate(points[sl])
                if z.ndim != 2 or z.shape[1] != len(points[sl]) or not np.isfinite(z).all():
                    raise ValueError("Missing or invalid log thicknesses")
                total += np.exp(z) @ weights[sl] * 1.e-5
            layers.append(total)
        np.testing.assert_allclose(area, np.pi*domain.rho_max**2, rtol=5.e-6)
        layers = np.asarray(layers)
        volumes = layers.sum(axis=0)
        if not np.isfinite(volumes).all() or not (volumes > 0.).all():
            raise ArithmeticError("Unrepresentable volumes")
        beyond = layers[edges[:-1] >= last].sum(axis=0)
        history.append(dict(order=order, bearings=angles, phase=phase, total_km3=volumes,
                            layers_km3=layers, outer_km3=beyond, outer_fraction=beyond/volumes,
                            refinement=np.abs(previous/volumes-1.) if previous is not None else None))
        previous = volumes
    return history
