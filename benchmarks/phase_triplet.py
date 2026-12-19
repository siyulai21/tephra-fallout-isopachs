"""Project log thicknesses for three additive fields with separable log covariance.

See comparisons/phase-fields/novarupta. Site-major rows, total followed by
the three individual components. No simulation or assumption that log totals
are Gaussian. Fits an affine predictor, not the conditional distribution.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from benchmarks.phase_projection import quadrature


@dataclass(frozen=True)
class Moments:
    mean: np.ndarray
    cov: np.ndarray

    def project(self, observations, targets):
        """Pass distinct flat indices, a dict of measured cm and a list of targets."""
        seen = np.array(list(observations), dtype=int)
        given = np.array(list(observations.values()), dtype=float)
        wanted = np.asarray(targets, dtype=int)
        if (not len(wanted) or len(np.unique(wanted)) != len(wanted)
                or np.intersect1d(wanted, seen).size or np.any(wanted < 0) or np.any(seen < 0)
                or not np.all(np.isfinite(given) & (given > 0))):
            raise ValueError("Check distinct training and target indices and positive cm")
        cross = self.cov[np.ix_(wanted, seen)]
        coef = cho_solve(cho_factor(self.cov[np.ix_(seen, seen)]), cross.T).T
        forecast = self.mean[wanted] + coef @ (np.log(given) - self.mean[seen])
        variance = self.cov.diagonal()[wanted] - (coef * cross).sum(axis=1)
        if not np.all(np.isfinite(forecast) & (variance > 0)):
            raise ArithmeticError("Check projection and residual covariance")
        return forecast, np.sqrt(variance)


def moments(mean, within, spatial, order=80, degree=40):
    """Joint moments of log sum and log components, to stated Hermite degree.

    The log fields have mean (sites, 3) and covariance spatial ⊗ within.
    Give a site correlation matrix and a common positive definite 3×3
    covariance. Whiten the two log contrasts by the same transform everywhere.
    """
    mu, c, k = (np.asarray(a, float) for a in (mean, within, spatial))
    n = len(mu)
    if (mu.shape != (n, 3) or not n or c.shape != (3, 3) or k.shape != (n, n)
            or not np.isfinite(mu).all() or not np.allclose(k.diagonal(), 1.)):
        raise ValueError("Check three log means per site and covariance dimensions")
    for matrix in (c, k):
        if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T):
            raise ValueError("Require finite symmetric covariance")
        np.linalg.cholesky(matrix)

    d = np.array([[-1., 1., 0.], [-1., 0., 1.]])
    lower = np.linalg.cholesky(d @ c @ d.T)
    t, weights, higher = quadrature(order, degree)
    # log(T) = log(W) + log(1 + E/W + H/W)
    shift = mu @ d.T
    e = shift[:, 0, None, None] + lower[0, 0] * t[:, None]
    h = shift[:, 1, None, None] + lower[1, 0] * t[:, None] + lower[1, 1] * t
    remainder = np.logaddexp(np.logaddexp(0., e), h)
    basis = np.vstack([np.ones_like(t), t, higher]) * weights
    coeff = basis @ remainder @ basis.T
    means = np.column_stack((mu[:, 0] + coeff[:, 0, 0], mu))

    # Return the two first-order coefficients to the original coordinates.
    loadings = np.tile(np.eye(3)[[0, 0, 1, 2]], (n, 1))
    loadings[::4] += coeff[:, [1, 0], [0, 1]] @ np.linalg.solve(lower, d)
    cov = np.kron(k, np.ones((4, 4))) * (loadings @ c @ loadings.T)
    # Higher orders are orthogonal to every log component. Two normalized
    # Hermite products correlate only at matching indices (a,b), by K**(a+b).
    power = k.copy()
    for p in range(2, degree + 1):
        a = np.arange(p + 1)
        terms = coeff[:, a, p - a]
        power *= k
        cov[::4, ::4] += (terms @ terms.T) * power
    return Moments(means.ravel(), cov)
