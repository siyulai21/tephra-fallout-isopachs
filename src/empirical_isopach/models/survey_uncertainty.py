"""Local uncertainty in single-survey log thickness.

A weakly directional spatial reference informs uncertainty only. It cannot
create peaks, change an isopach or supply a target for the integrated volume.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist

from ..core.likelihood import censored_terms


def _feature(x, length, pivot):
    r = np.linalg.norm(x, axis=1)
    return np.column_stack((np.log(r + length) - pivot, x / (r[:, None] + .5*length)))


def _kernel(a, b):
    # Matérn 3/2 on log-radius and chordal bearing, with a common intercept
    # and a shared uncertain power-law slope. No discontinuity at north.
    scale = np.array([2., 3.2, 3.2])
    d = cdist(a*scale, b*scale)
    return 1. + .64*np.outer(a[:, 0], b[:, 0]) + 1.21*(1.+d)*np.exp(-d)


@dataclass(frozen=True)
class Reference:
    length: float
    pivot: float
    intercept: float
    design: np.ndarray
    weights: np.ndarray
    root: np.ndarray

    def predict(self, x):
        estimate = np.empty(len(x))
        variance = np.empty(len(x))
        # Bound the site-by-pixel matrix for the publication grid.
        for start in range(0, len(x), 2048):
            s = slice(start, start+2048)
            f = _feature(x[s], self.length, self.pivot)
            cross = _kernel(self.design, f)
            estimate[s] = self.intercept - 1.35*f[:, 0] + self.weights @ cross
            z = solve_triangular(self.root, cross, lower=True)
            variance[s] = 2.21 + .64*f[:, 0]**2 - np.sum(z*z, axis=0)
        return estimate, np.maximum(0., variance)


def reference(data, x):
    """Laplace approximation using thresholds for minima and interval likelihoods."""
    r = np.linalg.norm(x, axis=1)
    positive = ~data.censored | data.interval
    length = max(.001, .25*np.quantile(r, .1))
    pivot = np.median(np.log(r[positive]+length))
    design = _feature(x, length, pivot)
    y = np.where(data.interval, .5*(data.interval_log_upper+data.log_value), data.log_value)
    intercept = np.median((y+1.35*design[:, 0])[positive])
    trend = intercept - 1.35*design[:, 0]
    K = _kernel(design, design)
    bound = data.censored
    variance = np.where(data.reported_minimum, .75, .50)**2 + data.log_sd**2
    current = trend
    for _ in range(40):
        grad = (current-data.log_value)/variance
        curvature = 1./variance
        if bound.any():
            _, grad[bound], curvature[bound] = censored_terms(
                current[bound], data.log_value[bound], np.sqrt(variance[bound]),
                data.lower_censored[bound], data.interval_log_upper[bound])
        # Gaussian site equivalent of the local likelihood curvature.
        noise = 1./np.maximum(curvature, 1.e-10)
        L, _ = cho_factor(K+np.diag(noise), lower=True)
        weights = cho_solve((L, True), current-trend-grad*noise)
        updated = trend + K @ weights
        if np.max(np.abs(updated-current)) < 1.e-7:
            return Reference(length, pivot, intercept, design, weights, L)
        current = updated
    raise ArithmeticError("Survey uncertainty reference did not converge")
