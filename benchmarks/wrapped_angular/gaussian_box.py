"""Enclose conditional Gaussian rectangle probabilities in log space.

The lower bound integrates the log density over a uniform box. The upper
bound integrates the exponential of the log-density tangent at the centre.
These are analytic inequalities, evaluated here in floating-point arithmetic.
"""

import numpy as np


def log_sinhc(z):
    """Even log(sinh(z)/z), finite near zero and in distant tails."""
    u = np.abs(np.asarray(z, dtype=float))
    out = np.empty_like(u)
    small = u < 1.e-3
    v = u[small]**2
    out[small] = v * (1./6 + v * (-1./180 + v/2835))
    x = u[~small]
    out[~small] = x + np.log(-np.expm1(-2*x)) - np.log(2*x)
    return out


def box_bounds(lower, upper, mu, covariance):
    """Log probability enclosure for grouped Gaussian rectangles.

    mu has shape (G, K, d). Conditional covariance is shared within a group
    (G, d, d). Only finite, positive-width rectangles are eligible.
    """
    lower, upper, mu, covariance = map(
        lambda array: np.asarray(array, dtype=float), (lower, upper, mu, covariance)
    )
    if (lower.ndim != 1 or not lower.size or upper.shape != lower.shape
            or mu.ndim != 3 or mu.shape[-1] != len(lower)
            or covariance.shape != (len(mu), len(lower), len(lower))):
        raise ValueError("Expected one finite box and a matching covariance per group")
    width = upper - lower
    if (not np.isfinite(width).all() or np.any(width <= 0) or not np.isfinite(mu).all()
            or not np.isfinite(covariance).all() or not np.allclose(
                covariance, np.swapaxes(covariance, -1, -2), rtol=0., atol=1.e-12)):
        raise ValueError("Require finite Gaussian inputs and ordered endpoints")
    chol = np.linalg.cholesky(covariance)
    precision = np.linalg.inv(covariance)
    delta = mu - (lower + width/2)
    gradient = delta @ precision
    middle = (np.log(width).sum() - len(width)*np.log(2*np.pi)/2
              - np.log(chol.diagonal(axis1=-2, axis2=-1)).sum(-1)[:, None]
              - .5*np.sum(delta*gradient, axis=-1))
    # Jensen on the uniform rectangle vs the integral of the log tangent plane.
    cost = precision.diagonal(axis1=-2, axis2=-1) @ (width**2/24.)
    lo = middle - cost[:, None]
    hi = np.minimum(0., middle + log_sinhc(.5*width*gradient).sum(axis=-1))
    if np.any(lo > hi) or not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ArithmeticError("Crossing or nonfinite probability bounds")
    return lo, hi
