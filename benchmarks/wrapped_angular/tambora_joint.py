"""Joint diagnostics for one partial reading. See trenches/JOINT.md."""

import math

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr

from src.empirical_isopach.core.distributions import Marginals
from src.empirical_isopach.models.wrapped_angular.geometry import basis, local_kernel
from .calibration_indicators import pair_covariance


def cross_covariance(p, site):
    """Cov(log vent field, log preserved bed at site | background), by component."""
    result = np.empty_like(p.weights)
    metric = np.array([1. / p.axis, p.axis])
    both = np.vstack([np.zeros(2), site])
    for gid, (ix, _, chol, _, _, _) in p.geometry.items():
        g = p.groups[gid]
        b = basis(both, p.axis, g.scale, g.amplitude, g.power, p.covariance, p.continuation)
        # The training points and the new bed share the preservation process.
        # The vent field excludes it. Subtract the cross term of the Schur complement.
        connection = g.basis @ b.T
        if g.fraction:
            local = local_kernel(p.data.xy * metric, site * metric, g.length)
            connection[:, 1] += g.noise**2 * g.fraction * local[:, 0]
        a, c = solve_triangular(chol, connection, lower=True).T
        result[ix] = b[0] @ b[1] - a @ c
    return result


def event_cdf(x, y, rho, weights, order):
    """P(X <= x | Y >= y) for component-standardized paired thresholds."""
    tail = ndtr(-y)
    joint = ndtr(x) * tail + pair_covariance(x, -y, -rho, order)
    return (weights @ joint) / (weights @ tail)


def condition(vent, bed, cov, limit, check, refit):
    v, b = vent.means[:, 0], bed.means[:, 0]
    a, d = vent.variances[:, 0], bed.variances[:, 0]
    residual = math.log(limit) - b
    w = vent.weights
    rho = cov / np.sqrt(a * d)
    if not np.all(np.abs(rho) < 1):
        raise ValueError("Singular conditional pair")

    def objective(value, order):
        return event_cdf((value - v) / np.sqrt(a), residual / np.sqrt(d), rho, w, order) - .5

    lo, hi = check["lower_cm"], check["upper_cm"]
    log_m = brentq(objective, math.log(lo) - 1e-6, math.log(hi) + 1e-6, args=(64,))
    err = abs(objective(log_m, 32) - objective(log_m, 64))
    event = math.exp(log_m)
    if err > 1e-7 or not lo - .001 <= event <= hi + .001:
        raise ArithmeticError(f"Check quadrature and bracket at {limit} cm, error {err}")

    # Fit at the exact threshold in this same mixture, including the point-likelihood jitter.
    var = d + 1e-9
    logw = np.log(w) - .5 * (np.log(var) + residual**2 / var)
    weights = np.exp(logw - logsumexp(logw))
    point = Marginals(weights, (v + cov * residual / var)[:, None],
                      (a - cov**2 / var)[:, None])
    conditional = math.exp(point.quantile(.5)[0])
    if abs(conditional / refit - 1) > .001:
        raise ArithmeticError(f"Check retained mixture at {limit} cm, {conditional} vs {refit}")
    return dict(event_vent_cm=event, conditional_point_cm=conditional,
                point_refit_error_pct=100 * (conditional / refit - 1), order_error=err)
