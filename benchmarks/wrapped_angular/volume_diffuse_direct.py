"""Independent numerical checks on selected diffuse comparisons.

For fixed profiles integrate log total volume directly. For repeated uncensored
surveys construct the full covariance of each Gaussian component and solve it.
"""

from math import exp, log, pi, sqrt

import numpy as np
from scipy.integrate import quad, quad_vec
from scipy.optimize import brentq, minimize_scalar
from scipy.special import log_ndtr, ndtr

from .calibration_design import SCATTER
from .volume_proposal import VAR


def log_average(log_terms):
    upper = float(log_terms.max())
    return upper + log(float(np.exp(log_terms - upper).mean()))


def part_integrals(f, mode, cut, sd):
    """Rescale each restricted mode separately, then use adaptive infinite-interval quadrature."""

    def branch(start, sign, length):
        if length <= 0:
            return -np.inf
        peak = f(start)

        def fall(x):
            return peak - f(start + sign * x) - 1

        scale = min(length, sd)
        for _ in range(64):
            if fall(scale) > 0:
                scale = brentq(fall, 0.0, scale)
                break
            if scale == length:
                break
            scale = min(2 * scale, length)
        else:
            raise ArithmeticError("Cannot scale direct quadrature")

        def fun(x):
            return exp(f(start + sign * scale * x) - peak)

        end = length / scale
        # A very long finite interval can hide the mass near the endpoint.
        # Divide such an interval into a compact part and a mapped remainder.
        if end > 16 and np.isfinite(end):

            def mapped(t):
                return fun(t / (1 - t)) / (1 - t) ** 2

            value, error = quad(mapped, 0.0, end / (1.0 + end), epsabs=2.0e-12, epsrel=2.0e-12)
        else:
            value, error = quad(fun, 0.0, end, epsabs=2.0e-12, epsrel=2.0e-12)
        if not value > 0 or error > 1.0e-9 * value:
            raise ArithmeticError("Check direct quadrature error")
        return log(value * scale) + peak

    return np.array(
        [
            np.logaddexp(branch(min(cut, mode), -1, np.inf), branch(mode, 1, max(0.0, cut - mode))),
            np.logaddexp(branch(max(cut, mode), 1, np.inf), branch(mode, -1, max(0.0, mode - cut))),
        ]
    )


def direct(reports, field, log_volume, rule, index, cut=log(100.0), sigma=SCATTER):
    """No conditioning, factorization or shared quadrature with the main implementation."""
    residual = reports.value - field + log_volume
    points = residual[reports.direction == 0]
    above = residual[reports.direction == 1]
    below = residual[reports.direction == -1]
    centres = rule.centres + log_volume - rule.anchors[index]
    norm = -len(points) * log(sqrt(2 * pi) * sigma) - 0.5 * log(2 * pi * VAR)

    def joint(t):
        gaussian = log_average(-0.5 * (t - centres) ** 2 / VAR)
        ll = -0.5 * np.sum(((points - t) / sigma) ** 2)
        if len(above):
            ll += log_ndtr((t - above) / sigma).sum()
        if len(below):
            ll += log_ndtr((below - t) / sigma).sum()
        return float(norm + gaussian + ll)

    limits = (min(centres.min(), residual.min()) - 64, max(centres.max(), residual.max()) + 64)
    result = minimize_scalar(lambda t: -joint(t), bounds=limits, method="bounded", options={"xatol": 1.0e-12})
    if not result.success or min(result.x - limits[0], limits[1] - result.x) < 1.0:
        raise ArithmeticError("Full likelihood mode at search boundary")
    return part_integrals(joint, result.x, cut, sigma / sqrt(max(1, len(points))))


def repeated(fields, truth, first, second, sigma=SCATTER):
    """Direct Gaussian odds against the same observations at both rules.

    Integrate over the sample mean error by adaptive quadrature. Dependence on
    the remaining Gaussian coordinates enters through just one projection.
    """
    n = len(fields[0])
    one = np.ones(n)
    p = np.linalg.solve(sigma**2 * np.eye(n) + VAR * np.outer(one, one), np.eye(n))
    vector = p @ (fields[1] - fields[0])
    sd = sigma * np.linalg.norm(vector - vector.mean())
    if sd < 1.0e-7:
        raise ValueError("Independent check requires nonconstant contrast")

    # Quadratic form of each Gaussian component evaluated along the sample-mean direction.
    def quadratic(mu):
        r = fields[truth] - mu
        return np.array([r @ p @ r, 2 * (r @ p @ one), one @ p @ one])

    coefs = [quadratic(mu) for mu in fields]

    def evidence(rule, k, shift):
        c, b, a = coefs[k]
        x = shift + rule.anchors[k] - rule.centres
        return log_average(-0.5 * (c + b * x + a * x * x))

    def fn(z):
        x = sigma * z / sqrt(n)
        u = evidence(first, 1, x) - evidence(first, 0, x)
        v = evidence(second, 1, x) - evidence(second, 0, x)
        a, b = ndtr(u / sd), ndtr(v / sd)
        return exp(-z * z / 2) / sqrt(2 * pi) * np.array([u, v, a, b, max(b - a, 0), max(a - b, 0)])

    values, err = quad_vec(fn, -12.0, 12.0, epsabs=2e-11, epsrel=2e-12, points=(-4.0, 0.0, 4.0))
    if err > 1.0e-9:
        raise ArithmeticError("Unresolved repeated-survey integral")
    return values
