"""A log-radius Gaussian process for changing dispersal directions.

Average over radial scales, spatial smoothness ranges and independent bed
scatter. Only documented events contribute to the likelihood. The model
provides marginal distributions for comparison, not joint volume draws.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.spatial.distance import cdist
from scipy.special import softmax

from ..core.distributions import Marginals
from ..core.earth import EarthDomain
from ..core.likelihood import censored_terms

FAMILY = "log-radius-gp"
SCALES = (.5, 2., 8., 32., 128., 512.)  # km
RANGES = ((1.5, .9), (.8, .45))  # log distance and angular chord
SCATTERS = (.2, .4, .8, 1.6)
MASS_TOL = 1.e-6


@dataclass(frozen=True)
class _Features:
    mean: np.ndarray
    linear: np.ndarray
    spatial: np.ndarray
    amplitude: float = 1.25

    def covariance(self, other):
        # Matérn 5/2 in a Euclidean embedding, including at the angular seam.
        t = np.sqrt(5.) * cdist(self.spatial, other.spatial)
        return self.linear @ other.linear.T + self.amplitude * other.amplitude * (1 + t + t*t/3) * np.exp(-t)

    def variance(self):
        return np.sum(self.linear**2, axis=1) + self.amplitude**2


def _geometry(xy, domain):
    p = np.asarray(xy, float) * [1/domain.axis_scale, domain.axis_scale]
    r = np.linalg.norm(p, axis=1)
    if not np.isfinite(r).all() or np.any(r > domain.rho_max * (1 + 1.e-12)):
        raise ValueError("Expected coordinates on the physical Earth")
    rim = 1 - (r/domain.rho_max)**2
    # Suppress roundoff at the collapsed antipodal circle.
    return p, r, np.where(rim > 1.e-14, rim, 0.)


def _features(xy, domain, scale, ranges):
    p, r, rim = _geometry(xy, domain)
    q = .5 * np.log1p((r/scale)**2)
    v = p * (np.sqrt(rim) / np.hypot(r, scale/3))[:, None]
    linear = np.column_stack((np.full_like(r, 3.), 2.25*np.tanh(q/3), 1.5*v))
    spatial = np.column_stack((q/ranges[0], v/ranges[1]))
    return _Features(np.log(100.) - 2.75*q, linear, spatial)


@dataclass(frozen=True)
class _Posterior:
    scatter: float
    alpha: np.ndarray
    sqrt_w: np.ndarray
    factor: np.ndarray
    log_evidence: float

    def predict(self, cross, target):
        z = solve_triangular(self.factor, self.sqrt_w[:, None]*cross, lower=True, check_finite=False)
        variance = target.variance() - np.einsum("ij,ij->j", z, z)
        if np.any(variance < -1.e-9):
            raise ArithmeticError("Negative posterior variance")
        return target.mean + self.alpha @ cross, np.maximum(variance, 0.)


def _condition(data, mean, kernel, scatter):
    """GPML algorithm 3.1 with backtracking, exact for point-only data.

    Work with f = mean + K alpha and factor I + sqrt(W) K sqrt(W).
    This also supports repeated sites and events with zero curvature.
    """
    sd = np.hypot(scatter, data.log_sd)
    precision = sd**-2
    normalizer = np.log(sd) + .5*np.log(2*np.pi)
    event = data.censored
    events = data.subset(event) if event.any() else None

    def evaluate(alpha):
        offset = kernel @ alpha
        f = mean + offset
        gradient = (f - data.log_value)*precision
        loss = .5*(f - data.log_value)*gradient + normalizer
        curvature = precision.copy()
        if events is not None:
            loss[event], gradient[event], curvature[event] = censored_terms(
                f[event], events.log_value, sd[event], events.lower_censored, events.interval_log_upper)
        return .5*(alpha @ offset) + loss.sum(), gradient, curvature, offset

    alpha = np.zeros_like(mean)
    state = evaluate(alpha)
    for _ in range(50):
        value, gradient, w, offset = state
        root = np.sqrt(w)
        matrix = root[:, None]*kernel*root
        matrix.flat[::len(mean)+1] += 1.
        factor = cholesky(matrix, lower=True)
        b = w*offset - gradient
        proposal = b - root*cho_solve((factor, True), root*(kernel @ b))
        if events is None:
            alpha = proposal
            value = evaluate(alpha)[0]
            break
        step = proposal - alpha
        if np.max(np.abs(kernel @ step)) < 1.e-8:
            break
        for _ in range(24):
            trial = evaluate(alpha + step)
            if trial[0] <= value + 1.e-13 * (1 + abs(value)):
                alpha = alpha + step
                state = trial
                break
            step *= .5
        else:
            # A nearly stationary step can lose its entire decrease when
            # recomputing the quadratic form. For convex loss, a negative
            # derivative at the midpoint certifies descent up to that point.
            # Retain the original convergence test on the next full step.
            middle = alpha + .5*(proposal - alpha)
            trial = evaluate(middle)
            derivative = (middle + trial[1]) @ (kernel @ (middle - alpha))
            if not (derivative < 0 and trial[0] <= value + 1.e-10*(1 + abs(value))):
                raise ArithmeticError("No descent in log-radius GP mode search")
            alpha, state = middle, trial
    else:
        raise ArithmeticError("Log-radius GP mode did not converge")
    evidence = -value - np.log(factor.diagonal()).sum()
    if not np.isfinite(evidence):
        raise ArithmeticError("Nonfinite log-radius GP evidence")
    return _Posterior(scatter, alpha, root, factor, evidence)


@dataclass(frozen=True)
class LogRadiusGP:
    domain: EarthDomain
    training: dict[tuple, _Features]
    components: dict[tuple, list[_Posterior]]
    weights: np.ndarray
    discarded_mass: float
    feature_map: Callable

    def distribution(self, xy, noise=False, log_sd=0.):
        means, variances = [], []
        for key, components in self.components.items():
            target = self.feature_map(xy, self.domain, *key)
            cross = self.training[key].covariance(target)
            for posterior in components:
                mu, var = posterior.predict(cross, target)
                if noise:
                    var = var + posterior.scatter**2 + np.asarray(log_sd)**2
                means.append(mu)
                variances.append(var)
        return Marginals(self.weights, means, variances)


def check(field):
    """Convergence and finite evidence are mandatory even for discarded fits."""
    return bool(field.discarded_mass <= MASS_TOL and np.isclose(field.weights.sum(), 1.)
                and np.all(field.weights > 0))


def fit(data, latitude, *, feature_map=_features):
    """Use the same training-defined features for evidence and prediction."""
    if not len(data.xy):
        raise ValueError("Log-radius GP requires training observations")
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("Apply the reported-minimum fitting policy first")
    data = data.canonical()
    domain = EarthDomain.wgs84(latitude)
    training, grid = {}, []
    for scale in SCALES:
        for ranges in RANGES:
            key = (scale, ranges)
            features = training[key] = feature_map(data.xy, domain, scale, ranges)
            kernel = features.covariance(features)
            for scatter in SCATTERS:
                grid.append((key, _condition(data, features.mean, kernel, scatter)))

    # Equal prior masses. Preserve grid order so weights line up with predictions.
    weights = softmax([p.log_evidence for _, p in grid])
    order = np.argsort(weights, kind="stable")
    keep = np.ones(len(grid), bool)
    keep[order[np.cumsum(weights[order]) <= MASS_TOL]] = False
    components = {}
    for retain, (key, posterior) in zip(keep, grid, strict=True):
        if retain:
            components.setdefault(key, []).append(posterior)
    return LogRadiusGP(domain, {k: training[k] for k in components}, components,
                       weights[keep]/weights[keep].sum(), float(weights[~keep].sum()), feature_map)
