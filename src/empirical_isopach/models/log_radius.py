"""A log-radius Gaussian process for changing dispersal directions.

Average over radial scales, spatial smoothness ranges and independent bed
scatter. Only documented events contribute to the likelihood. The model
provides marginal distributions for comparison, not joint volume draws.
"""
from dataclasses import dataclass
from typing import Callable, Protocol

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


class _Design(Protocol):
    """A GP mean and covariance evaluated on one set of positions."""
    @property
    def mean(self) -> np.ndarray: ...

    def covariance(self, other) -> np.ndarray: ...

    def variance(self) -> np.ndarray: ...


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


def _factor(kernel, root):
    """Cholesky of I + sqrt(precision) K sqrt(precision), even for tied sites."""
    matrix = root[:, None] * kernel * root
    matrix.flat[::len(root)+1] += 1.
    return cholesky(matrix, lower=True)


def _event_sites(events, mean, covariance, sd):
    """Parallel expectation propagation on departures from the point-conditioned mean.

    Each site has factor exp(eta*x - tau*x²/2) up to a constant. Remove its
    own contribution to get the cavity, then match the moments of that normal
    times the event likelihood. No division by a site's precision is needed.
    """
    tau = np.zeros_like(mean)
    eta = np.zeros_like(mean)
    for iteration in range(500):
        root = np.sqrt(tau)
        factor = _factor(covariance, root)
        z = solve_triangular(factor, root[:, None]*covariance, lower=True, check_finite=False)
        marginal = covariance.diagonal() - np.einsum("ij,ij->j", z, z)
        remaining = 1 - tau*marginal
        if np.any(marginal < -1.e-9) or np.any(remaining <= 0):
            raise ArithmeticError("Invalid cavity variance in log-radius GP")
        variance = np.maximum(marginal, 0.) / remaining
        shift = covariance @ eta - z.T @ (z @ eta)
        alpha = eta - tau*shift
        cavity = shift - variance*alpha

        # Log probability derivatives w.r.t. the cavity mean give a tilted
        # mean of cavity - variance*g and variance of variance*(1-variance*w).
        loss, g, w = censored_terms(mean + cavity, events.log_value, np.hypot(sd, np.sqrt(variance)),
                                    events.lower_censored, events.interval_log_upper)
        denom = 1 - variance*w
        if not np.all(denom > 0):
            raise ArithmeticError("Invalid tilted variance in log-radius GP")
        target_tau = w / denom
        target_eta = (cavity*w - g) / denom
        if len(mean) == 1:
            return target_tau, target_eta, -loss[0]
        # Test the undamped residuals, including sites that become uninformative.
        if (np.all(np.abs(tau-target_tau) <= 1.e-8*(1 + np.abs(tau))) and
                np.all(np.abs(eta-target_eta) <= 1.e-8*(1 + np.abs(eta)))):
            # Gaussian normalizer plus the log ratio of each true event mass
            # to the integral of its approximate site against its cavity.
            log_z = .5*(np.log1p(variance*tau) - cavity*alpha).sum()
            return tau, eta, log_z - np.log(factor.diagonal()).sum() - loss.sum()
        # Near-duplicate limits can oscillate in parallel. Reduce the step
        # for these slow cases without weakening the convergence test.
        damping = 1. if iteration == 0 else (.6 if iteration < 60 else .25)
        tau += damping*(target_tau - tau)
        eta += damping*(target_eta - eta)
    raise ArithmeticError("Log-radius GP event moments did not converge")


def _condition(data, mean, kernel, scatter):
    """Condition on points, then match moments for limits and intervals.

    One event gives exact evidence and first two latent moments. Multiple
    dependent events require an approximation. Predictions remain Gaussian
    within each hyperparameter combination.
    """
    sd = np.hypot(scatter, data.log_sd)
    event = data.censored
    point = ~event
    precision = sd**-2
    natural = precision*(data.log_value - mean)
    # Eliminate point observations once. Iterate only over the smaller event
    # block, preserving dependence between the limits.
    points = kernel[np.ix_(point, point)] if event.any() else kernel
    root = np.sqrt(precision[point])
    factor = _factor(points, root)
    b = natural[point]
    alpha = b - root*cho_solve((factor, True), root*(points @ b))
    offset = points @ alpha
    residual = (mean[point] + offset) - data.log_value[point]
    loss = .5*residual*(residual*precision[point]) + (np.log(sd[point]) + .5*np.log(2*np.pi))
    evidence = -(.5*(alpha @ offset) + loss.sum()) - np.log(factor.diagonal()).sum()
    if event.any():
        cross = kernel[np.ix_(point, event)]
        shift = cross.T @ alpha
        z = solve_triangular(factor, root[:, None]*cross, lower=True)
        cov = kernel[np.ix_(event, event)] - z.T @ z
        tau, eta, log_z = _event_sites(data.subset(event), mean[event] + shift, cov, sd[event])
        evidence += log_z
        # Return the joint update in original order, relative to the prior.
        precision[event] = tau
        natural[event] = eta + tau*shift
        root = np.sqrt(precision)
        factor = _factor(kernel, root)
        alpha = natural - root*cho_solve((factor, True), root*(kernel @ natural))
    if not np.isfinite(evidence):
        raise ArithmeticError("Nonfinite log-radius GP evidence")
    return _Posterior(scatter, alpha, root, factor, evidence)


@dataclass(frozen=True)
class LogRadiusGP:
    domain: EarthDomain
    training: dict[tuple, _Design]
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


def fit(data, latitude, *, feature_map=_features, spatial_ranges=RANGES):
    """Use the same training-defined features for evidence and prediction."""
    if not len(data.xy):
        raise ValueError("Log-radius GP requires training observations")
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("Apply the reported-minimum fitting policy first")
    data = data.canonical()
    domain = EarthDomain.wgs84(latitude)
    training, grid = {}, []
    for scale in SCALES:
        for ranges in spatial_ranges:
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
