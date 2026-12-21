"""A diffusing plume with constant wind and first contact at the ground.

The integrated kernel and priors are described in models/README.md. All
lengths are km. Thickness is in natural log cm, including predicted beds.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ..core.distributions import Marginals
from ..core.earth import EarthDomain
from ..core.likelihood import censored_terms

FAMILY = "advective-settling"
# Log vent thickness, log effective release height, log settling ratio,
# east and north wind ratios, log scatter. Penalties are in these coordinates.
CENTRE = np.log([100., 15., .02, 1., 1., .8])
WIDTH = np.array([3., 2., 2., .3, .3, .7])
WEIGHT = np.array([.95, .05])
SCATTER = np.array([1., 3.])
LOG_VOLUME_SD = np.log(100.)  # log km³, centred at zero
HEIGHT_SCALE_KM = 100.


def _chart(xy, domain):
    points = np.asarray(xy, float) * [1 / domain.axis_scale, domain.axis_scale]
    radius = np.linalg.norm(points, axis=1)
    if not np.isfinite(radius).all() or np.any(radius > domain.rho_max * (1 + 1e-12)):
        raise ValueError("Prediction outside the WGS84 equal-area chart")
    # All bearings map to one antipode. Remove directional dependence there.
    taper = np.sqrt(np.maximum(0., 1 - (radius / domain.rho_max)**2))
    taper[radius >= domain.rho_max * (1 - 1.e-14)] = 0.
    return radius, points * taper[:, None]


def _kernel(chart, theta):
    """Log first-passage density relative to the vent and its shape Jacobian."""
    radius, drift_xy = chart
    h, s = np.exp(theta[1:3])
    b = theta[3:5]
    k = np.sqrt(b @ b + s*s)
    distance = np.hypot(h, radius)
    delta = radius**2 / (distance + h)
    mu = (theta[0] + drift_xy @ b - k * delta
          + np.log1p(k * delta / (1 + k*h)) - 3 * np.log1p(delta / h))

    # For g(R) = log(1+kR) - kR - 3log(R), differentiate g(R)-g(h).
    dh = 3 * (radius / distance)**2 + (k*h)**2 * (k * delta) / ((1 + k*h) * (1 + k*distance))
    dk_over_k = -delta * (distance + h + k*distance*h) / ((1 + k*h) * (1 + k*distance))
    jac = np.column_stack((np.ones(len(mu)), dh, dk_over_k * s**2,
                           drift_xy + dk_over_k[:, None] * b))
    return mu, jac


def _log_volume(theta):
    """Log km³ and its gradient for the untapered first-passage law."""
    h, s = np.exp(theta[1:3])
    b = theta[3:5]
    k = np.hypot(np.linalg.norm(b), s)
    excess = h * (b @ b) / (k + s)  # h*(k-s), also stable near calm
    q = k*h / (1 + k*h)
    log_v = theta[0] + np.log(2*np.pi*1.e-5) + 2*theta[1] + excess - np.log1p(k*h)
    gradient = np.r_[1., 2 + excess - q, h*s*(q*s/k - 1), h*q*b/k, 0.]
    return log_v, gradient


def _objective(theta, chart, data):
    mu, jac = _kernel(chart, theta)
    bed_var = (SCATTER[:, None] * np.exp(theta[5]))**2
    var = bed_var + data.log_sd**2
    diff = mu - data.log_value
    loss = .5 * (np.log(2 * np.pi * var) + diff**2 / var)
    grad = diff / var
    curvature = 1 / var
    mask = data.censored
    if mask.any():
        loss[:, mask], grad[:, mask], curvature[:, mask] = censored_terms(
            mu[mask], data.log_value[mask], np.sqrt(var[:, mask]),
            data.lower_censored[mask], data.interval_log_upper[mask],
        )

    terms = np.log(WEIGHT)[:, None] - loss
    log_mass = np.logaddexp(*terms)
    responsibility = np.exp(terms - log_mass)
    penalty = (theta - CENTRE) / WIDTH
    value = .5 * penalty @ penalty - log_mass.sum()
    # Gaussian heat equation: for a density or event p, 2 d p/d var = d²p/d mu².
    scale_grad = np.sum(responsibility * bed_var * (curvature - grad**2))
    gradient = np.r_[(responsibility * grad).sum(axis=0) @ jac, scale_grad] + penalty / WIDTH
    # A single sampled flank can imply an enormous deposit in the
    # opposite direction even under moderate vent and wind penalties.
    log_v, dv = _log_volume(theta)
    value += .5*(log_v / LOG_VOLUME_SD)**2
    gradient += dv * log_v / LOG_VOLUME_SD**2
    # Discourage continental-scale plateaus even if the total mass is modest.
    height2 = (np.exp(theta[1]) / HEIGHT_SCALE_KM)**2
    value += .5*height2
    gradient[1] += height2
    return value, gradient, jac, (responsibility * curvature).sum(axis=0)


@dataclass(frozen=True)
class Plume:
    domain: EarthDomain
    parameters: np.ndarray
    covariance: np.ndarray
    converged_starts: int
    at_bound: bool

    def distribution(self, xy, noise=False, log_sd=0.):
        mu, jac = _kernel(_chart(xy, self.domain), self.parameters)
        shape_var = np.maximum(0., np.sum((jac @ self.covariance) * jac, axis=1))
        if not noise:
            return Marginals(np.ones(1), mu[None, :], shape_var[None, :])
        extra = np.broadcast_to(np.asarray(log_sd, float), mu.shape)
        if np.any(extra < 0):
            raise ValueError("LogSD cannot be negative")
        scatter = SCATTER[:, None] * np.exp(self.parameters[5])
        var = shape_var + scatter**2 + extra**2
        return Marginals(WEIGHT, np.broadcast_to(mu, var.shape), var)


def check(plume):
    """Flag boundary modes and any failed optimizer starts, keeping their folds."""
    return plume.converged_starts == 3 and not plume.at_bound


def fit(data, latitude):
    if not len(data.xy):
        raise ValueError("Settling requires training observations")
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("Apply the reported-minimum fitting policy first")
    data = data.canonical()
    domain = EarthDomain.wgs84(latitude)
    chart = _chart(data.xy, domain)
    # Precondition the wind using survey extent, leaving the physical prior fixed.
    units = np.ones(6)
    units[3:5] = 1 / max(1., np.sqrt(np.mean(chart[0]**2)))
    bounds = [(-30., 30.), np.log([.05, 2000.]), np.log([1.e-6, 5.]),
              (None, None), (None, None), np.log([.08, 4.])]

    def objective(par):
        value, gradient, _, _ = _objective(par * units, chart, data)
        return value, gradient * units

    fits = []
    for height in (2., 20., 200.):
        start = CENTRE.copy()
        start[1:3] = np.log([height, .4 / height])
        result = minimize(objective, start / units, jac=True, method="L-BFGS-B", bounds=bounds,
                          options=dict(maxiter=600, maxls=40, ftol=1.e-11, gtol=1.e-6))
        if result.success and np.isfinite(result.fun):
            fits.append(result)
    if not fits:
        raise ArithmeticError("No converged settling fit")
    theta = min(fits, key=lambda result: result.fun).x * units
    at_bound = any(abs(x - limit) < 1.e-6 for x, pair in zip(theta, bounds, strict=True)
                   for limit in pair if limit is not None)
    _, _, jac, weight = _objective(theta, chart, data)
    # Conditional Gauss-Newton curvature, with component labels fractionally
    # assigned. This is not a posterior over separate wind regimes.
    info = jac.T @ (weight[:, None] * jac) + np.diag(WIDTH[:5]**-2)
    # Gauss-Newton term for the volume penalty and exact curvature
    # of the height penalty in log-height coordinates.
    dv = _log_volume(theta)[1][:5] / LOG_VOLUME_SD
    info += np.outer(dv, dv)
    info[1, 1] += 2 * (np.exp(theta[1]) / HEIGHT_SCALE_KM)**2
    return Plume(domain, theta, np.linalg.inv(info), len(fits), at_bound)
