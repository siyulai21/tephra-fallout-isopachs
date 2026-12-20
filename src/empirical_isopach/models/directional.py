"""Smooth, radially decreasing log thickness with direction-dependent distance scales.

Each sigmoid represents part of the cumulative decline along a ray. A circular
prior on the locations of these transitions allows successive contours to turn.
The angular coverage adjustment uses training bearings only.
"""
from dataclasses import dataclass
from math import comb

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from ..core.distributions import Marginals
from ..core.earth import EarthDomain
from ..core.likelihood import censored_terms

FAMILY = "directional-thinning"
SCATTERS = (.25, .4, .63, 1., 1.6)
LOG_STEP = np.log(2.5)
DROP = 2.75 * LOG_STEP
STEPS = np.arange(10)
RADIAL = .8 * cholesky(.65 ** np.abs(np.subtract.outer(STEPS, STEPS)), lower=True)
HARMONICS = np.arange(1, 7)
# cos(delta/2)^12 = a0 + sum(a_k cos(k delta)).
A0 = comb(12, 6) / 4096
AMPS = np.array([2 * comb(12, 6-k) / 4096 for k in HARMONICS])
BASIS_SIZE = 1 + 2*len(HARMONICS)
N_COEFFICIENTS = 2 + len(STEPS)*BASIS_SIZE
STARTS = (1., 8., 64.)


def _basis(theta):
    phase = theta[:, None] * HARMONICS
    return np.column_stack((np.full(len(theta), np.sqrt(A0)),
                            np.sqrt(AMPS)*np.cos(phase), np.sqrt(AMPS)*np.sin(phase)))


def _gap_coefficients(bearings):
    """Convolve directions over 45° from any site with the normalized kernel.

    Integrate each Fourier term exactly over the uncovered arcs. Nearby rays
    cover overlapping angles only once. A site at the vent has no bearing.
    """
    if not len(bearings):
        return np.zeros(BASIS_SIZE)
    angles = np.sort(bearings % (2*np.pi))
    lo = angles + np.pi/4
    hi = np.r_[angles[1:], angles[0] + 2*np.pi] - np.pi/4
    keep = hi > lo + 1.e-14
    width = hi[keep] - lo[keep]
    centre = (hi[keep] + lo[keep])/2
    # Integral of cos(k theta) or sin(k theta) is its midpoint value
    # times width * sinc(k width / 2). The constant term has k = 0.
    k = np.r_[0, HARMONICS, HARMONICS]
    integral = width[:, None] * np.sinc(width[:, None]*k/(2*np.pi))
    return (integral*_basis(centre)).sum(axis=0) / (2*np.pi*A0)


def _chart(xy, domain):
    p = np.asarray(xy, float) * [1/domain.axis_scale, domain.axis_scale]
    r = np.linalg.norm(p, axis=1)
    if not np.isfinite(r).all() or np.any(r > domain.rho_max*(1 + 1.e-12)):
        raise ValueError("Expected coordinates on the physical Earth")
    rim = 1 - (r/domain.rho_max)**2
    with np.errstate(divide="ignore"):
        q = np.log(r) - .5*np.log(np.where(rim > 1.e-14, rim, 0.))
    return q, np.arctan2(*p.T)


def _design(q, theta, adjustment):
    basis = _basis(theta)
    offset = q + basis @ adjustment - np.log(8.)
    return offset[:, None] - LOG_STEP*STEPS, basis


def _profile(parameters, design):
    offset, basis = design
    local = parameters[2:].reshape(len(STEPS), BASIS_SIZE)
    shift = 2.1*parameters[1] + basis @ (RADIAL @ local).T
    fraction = expit(2*(offset - shift))
    mu = np.log(100.) + 2.5*parameters[0] - DROP*fraction.sum(axis=1)
    slope = 2*DROP*fraction*(1-fraction)
    return mu, slope


def _jacobian(slope, basis):
    derivatives = (slope @ RADIAL)[:, :, None] * basis[:, None, :]
    return np.column_stack((np.full(len(slope), 2.5), 2.1*slope.sum(axis=1),
                            derivatives.reshape(len(slope), N_COEFFICIENTS-2)))


def _likelihood(mu, data, sd):
    """Negative log likelihood and derivatives in latent log cm."""
    precision = sd**-2
    grad = (mu - data.log_value)*precision
    loss = .5*(mu - data.log_value)*grad + np.log(sd) + .5*np.log(2*np.pi)
    event = data.censored
    if event.any():
        loss[event], grad[event], precision[event] = censored_terms(
            mu[event], data.log_value[event], sd[event],
            data.lower_censored[event], data.interval_log_upper[event])
    return loss.sum(), grad, precision


def _objective(parameters, design, data, sd):
    mu, slope = _profile(parameters, design)
    loss, grad, _ = _likelihood(mu, data, sd)
    # Contract over sites without materializing the full Jacobian on every step.
    weighted = grad[:, None]*slope
    local = RADIAL.T @ (weighted.T @ design[1])
    derivative = np.r_[2.5*grad.sum(), 2.1*weighted.sum(), local.ravel()]
    return loss + .5*(parameters @ parameters), derivative + parameters


@dataclass(frozen=True)
class DirectionalField:
    domain: EarthDomain
    adjustment: np.ndarray
    coefficients: np.ndarray
    factor: np.ndarray
    scatter: float
    converged: int

    def distribution(self, xy, noise=False, log_sd=0.):
        design = _design(*_chart(xy, self.domain), self.adjustment)
        mu, slope = _profile(self.coefficients, design)
        jac = _jacobian(slope, design[1])
        z = solve_triangular(self.factor, jac.T, lower=True)
        variance = np.sum(z*z, axis=0)
        if noise:
            variance += self.scatter**2 + np.asarray(log_sd)**2
        return Marginals(np.ones(1), mu[None, :], variance[None, :])


def check(field):
    """Flag any failed start, even for an unselected scatter."""
    return field.converged == len(STARTS)*len(SCATTERS)


def fit(data, latitude, *, gap_factor=3.):
    """Set gap_factor=1 to disable the bearing prior without changing the fit protocol."""
    if not len(data.xy):
        raise ValueError("Directional thinning requires training observations")
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("Apply the reported-minimum fitting policy first")
    if not np.isfinite(gap_factor) or gap_factor < 1:
        raise ValueError("Gap factor must be finite and at least one")
    data = data.canonical()
    domain = EarthDomain.wgs84(latitude)
    q, theta = _chart(data.xy, domain)
    adjustment = np.log(gap_factor) * _gap_coefficients(theta[np.isfinite(q)])
    design = _design(q, theta, adjustment)
    candidates = []
    converged = 0
    for scatter in SCATTERS:
        sd = np.hypot(scatter, data.log_sd)
        modes = []
        for scale in STARTS:
            start = np.zeros(N_COEFFICIENTS)
            start[1] = np.log(scale/8.) / 2.1
            result = minimize(_objective, start, args=(design, data, sd), jac=True, method="L-BFGS-B",
                              options=dict(maxiter=4000, maxcor=45, maxls=40, ftol=1.e-11, gtol=1.e-6))
            if result.success and np.isfinite(result.fun):
                modes.append(result)
        if not modes:
            raise ArithmeticError(f"No converged directional fit for scatter {scatter}")
        converged += len(modes)
        mode = min(modes, key=lambda m: m.fun)
        mu, slope = _profile(mode.x, design)
        _, _, curvature = _likelihood(mu, data, sd)
        jac = _jacobian(slope, design[1])
        # Local Gauss-Newton evidence penalty in standard-normal prior coordinates.
        precision = np.eye(N_COEFFICIENTS) + jac.T @ (curvature[:, None]*jac)
        factor = cholesky(precision, lower=True)
        cost = mode.fun + np.log(factor.diagonal()).sum()
        candidates.append((cost, mode.x, factor, scatter))
    _, coefficients, factor, scatter = min(candidates, key=lambda row: row[0])
    return DirectionalField(domain, adjustment, coefficients, factor, scatter, converged)
