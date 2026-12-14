"""Joint Gaussian conditioning at fixed sites and independent completion diagnostics."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp, roots_legendre

from src.empirical_isopach.models.wrapped_angular.geometry import basis, transported_mean
from .calibration_events import candidate_groups
from .calibration_marginal_sites import SHAPE, probability
from .calibration_occupancy_match import DESIGNS, VARIANTS
from .calibration_receipts import require
from .calibration_tilt import log_mass, simulate, truncated_draw


@dataclass
class Conditional:
    point: np.ndarray       # log evidence of exact readings, including the shape/group prior
    mean: np.ndarray        # regional mean given only exact readings
    variance: np.ndarray    # residual variance after all readings are completed
    innovation: np.ndarray  # displacement of latent mean for each standardized event innovation
    event: np.ndarray       # ordered event-reading mean given exact readings
    factor: np.ndarray      # ordered event-reading Cholesky factor
    order: np.ndarray
    lo: np.ndarray
    hi: np.ndarray

    def limits(self):
        return (self.lo-self.event)/self.factor.diagonal(), (self.hi-self.event)/self.factor.diagonal()


def conditional(data, means, signal, noise, log_prior, matrix, probe, target, log_weight=0.):
    """Schur update for the regional field, distinguishing bed and latent covariance."""
    exact, bound = ~data.censored, data.censored
    require((~data.lower_censored | data.interval).all(), "Expected minimum reports fitted at thresholds")
    k = signal+np.diag(noise**2+data.log_sd**2+1.e-9)
    chol = np.linalg.cholesky(k[np.ix_(exact, exact)])
    y = solve_triangular(chol, (data.log_value[exact]-means[:, exact]).T, lower=True)
    point = -.5*np.sum(y*y, axis=0)-np.log(chol.diagonal()).sum()-.5*exact.sum()*np.log(2.*np.pi)
    point = point+log_prior+log_weight
    cross = matrix@probe.T
    partial = solve_triangular(chol, cross[exact], lower=True)
    latent = target+y.T@partial
    var = np.sum(probe*probe, axis=1)-np.sum(partial*partial, axis=0)

    observed = data.log_value[bound]
    lo = np.where(data.interval[bound], observed, -np.inf)
    hi = np.where(data.interval[bound], data.interval_log_upper[bound], observed)
    if bound.any():
        projected = solve_triangular(chol, k[np.ix_(exact, bound)], lower=True)
        event = means[:, bound]+y.T@projected
        covariance = k[np.ix_(bound, bound)]-projected.T@projected
        sd = np.sqrt(covariance.diagonal())
        lp = log_mass((lo-event)/sd, (hi-event)/sd)
        order = np.lexsort((data.row_ids[bound], logsumexp(point[:, None]+lp, axis=0)))
        factor = np.linalg.cholesky(covariance[np.ix_(order, order)])
        residual = (cross[bound]-projected.T@partial)[order]
        innovation = solve_triangular(factor, residual, lower=True)
        var -= np.sum(innovation*innovation, axis=0)
    else:
        order = np.empty(0, dtype=int)
        factor = np.empty((0, 0))
        event = np.empty((len(means), 0))
        innovation = np.empty((0, len(probe)))
    require(np.isfinite(latent).all() and np.isfinite(innovation).all() and np.all(var > 0.),
            "Latent conditioning lost a positive variance")
    return Conditional(point, latent, var, innovation, event[:, order], factor, order, lo[order], hi[order])


def groups(data, latitude, field, xy, use, mass, proposals):
    """Use a common probe design for each scale, amplitude and power."""
    cache, mean = {}, {}
    for i, items in enumerate(candidate_groups(data, latitude, field.continuation.mode)):
        if not use[i]:
            continue
        mu, signal, independent, prior, weight, mode = items
        design = DESIGNS[i//VARIANTS]
        s = design[0]
        require(mode == field.continuation.mode, "Changed probe continuation")
        if s not in mean:
            mean[s] = transported_mean(xy, field.axis, s, field.continuation)
        if design not in cache:
            cache[design] = tuple(basis(points, field.axis, *design, "wrapped", field.continuation)
                                  for points in (data.xy, xy))
        law = conditional(data, mu, signal, independent, prior, *cache[design], mean[s], np.log(weight))
        if proposals is not None:
            panel = proposals[i]
            a, b = law.limits()
            r = np.tril(law.factor/law.factor.diagonal()[:, None], -1)
            for value, check in ((a, panel.a), (b, panel.b), (r, panel.r)):
                np.testing.assert_allclose(value, check, rtol=1.e-12, atol=1.e-10)
            score = law.point+panel.log_upper
        else:
            score = law.point
        np.testing.assert_allclose(score, mass[i], rtol=1.e-12, atol=1.e-9)
        yield i, law


def completion(law, panel, rows, uniforms):
    """Recover the standardized innovations and verify the independently stored sampler equation."""
    eta = panel.eta[rows]
    z = np.empty_like(eta)
    require(uniforms.shape == z.shape and (uniforms > 0.).all() and (uniforms < 1.).all(),
            "Invalid event uniforms")
    log_ratio = np.zeros(len(rows))
    for i in range(len(panel.r)):
        shift = z[:, :i]@panel.r[i, :i]+eta[:, i]
        lo = panel.a[rows, i]-shift
        hi = panel.b[rows, i]-shift
        z[:, i] = eta[:, i]+truncated_draw(lo, hi, uniforms[:, i])
        log_ratio += log_mass(lo, hi)
    log_ratio += np.sum(eta*(.5*eta-z), axis=1)
    log_ratio -= panel.log_upper[rows]
    error = float(np.max(np.abs(log_ratio-simulate(panel, rows, uniforms))))
    require(np.all(log_ratio <= 0.) and error <= 1.e-9, "Changed marginal proposal ratio")
    completed = law.event[rows]+z@law.factor.T
    violation = float(max(0., (law.lo-completed).max(), (completed-law.hi).max()))
    require(np.isfinite(completed).all() and violation <= 1.e-8, "Invalid conditional completion")
    return law.mean[rows]+z@law.innovation, log_ratio, error, violation


def single_control(parts, cuts, order):
    """Deterministic quadrature under one bounded reading, using conditional Normal quantiles."""
    roots, weights = roots_legendre(order)
    angle = np.pi*(roots+1.)/2.
    uniforms = (1.-np.cos(angle))/2.
    jacobian = weights*np.pi*np.sin(angle)/4.
    require(abs(jacobian.sum()-1.) < 1.e-12, "Conditional quadrature mass")
    result = np.zeros_like(cuts)
    for weights, a, b, latent, direction, variance in parts:
        # Keep the array of Normal CDFs bounded in size even for the largest group.
        for i in range(0, len(a), 128):
            sl = slice(i, i+128)
            z = truncated_draw(a[sl, None], b[sl, None], uniforms[None, :])
            mu = latent[sl, None, :]+z[:, :, None]*direction
            cdf = probability(mu, variance, cuts)
            result += np.einsum("i,j,ijab->ab", weights[sl], jacobian, cdf)
    require(result.shape == SHAPE and np.isfinite(result).all(), "Bad univariate control")
    return result
