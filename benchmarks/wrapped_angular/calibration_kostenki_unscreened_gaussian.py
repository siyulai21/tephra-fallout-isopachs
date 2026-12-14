"""Construct all shared-field conditionals for the archived location, without filtering."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.special import logsumexp

from src.empirical_isopach.models.wrapped_angular import geometry as geo
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES, screen

from .calibration_marginal_gaussian import Conditional, conditional
from .calibration_receipts import require
from .calibration_tilt import ANCHORS, Proposal, log_mass, proposal

SHAPES, GROUPS = 882, 256


@dataclass
class Group:
    law: Conditional
    panel: Proposal | None
    nu: float
    checks: dict

    @property
    def log_weight(self):
        require(self.panel is not None, "No event proposal")
        return self.law.point+self.panel.log_upper


def log_error(x, y):
    np.testing.assert_allclose(x, y, rtol=1.e-10, atol=1.e-8)
    return float(np.max(np.abs(x-y)))


def moment_error(x, y):
    np.testing.assert_allclose(x, y, rtol=0., atol=1.e-8)
    return float(np.max(np.abs(x-y), initial=0.))


def verify(data, means, drift, signal, k, cross, marginal, log_prior, log_weight, nu, law):
    """Check with direct solves on all rows, separately solving the exact block for validation."""
    point = np.flatnonzero(~data.censored)
    event = np.flatnonzero(data.censored)[law.order]
    residual = data.log_value[point]-means[:, point]
    block = k[np.ix_(point, point)]
    cov = k[np.ix_(point, event)]
    sign, det = np.linalg.slogdet(block)
    require(sign == 1., "Nonpositive point covariance")
    solution = np.linalg.solve(block, residual.T)
    evidence = -.5*(len(point)*np.log(2.*np.pi)+det+np.sum(solution.T*residual, axis=1))
    checks = dict(point_error=log_error(law.point, evidence+log_prior+log_weight))
    predicted = means[:, event]+solution.T@cov
    covariance = k[np.ix_(event, event)]-cov.T@np.linalg.solve(block, cov)
    checks["event_mean_error"] = moment_error(predicted, law.event)
    checks["event_covariance_error"] = moment_error(covariance, law.factor@law.factor.T)
    if len(event):
        sd = np.sqrt(np.diag(covariance))
        lp = log_mass((law.lo-predicted)/sd, (law.hi-predicted)/sd)
        score = evidence+lp.sum(axis=1)
        checks["marginal_error"] = log_error(score, screen(data, means, signal, nu))
    precision_cross = np.linalg.solve(k, cross)
    response = law.factor.T@precision_cross[event]
    checks["response_error"] = moment_error(response, law.innovation[:, 0])
    variance = marginal-precision_cross@cross
    checks["variance_error"] = moment_error(variance, law.variance[0])
    floor = 1./(1./16.+len(k)/nu**2)
    slack = float(min(variance, law.variance[0])-floor)
    require(slack >= -1.e-10 and variance > 0., "Lost intercept variance floor")
    z = np.linspace(-.5, .5, len(event))
    full = np.broadcast_to(data.log_value, means.shape).copy()
    full[:, event] = predicted+law.factor@z
    direct = drift+(full-means)@precision_cross
    transformed = law.mean[:, 0]+z@law.innovation[:, 0]
    checks.update(mean_error=moment_error(direct, transformed), floor_slack=slack,
                  variance=float(law.variance[0]))
    return checks


def group(data, means, drift, matrix, row, local, noise, fraction, log_prior, weight):
    """Carry the test share of the local effect while retaining its full training covariance."""
    n = len(data.xy)
    require(means.shape == (len(drift), n) and row.shape == (matrix.shape[1],)
            and local.shape == (n+1, n+1) and np.allclose(np.diag(local), 1., rtol=0., atol=1.e-12)
            and np.allclose(local, local.T, rtol=0., atol=1.e-12), "Bad covariance block")
    require(0. <= fraction < 1. and noise > 0. and weight > 0. and np.isfinite(log_prior).all()
            and abs(logsumexp(log_prior)) < 1.e-12, "Invalid covariance or prior")
    nu = float(noise*np.sqrt(1.-fraction))
    f = fraction*noise*noise
    signal = matrix@matrix.T + f*local[:n, :n]
    x = np.column_stack((matrix, np.sqrt(f)*local[:n, n]))
    probe = np.r_[row, np.sqrt(f)][None, :]
    prior = float(np.log(weight))
    law = conditional(data, means, signal, nu, log_prior, x, probe, drift[:, None], prior)
    combined = np.vstack((matrix, row))
    joint = combined@combined.T + fraction*noise**2*local
    k = joint[:n, :n]+np.diag((1.-fraction)*noise**2+data.log_sd**2+1.e-9)
    checks = verify(data, means, drift, signal, k, joint[:n, n], joint[n, n], log_prior, prior, nu, law)
    panel = None
    if data.censored.any():
        r = np.tril(law.factor/law.factor.diagonal()[:, None], -1)
        panel = proposal(*law.limits(), r)
        checks.update({name: int(np.sum(panel.choice == i)) for i, name in enumerate(ANCHORS)})
    return Group(law, panel, nu, checks)


def shapes(continuation):
    """Independently reconstruct the positive archived three-branch shape weights."""
    prior = continuation.log_shape_prior
    require(len(geo.SHAPES) == 294 and prior.shape == (SHAPES,) and continuation.mode == "crosswind-polar",
            "Unsupported production shape geometry")
    probability = []
    for _, e, angle in geo.SHAPES:
        j = int(round(angle*8./np.pi)) % 16
        v = continuation.upwind_variance[j]
        main = 1./(24.*(16. if e else 1.)*(1.+v))
        probability.append((main, .5*v*main, .5*v*main))
    p = np.array(probability).T.ravel()
    require((p > 0.).all(), "Unexpected inactive branch")
    np.testing.assert_allclose(prior, np.log(p), rtol=0., atol=1.e-12)
    return prior


def catalogue(training, target, reference):
    """The continuation is fitted before likelihood canonicalization in production."""
    axis = reference["axis"]
    continuation = geo.Continuation.from_training("crosswind-polar", training.xy, axis, training.xy)
    require(continuation.mode == reference["mode"]
            and continuation.inner_radius_km == reference["inner_radius_km"]
            and list(continuation.upwind_variance) == reference["upwind_variance"]
            and reference["support"] == 0. and reference["columns"] == 120,
            "Changed training continuation")
    prior = shapes(continuation)
    require((len(geo.SCALES), len(GEOMETRIES), len(geo.NOISES), len(ARCHIVES)) == (4, 4, 4, 4)
            and abs(sum(v for _, _, v in ARCHIVES)-1.) < 1.e-12, "Unexpected covariance roster")
    data = training.canonical()
    both = np.vstack((data.xy, np.asarray(target).reshape(1, 2)))
    physical = both*[1./axis, axis]
    kernels = {length: geo.local_kernel(physical, physical, length) for _, length, _ in ARCHIVES}
    for scale in geo.SCALES:
        means = geo.transported_mean(data.xy, axis, scale, continuation)
        drift = geo.transported_mean(both[-1:], axis, scale, continuation)[:, 0]
        whole = geo.transported_mean(both, axis, scale, continuation)
        moment_error(np.column_stack((means, drift)), whole)
        for amplitude, power in GEOMETRIES:
            params = (axis, scale, amplitude, power, "wrapped", continuation)
            matrix = geo.basis(data.xy, *params)
            row = geo.basis(both[-1:], *params)[0]
            require(matrix.shape == (len(data.xy), 120), "Unexpected covariance dimension")
            moment_error(np.vstack((matrix, row)), geo.basis(both, *params))
            for noise, (fraction, length, weight) in product(geo.NOISES, ARCHIVES):
                g = group(data, means, drift, matrix, row, kernels[length],
                          noise, fraction, prior, weight)
                g.checks.update(scale=scale, amplitude=amplitude, power=power, noise=noise,
                                fraction=fraction, length=length, prior=weight,
                                order=" ".join(map(str, data.row_ids[data.censored][g.law.order])))
                yield g
