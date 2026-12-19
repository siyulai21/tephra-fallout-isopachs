"""Condition log-Gaussian components on partial readings and positive sums.

The allocation variables are log ratios to the first unmeasured component
at each sum. The log-Jacobian is constant given the observations. See the
derivation and numerical limits in comparisons/phase-fields/novarupta.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import gammaincinv, logsumexp, ndtri
from scipy.stats import qmc


class Allocation:
    """Map ratios to training log components. Order at each site is T, W, E, H."""

    def __init__(self, obs):
        self.index = []
        base, pivot, ratio, blocks = [], [], [], []
        if not obs or not all(k >= 0 and np.isfinite(v) and v > 0 for k, v in obs.items()):
            raise ValueError("Require positive measured cm")
        for i in sorted({k // 4 for k in obs}):
            ids = range(4*i+1, 4*i+4)
            known = [k for k in ids if k in obs]
            for k in known:
                self.index.append(3*i + k % 4 - 1)
                base.append(np.log(obs[k]))
            if 4*i not in obs:
                continue
            residual = obs[4*i] - sum(obs[k] for k in known)
            if not residual > 0 or len(known) == 3:
                raise ValueError("Require a positive residual and at least one unknown layer")
            start = len(base)
            for k in ids:
                if k not in obs:
                    self.index.append(3*i + k % 4 - 1)
                    base.append(np.log(residual))
            if len(base) > start+1:
                blocks.append((slice(start, len(base)), slice(len(ratio), len(ratio)+len(base)-start-1)))
                for j in range(start+1, len(base)):
                    pivot.append(start)
                    ratio.append(j)
        self.base = np.array(base)
        self.pivot = np.asarray(pivot, int)
        self.ratio = np.asarray(ratio, int)
        self.blocks = blocks

    def logs(self, ratios):
        """One row per draw, with measured log components held fixed."""
        x = np.broadcast_to(self.base, (len(ratios), len(self.base))).copy()
        x[:, self.ratio] += ratios
        for fields, columns in self.blocks:
            x[:, fields] -= np.logaddexp.reduce(ratios[:, columns], axis=1, initial=0.)[:, None]
        return x

    def jacobian(self, x):
        """Derivative of the log components at one allocation."""
        j = np.eye(len(self.base))[:, self.ratio]
        for fields, columns in self.blocks:
            r = self.ratio[columns]
            j[fields, columns] -= np.exp(x[r] - self.base[r])
        return j


@dataclass
class Proposal:
    mode: np.ndarray
    scale: np.ndarray
    max_gradient: float
    mode_difference: float


class Conditional:
    """Training density and held-site Gaussian conditional for a given allocation."""

    def __init__(self, mean, covariance, obs, held):
        a = self.allocation = Allocation(obs)
        target = [3*i+j for i in held for j in range(3)]
        if not target or len(target) != len(set(target)) or set(target) & set(a.index):
            raise ValueError("Hold out all readings at distinct forecast sites")
        self.mean = mean[a.index]
        self.target = mean[target]
        factor = cho_factor(covariance[np.ix_(a.index, a.index)])
        self.precision = cho_solve(factor, np.eye(len(a.index)))
        cross = covariance[np.ix_(target, a.index)]
        self.coef = cho_solve(factor, cross.T).T
        self.chol = np.linalg.cholesky(covariance[np.ix_(target, target)] - self.coef @ cross.T)

    def objective(self, z):
        x = self.allocation.logs(z[None, :])[0]
        residual = x - self.mean
        grad = self.precision @ residual
        return .5 * (residual @ grad), self.allocation.jacobian(x).T @ grad

    def proposal(self):
        a = self.allocation
        start = self.mean[a.ratio] - self.mean[a.pivot]
        if not len(start):
            return Proposal(start, np.empty((0, 0)), 0., 0.)
        fits = [minimize(self.objective, z, method="BFGS", jac=True, options={"gtol": 1e-8, "maxiter": 500})
                for z in (start, np.zeros_like(start))]
        grad = max(np.abs(r.jac).max() for r in fits)
        if not all(np.isfinite(r.fun) and np.isfinite(r.jac).all() for r in fits) or grad > 1.e-5:
            raise ArithmeticError("Check convergence at both starts")
        mode = min(fits, key=lambda r: r.fun).x
        x = a.logs(mode[None, :])[0]
        j = a.jacobian(x)
        gn = j.T @ self.precision @ j
        # Two starts can coincide at a saddle. The exact Hessian also has
        # a log-sum-exp curvature term from every residual allocation.
        hessian = gn.copy()
        score = self.precision @ (x - self.mean)
        for fields, columns in a.blocks:
            r = a.ratio[columns]
            shares = np.exp(x[r] - a.base[r])
            hessian[columns, columns] -= score[fields].sum() * (np.diag(shares) - np.outer(shares, shares))
        if np.linalg.eigvalsh(hessian).min() <= 0.:
            raise ArithmeticError("Require positive curvature at the proposed mode")
        scale = np.linalg.cholesky(np.linalg.inv(gn))
        return Proposal(mode, scale, grad, max(abs(fits[0].x - fits[1].x)))

    def draw(self, proposal, normal, divisor=None, *, include_depth=False):
        """For a multivariate t(8) divide each row by a common sqrt(chi-square / 8)."""
        d = len(proposal.mode)
        eps = normal[:, :d]
        if divisor is not None:
            eps = eps / divisor[:, None]
        z = proposal.mode + eps @ proposal.scale.T
        offset = self.allocation.logs(z) - self.mean
        # Drop normalization constants common to all draws at this fold.
        r2 = (eps**2).sum(axis=1)
        penalty = .5*r2 if divisor is None else .5*(8+d)*np.log1p(r2/8.)
        log_weight = penalty - .5*(offset * (offset @ self.precision)).sum(axis=1)
        location = self.target + offset @ self.coef.T
        pred = location + normal[:, d:] @ self.chol.T
        parts = pred.reshape(len(pred), -1, 3)
        values = np.concatenate((logsumexp(parts, axis=2, keepdims=True), parts), axis=2)
        if include_depth:
            # Integrate the held Gaussian exactly for arithmetic depth. The remaining
            # variation is over the unknown allocations at the training sites.
            log_depth = location + .5 * np.sum(self.chol**2, axis=1)
            return log_weight, values, log_depth.reshape(len(pred), -1, 3)
        return log_weight, values

    def sequence(self, proposal, seed, block=8192, *, student=False, include_depth=False):
        """Yield cumulative estimates, ESS fraction and largest normalized weight."""
        dimensions = len(proposal.mode)+len(self.target)
        sobol = qmc.Sobol(dimensions + int(student), scramble=True, seed=seed)
        count = 0
        top, mass, square, weighted = -np.inf, 0., 0., 0.
        log_sum = -np.inf
        while True:
            u = np.clip(sobol.random(block), 1e-15, 1.-1e-15)
            divisor = np.sqrt(gammaincinv(4., u[:, -1])/4.) if student else None
            logw, values, *extra = self.draw(proposal, ndtri(u[:, :dimensions]), divisor,
                                             include_depth=include_depth)
            level = max(top, logw.max())
            scale = np.exp(top - level)
            w = np.exp(logw - level)
            count += block
            mass = mass*scale + w.sum()
            square = square*scale**2 + w @ w
            weighted = weighted*scale + np.einsum("i,ijk->jk", w, values)
            top = level
            result = (weighted / mass, mass**2 / (square*count), 1. / mass)
            if include_depth:
                batch = logsumexp(extra[0] + logw[:, None, None], axis=0)
                log_sum = np.logaddexp(log_sum, batch)
                yield (*result, log_sum - top - np.log(mass))
            else:
                yield result


@dataclass(frozen=True)
class IntegrationCheck:
    samples: int
    ratios: int
    max_gradient: float
    max_mode_change: float
    ess_fraction_min: float
    weight_max: float
    spread: float
    change: float | None
    passed: bool
    depth_spread: float
    depth_change: float | None
    depth_passed: bool


@dataclass(frozen=True)
class LayerForecast:
    """Target rows in original order, columns total, remainder, first marker, second marker.

    mean_log_cm contains expectations of natural logs. mean_cm contains the
    additive arithmetic expectations or None if that separate check failed.
    The checks describe numerical variation, not field uncertainty.
    """
    target_indices: np.ndarray
    mean_log_cm: np.ndarray
    mean_cm: np.ndarray | None
    checks: tuple[IntegrationCheck, ...]


def _integrate(model, targets, seed):
    fit = model.proposal()
    streams = [model.sequence(fit, seed+i, student=True, include_depth=True) for i in range(4)]
    checks = []
    previous = previous_depth = None
    for step in range(1, 65):
        values = [next(stream) for stream in streams]
        if step not in (1, 4, 16, 64):
            continue
        logs, ess, peak, depth = map(np.asarray, zip(*values, strict=True))
        if not all(np.isfinite(a).all() for a in (logs, ess, peak, depth)):
            raise ArithmeticError("Nonfinite integration result")
        estimate = logs.mean(axis=0)
        if np.any(logsumexp(estimate[:, 1:], axis=1) - estimate[:, 0] > 1.e-10):
            raise ArithmeticError("Inconsistent component and total log means")
        # Each scramble normalizes its own weights. Combine arithmetic means
        # in log space, including the total in the numerical comparison.
        depth = np.concatenate((logsumexp(depth, axis=2, keepdims=True), depth), axis=2)
        log_mean_depth = logsumexp(depth, axis=0) - np.log(len(streams))
        spread = np.ptp(logs, axis=0).max()
        depth_spread = np.ptp(depth, axis=0).max()
        change = None if previous is None else np.max(abs(estimate - previous))
        depth_change = None if previous_depth is None else np.max(abs(log_mean_depth - previous_depth))
        stable = ess.min() >= .02 and peak.max() < .01
        passed = bool(stable and change is not None and change <= .01 and spread <= .02)
        depth_passed = bool(stable and depth_change is not None and depth_change <= .01 and depth_spread <= .02)
        checks.append(IntegrationCheck(step*8192, len(fit.mode), fit.max_gradient, fit.mode_difference,
                                       ess.min(), peak.max(), spread, change, passed,
                                       depth_spread, depth_change, depth_passed))
        if passed:
            means = None
            if depth_passed:
                with np.errstate(over="raise", under="raise"):
                    parts = np.exp(log_mean_depth[:, 1:])
                    means = np.column_stack((parts.sum(axis=1), parts))
            return LayerForecast(targets, estimate, means, tuple(checks))
        previous, previous_depth = estimate, log_mean_depth
    raise ArithmeticError(f"Unresolved allocation integral at final checkpoint {checks[-1]}")


def predict_layers(distance_km, bearing_deg, observations_cm, *, correlation=.5, length_km=8.,
                   medians_cm=(100., 6., 8.), slopes=(-1.5, 0., 0.), log_sd=(1.5, .65, .65),
                   seed=20261223):
    """Experimental prediction at unobserved sites from totals or named layers.

    Supply equally long vectors of vent distances and bearings clockwise from
    north. Supply an N by 4 array with columns total, remainder, first marker,
    second marker in cm. Each all-NaN row requests a prediction. At a training
    site, enter each measured quantity once. Leave missing cells NaN. If all
    three components are known, omit their redundant total. Do not pass bounds
    or encode absence as zero. For a holdout remove the site's other readings
    and omit any buffer sites before calling.

    The three component log means vary as log(medians_cm) + slopes*log((r+1)/11).
    Each marker shares the specified correlation with the remainder and has
    independent residual variation given that field. The stationary part of
    the spatial kernel has Gaussian length length_km. The working defaults
    reproduce the Novarupta development study. They require independent checks
    before use at another eruption. No hyperparameters are learned.

    Returns LayerForecast. The Student integration must pass all log-forecast
    screens or raises ArithmeticError. Assess arithmetic means separately.
    Dense covariance and joint prediction are intended for small sets of sites.
    """
    r, bearing, data = (np.asarray(v, dtype=float) for v in (distance_km, bearing_deg, observations_cm))
    if (r.ndim != 1 or bearing.shape != r.shape or data.shape != (len(r), 4)
            or not np.isfinite(r).all() or not np.isfinite(bearing).all() or np.any(r <= 0)):
        raise ValueError("Use positive distances, finite bearings and four thickness columns per site")
    if len(set(zip(r, bearing % 360.))) != len(r):
        raise ValueError("Combine readings at a single position into one row")
    if np.any(np.isinf(data) | (data <= 0.)):
        raise ValueError("Measurements must be positive or missing")
    obs = {i: v for i, v in enumerate(data.ravel()) if np.isfinite(v)}
    targets = np.flatnonzero(np.isnan(data).all(axis=1))
    if not obs or not len(targets):
        raise ValueError("Require training data and at least one all-missing target row")

    center, trend, sd = (np.asarray(v, dtype=float) for v in (medians_cm, slopes, log_sd))
    if (any(v.shape != (3,) or not np.isfinite(v).all() for v in (center, trend, sd))
            or np.any(center <= 0.) or np.any(sd <= 0.) or not -1 < correlation < 1
            or not np.isfinite(length_km) or length_km <= 0):
        raise ValueError("Check three component priors, correlation and spatial length")
    angle = np.radians(bearing)
    direction = np.stack([np.sin(angle), np.cos(angle)], axis=1)
    xy = r[:, None] * direction
    k = (.15 + .25 * (direction @ direction.T) + .20 * np.eye(len(r))
         + .40 * np.exp(-.5 * (cdist(xy, xy) / length_km)**2))
    mu = np.log(center) + np.log((1 + r[:, None])/11.) * trend
    rho = correlation
    c = np.outer(sd, sd) * np.array([[1., rho, rho], [rho, 1., rho**2], [rho, rho**2, 1.]])
    return _integrate(Conditional(mu.ravel(), np.kron(k, c), obs, targets), targets, seed)
