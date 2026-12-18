"""Forecast log total and log main/ash ratio. See comparisons/phase-fields/pollena/PLAN.md."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.special import expit, log_expit, log_ndtr, logsumexp, ndtri, ndtri_exp
from scipy.stats import qmc


def net(seed, power, dimension):
    sample = qmc.Sobol(dimension, scramble=True, seed=seed).random_base2(power)
    if not np.all((sample > 0) & (sample < 1)):
        raise ArithmeticError("Sobol endpoint")
    return sample


@dataclass
class Draws:
    total: np.ndarray
    ratio: np.ndarray | None
    weight: np.ndarray
    evidence: float = 0.
    branch_floor: float = 1.

    @property
    def efficiency(self):
        return min(self.branch_floor, 1. / (self.weight.size * (self.weight @ self.weight)))


def combine(ash, main):
    """One assignment for the survey, updated only by the training observations."""
    prob = expit(ash.evidence - main.evidence)
    return Draws(np.vstack([ash.total, main.total]), np.vstack([ash.ratio, main.ratio]),
                 np.r_[prob * ash.weight, (1-prob) * main.weight],
                 np.logaddexp(ash.evidence, main.evidence) - np.log(2.),
                 min(ash.efficiency, main.efficiency)), prob


def processes(xy, sign=-1, scale=1.):
    r = np.linalg.norm(xy, axis=1)
    h = np.log((5.+r)/20.)
    d = xy/(5.+r[:, None])
    smooth = np.exp(-cdist(xy, xy, "sqeuclidean")/72.)
    eye = np.eye(len(r))
    u = (np.log(30.)-1.25*h,
         .7**2 + .45**2*np.outer(h, h) + .8**2*(d @ d.T) + .55**2*smooth + .28**2*eye)
    z = (np.log(4.)+sign*.8*h, scale**2*(.6**2 + .9**2*smooth + .6**2*eye))
    return u, z


class Conditional:
    """Whiten a Gaussian training vector and predict individual remaining readings."""

    def __init__(self, process, n):
        mean, cov = process
        self.mean = mean[:n]
        self.rest = mean[n:]
        self.lower = cholesky(cov[:n, :n], lower=True)
        self.white = solve_triangular(self.lower, np.eye(n), lower=True)
        self.constant = -.5*n*np.log(2*np.pi) - np.log(self.lower.diagonal()).sum()
        self.cross = self.white @ cov[:n, n:]
        self.sd = np.sqrt(cov.diagonal()[n:] - (self.cross**2).sum(axis=0))

    def residual(self, x):
        return (x - self.mean) @ self.white.T

    def draw(self, residual, normal):
        # Reuse the same normal across sites for marginal scores only.
        return self.rest + residual @ self.cross + normal[:, None]*self.sd


def offset(law, m, z, unit):
    """Return observed log thickness minus U and its derivative in Z.

    unit = +1 for main alone, -1 for ash alone, 0 for a sum.
    """
    p = expit(z)
    if law == "fractions":
        value = np.where(unit == 1, log_expit(z), np.where(unit == -1, log_expit(-z), 0.))
        slope = np.where(unit == 1, 1.-p, np.where(unit == -1, -p, 0.))
    elif law == "joint":
        w = expit(m)
        ash = log_expit(-m) - w*(z-m)
        value = ash + np.where(unit == 1, z, np.where(unit == -1, 0., np.logaddexp(0., z)))
        slope = np.where(unit == 1, 1., np.where(unit == -1, 0., p)) - w
    else:
        raise ValueError(law)
    return value, slope


def integrate(law, u, z, y, unit, normal):
    """Importance integral over the log ratios missing at all training sites."""
    def residual(x):
        obs = y - offset(law, z.mean, x, unit)[0]
        return np.r_[z.residual(x), u.residual(obs)]

    def jacobian(x):
        slope = offset(law, z.mean, x, unit)[1]
        return np.vstack([z.white, -u.white*slope])

    fit = least_squares(residual, z.mean, jac=jacobian, gtol=1e-10, xtol=1e-12, ftol=1e-12)
    if not fit.success or fit.optimality > 1e-4:
        raise ArithmeticError(f"Check integration proposal, gradient {fit.optimality}")
    # Local linearization supplies a proposal only. Evaluate the nonlinear density below.
    upper = cholesky(fit.jac.T @ fit.jac)
    transform = solve_triangular(upper, np.eye(len(y)))
    if law == "fractions" and np.any(unit):
        # A visible component can approach the entire total. At that end the
        # linearized constraint is too strong, so retain some prior variance.
        transform = cholesky(.5*(transform @ transform.T + z.lower @ z.lower.T), lower=True)
    x = fit.x + normal @ transform.T
    rz = z.residual(x)
    ru = u.residual(y - offset(law, z.mean, x, unit)[0])
    log_w = .5*(normal**2 - rz**2 - ru**2).sum(axis=1)
    log_w += u.constant + z.constant + .5*len(y)*np.log(2*np.pi) + np.log(transform.diagonal()).sum()
    return ru, rz, log_w


def phases(xy, law, sign, scale, y, unit, known_ratio, seed, power):
    """xy contains training locations first, followed by withheld locations only."""
    n = len(y)
    u, z = (Conditional(g, n) for g in processes(xy, sign, scale))
    normals = ndtri(net(seed, power, n+2 if known_ratio is None else 2))
    if known_ratio is None:
        ru, rz, log_w = integrate(law, u, z, y, unit, normals[:, 2:])
    else:
        if np.any(unit != 0):
            raise ValueError("A training pair uses only total and log ratio")
        rz = z.residual(known_ratio)
        ru = u.residual(y - offset(law, z.mean, known_ratio, unit)[0])
        log_w = np.full(len(normals), u.constant + z.constant - .5*(ru@ru + rz@rz))
    forecast_z = z.draw(rz, normals[:, 0])
    forecast_u = u.draw(ru, normals[:, 1])
    total = forecast_u + offset(law, z.rest, forecast_z, 0)[0]
    norm = logsumexp(log_w)
    return Draws(total, forecast_z, np.exp(log_w-norm), norm-np.log(len(log_w)))


def cumulative(xy, y, bound, seed, power):
    """Condition on log points first, then integrate the lower orthant constraints."""
    n = len(y)
    order = np.r_[np.flatnonzero(~bound), np.flatnonzero(bound), np.arange(n, len(xy))]
    u = Conditional(processes(xy[order])[0], n)
    sample = net(seed, power, int(bound.sum())+1)
    residual = np.empty((len(sample), n))
    log_w = np.zeros(len(sample))
    for j, i in enumerate(order[:n]):
        a = (y[i] - u.mean[j] - residual[:, :j] @ u.lower[j, :j])/u.lower[j, j]
        if bound[i]:
            survival = log_ndtr(-a)
            log_w += survival
            residual[:, j] = -ndtri_exp(survival + np.log(sample[:, j-n]))
        else:
            residual[:, j] = a
    return Draws(u.draw(residual, ndtri(sample[:, 0])), None, np.exp(log_w-logsumexp(log_w)))


def score(values, weights, actual):
    """CRPS of the weighted empirical distribution, and its central 90% interval."""
    order = np.argsort(values)
    x, w = values[order], weights[order]
    cdf = np.cumsum(w)
    if (not np.isfinite(x).all() or not np.isfinite(w).all() or not np.isfinite(actual)
            or abs(cdf[-1]-1.) > 1e-9 or w.min() < 0.):
        raise ArithmeticError("Invalid forecast")
    crps = w @ (np.abs(x-actual) - x*(2*cdf-w-1))
    lo, med, hi = x[np.searchsorted(cdf, [.05, .5, .95])]
    return dict(crps=crps, low=lo, median=med, high=hi, error=med-actual,
                absolute=abs(med-actual), covered=int(lo <= actual <= hi))
