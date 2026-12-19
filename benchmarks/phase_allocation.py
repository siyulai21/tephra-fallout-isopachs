"""Condition log-Gaussian components on partial readings and positive sums.

The allocation variables are log ratios to the first unmeasured component
at each sum. The log-Jacobian is constant given the observations. See the
derivation and numerical limits in comparisons/phase-fields/novarupta.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtri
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
        j = a.jacobian(a.logs(mode[None, :])[0])
        scale = np.linalg.cholesky(np.linalg.inv(j.T @ self.precision @ j))
        return Proposal(mode, scale, grad, max(abs(fits[0].x - fits[1].x)))

    def draw(self, proposal, normal):
        d = len(proposal.mode)
        z = proposal.mode + normal[:, :d] @ proposal.scale.T
        offset = self.allocation.logs(z) - self.mean
        # Drop normalization constants common to all draws at this fold.
        log_weight = .5 * ((normal[:, :d]**2).sum(axis=1) - (offset * (offset @ self.precision)).sum(axis=1))
        pred = self.target + offset @ self.coef.T + normal[:, d:] @ self.chol.T
        parts = pred.reshape(len(pred), -1, 3)
        return log_weight, np.concatenate((logsumexp(parts, axis=2, keepdims=True), parts), axis=2)

    def sequence(self, proposal, seed, block=8192):
        """Yield cumulative estimates, ESS fraction and largest normalized weight."""
        sobol = qmc.Sobol(len(proposal.mode)+len(self.target), scramble=True, seed=seed)
        count = 0
        top, mass, square, weighted = -np.inf, 0., 0., 0.
        while True:
            u = sobol.random(block)
            logw, values = self.draw(proposal, ndtri(np.clip(u, 1e-15, 1.-1e-15)))
            level = max(top, logw.max())
            scale = np.exp(top - level)
            w = np.exp(logw - level)
            count += block
            mass = mass*scale + w.sum()
            square = square*scale**2 + w @ w
            weighted = weighted*scale + np.einsum("i,ijk->jk", w, values)
            top = level
            yield weighted / mass, mass**2 / (square*count), 1. / mass
