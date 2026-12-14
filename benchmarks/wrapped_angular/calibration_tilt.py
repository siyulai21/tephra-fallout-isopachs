"""Sequential Gaussian simulation with a component-specific bound on each importance weight."""

from dataclasses import dataclass

import numpy as np
from scipy.special import erf, log_ndtr, logsumexp, ndtri_exp

from src.empirical_isopach.core.likelihood import interval_log_probability
from src.empirical_isopach.models.wrapped_angular.regional import screen
from .calibration_events import candidate_groups, gaussian_block
from .calibration_receipts import require

SLACK = 1.e-7
ANCHORS = ("untilted", "zero", "sequential")


def log_mass(a, b):
    """One upper or finite interval per coordinate, standardized by the Cholesky diagonal."""
    a, b = np.broadcast_arrays(a, b)
    result = log_ndtr(b)
    interval = np.isfinite(a)
    if interval.any():
        result[interval] = interval_log_probability(a[interval], b[interval])
    return result


def log_mass_mean(a, b):
    """Truncated standard-normal mass on a log scale and its conditional first moment."""
    mass = log_mass(a, b)
    left, right = -.5*a*a, -.5*b*b
    factor = np.exp(np.maximum(left, right) - .5*np.log(2.*np.pi) - mass)
    mean = np.sign(right-left) * np.expm1(-np.abs(left-right)) * factor
    return mass, mean


def truncated_draw(a, b, u):
    """Sample a truncated standard normal by inversion, reflecting right-tail intervals."""
    require(((u > 0.) & (u < 1.)).all(), "Uniform variate at an endpoint")
    reflect = a > 0.
    lo, hi = np.where(reflect, -b, a), np.where(reflect, -a, b)
    logcdf = np.logaddexp(log_ndtr(lo) + np.log1p(-u), log_ndtr(hi) + np.log(u))
    z = ndtri_exp(logcdf)
    return np.where(reflect, -z, z)


def anchor(a, b, r):
    x = np.empty_like(b)
    for i in range(len(r)):
        shift = x[:, :i] @ r[i, :i]
        _, x[:, i] = log_mass_mean(a[:, i]-shift, b[:, i]-shift)
    return x


def tangent(a, b, r, x):
    """Solve eta = R' h(R x + eta) exactly by backward substitution."""
    eta = np.zeros_like(x)
    total = np.zeros(len(x))
    for i in reversed(range(len(r))):
        shift = x[:, :i] @ r[i, :i] + eta[:, i]
        mass, h = log_mass_mean(a[:, i]-shift, b[:, i]-shift)
        total += mass
        eta[:, :i] += h[:, None]*r[i, :i]
    upper = total + np.sum(eta*(.5*eta-x), axis=1)
    return eta, upper


@dataclass
class Proposal:
    a: np.ndarray
    b: np.ndarray
    r: np.ndarray
    eta: np.ndarray
    log_upper: np.ndarray
    choice: np.ndarray


def proposal(a, b, r):
    """Select a proposal only together with its own log envelope."""
    require(a.shape == b.shape and a.ndim == 2 and r.shape == (a.shape[1],)*2
            and (a < b).all() and np.isfinite(b).all() and np.isfinite(r).all()
            and np.all(np.triu(r) == 0.), "Invalid Gaussian event")
    eta = np.zeros_like(b)
    choice = np.zeros(len(b), int)
    maximum = np.log(erf((b[:, 1:]-a[:, 1:]) / np.sqrt(8.))).sum(axis=1)
    upper = log_mass(a[:, 0], b[:, 0]) + maximum
    for j, x in enumerate((np.zeros_like(b), anchor(a, b, r)), start=1):
        tilt, bound = tangent(a, b, r, x)
        require(np.isfinite(bound).all() and np.isfinite(tilt).all(), "Nonfinite tilt")
        use = bound < upper
        choice[use] = j
        eta[use] = tilt[use]
        upper[use] = bound[use]
    require(np.isfinite(upper).all(), "Nonfinite envelope")
    return Proposal(a, b, r, eta, upper+SLACK, choice)


def simulate(panel, rows, u):
    """Log importance weight divided by the accompanying bound for each selected row."""
    eta = panel.eta[rows]
    z = np.empty_like(eta)
    require(z.shape == u.shape, "Different uniform array and sample size")
    logw = np.zeros(len(rows))
    for i in range(len(panel.r)):
        shift = z[:, :i] @ panel.r[i, :i] + eta[:, i]
        lo = panel.a[rows, i] - shift
        hi = panel.b[rows, i] - shift
        z[:, i] = eta[:, i] + truncated_draw(lo, hi, u[:, i])
        logw += log_mass(lo, hi)
    logw += np.sum(eta*(.5*eta-z), axis=1)
    residual = logw - panel.log_upper[rows]
    require(np.isfinite(residual).all() and residual.max() <= 0., "Proposal bound exceeded")
    return residual


def panels(data, latitude, mode):
    """Use the original screen to select S, changing event order only for joint integration."""
    data = data.canonical()
    selected = data.censored
    require(selected.any() and not selected.all(), "Expected both point and event observations")
    values = data.log_value[selected]
    lo = np.where(data.interval[selected], values, -np.inf)
    hi = np.where(data.interval[selected], data.interval_log_upper[selected], values)
    ids = data.row_ids[selected]
    for means, signal, independent, prior, weight, effective in candidate_groups(data, latitude, mode):
        exact, mu, cov, _ = gaussian_block(data, means, signal, independent)
        original = screen(data, means, signal, independent)
        point = exact + prior + np.log(weight)
        sd = np.sqrt(np.diag(cov))
        lp = log_mass((lo-mu)/sd, (hi-mu)/sd)
        np.testing.assert_allclose(exact+lp.sum(axis=1), original, atol=2e-9, rtol=2e-11)
        order = np.lexsort((ids, logsumexp(point[:, None]+lp, axis=0)))
        chol = np.linalg.cholesky(cov[np.ix_(order, order)])
        scale = np.diag(chol)
        r = np.tril(chol / scale[:, None], -1)
        block = proposal((lo[order]-mu[:, order])/scale, (hi[order]-mu[:, order])/scale, r)
        yield point, original + prior + np.log(weight), lp, block, effective
