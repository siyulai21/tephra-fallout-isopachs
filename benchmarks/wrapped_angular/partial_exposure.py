"""Experimental partial-bed reporting laws. This module cannot publish catalogue fits.

See comparisons/wrapped-angular-covariance/partial-exposure/PLAN.md. An
exponential tilt of the joint law of bounded *readings* changes their marginal
likelihood, not the conditional field once the complete readings are known.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.likelihood import normal_log_event
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.batched import evaluate_selected
from src.empirical_isopach.models.wrapped_angular.conditioning import correction
from src.empirical_isopach.models.wrapped_angular.field import Deposit, RegionalField
from src.empirical_isopach.models.wrapped_angular.geometry import (
    NOISES,
    SCALES,
    Continuation,
    basis,
    local_kernel,
    transported_mean,
)
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES, Group, Posterior

LAWS = {"point": None, "threshold": 0.0, "uniform": 1.0, "high": 3.0}


def tilt(means, covariance, events, rate):
    """Return mean shift and log factor, including the density constant.

    Use a vector of marginal variances for the preliminary screen, or the
    entire covariance matrix for the correlated likelihood and completion.
    """
    if not np.isfinite(rate) or rate < 0.0:
        raise ValueError("A fraction rate must be finite and nonnegative")
    if not events.censored.all():
        raise ValueError("Condition on exact points before tilting the remaining events")
    partial = events.lower_censored & ~events.interval
    t = rate * partial
    c = np.asarray(covariance)
    if c.shape not in {(len(t),), (len(t), len(t))}:
        raise ValueError("Covariance must match the event vector")
    shift = -(c * t if c.ndim == 1 else c @ t)
    factor = (events.log_value - means - 0.5 * shift) @ t
    if rate > 0.0:
        factor = factor + partial.sum() * np.log(rate)
    return shift, factor


def condition_points(data, group):
    """Point log likelihood, conditional mean and full conditional covariance."""
    means = group.mean
    bound = data.censored
    exact = ~bound
    cov = group.gram + np.diag(group.independent**2 + data.log_sd**2 + 1.0e-9)
    if not exact.any():
        return np.zeros(len(means)), means, cov
    chol = np.linalg.cholesky(cov[np.ix_(exact, exact)])
    residual = solve_triangular(chol, (data.log_value[exact] - means[:, exact]).T, lower=True)
    score = (
        -0.5 * (residual**2).sum(axis=0)
        - np.log(chol.diagonal()).sum()
        - 0.5 * exact.sum() * np.log(2 * np.pi)
    )
    projection = solve_triangular(chol, cov[np.ix_(exact, bound)], lower=True)
    conditional = means[:, bound] + residual.T @ projection
    remainder = cov[np.ix_(bound, bound)] - projection.T @ projection
    return score, conditional, 0.5 * (remainder + remainder.T)


def preliminary(data, events, group, rate):
    point, mu, cov = condition_points(data, group)
    var = np.maximum(np.diag(cov), 1.0e-12)
    shift, factor = tilt(mu, var, events, rate)
    event_log = normal_log_event(
        events.log_value,
        mu + shift,
        np.sqrt(var),
        events.censored,
        events.lower_censored,
        events.interval_log_upper,
    )
    return point + factor + event_log.sum(axis=1)


def tilted_selection(data, events, groups, order, shape, rate):
    """Process one group at a time to avoid storing every shifted mean table."""
    group_ids, shape_ids = np.unravel_index(order, shape)
    parts = [None] * len(order)
    for gid in np.unique(group_ids):
        positions = np.flatnonzero(group_ids == gid)
        group = groups[gid]
        _, mu, cov = condition_points(data, group)
        # The joint solver uses this same extra regularization on the
        # conditional event factor. Reported SD is already included in cov.
        cov += 1.0e-11 * np.eye(len(cov))
        shift, factor = tilt(mu, cov, events, rate)
        means = group.mean.copy()
        means[:, data.censored] += shift
        shifted = group._replace(mean=means)
        states = evaluate_selected(data, [shifted], shape_ids[positions], (1, shape[1]))
        for pos, (_, j, state) in zip(positions, states, strict=True):
            state["logz"] += float(factor[j])
            parts[pos] = (gid, j, state)
    return parts


def groups_for(data, axis, geometry):
    metric = data.xy * [1.0 / axis, axis]
    local = {length: local_kernel(metric, metric, length) for f, length, _ in ARCHIVES if f}
    for scale in SCALES:
        means = transported_mean(data.xy, axis, scale, geometry)
        for amplitude, power in GEOMETRIES:
            b = basis(data.xy, axis, scale, amplitude, power, "wrapped", geometry)
            signal = b @ b.T
            for n in NOISES:
                for f, length, prior in ARCHIVES:
                    gram = signal + f * n * n * local[length] if f else signal
                    yield Group(
                        scale, amplitude, power, n, f, length, means, b, gram, prior, n * np.sqrt(1 - f)
                    )


@dataclass
class Proposal:
    axis: float
    data: object
    groups: dict
    parts: list
    weights: np.ndarray
    detail: dict


def build(data, axis, geometry, rate):
    """Keep the established screen size and post-refinement cutoff."""
    data = data.canonical()
    events = data.subset(data.censored)
    if not np.any(events.lower_censored & ~events.interval):
        raise ValueError("No lower-only observation in the proposed partial-bed fit")
    groups = list(groups_for(data, axis, geometry))
    prior = geometry.log_shape_prior
    table = np.array([preliminary(data, events, g, rate) + prior + np.log(g.prior) for g in groups])
    weights = np.exp(table.ravel() - logsumexp(table))
    order = np.argsort(-weights)
    count = min(len(order), max(96, 1 + np.searchsorted(weights[order].cumsum(), 0.99999)))
    parts = tilted_selection(data, events, groups, order[:count], table.shape, rate)
    scores = np.array([state["logz"] + np.log(groups[g].prior) + prior[j] for g, j, state in parts])
    probability = np.exp(scores - logsumexp(scores))
    keep = probability > 1.0e-8
    retained = [part for part, ok in zip(parts, keep, strict=True) if ok]
    if not retained or not np.isfinite(scores).all():
        raise ArithmeticError("Unusable tilted likelihood")
    detail = dict(
        proposed=table.size,
        refined=int(count),
        retained=len(retained),
        screen_mass_retained=float(weights[order[:count]].sum()),
        max_ep_residual=float(max(z[2]["ep_residual"] for z in retained)),
    )
    # Unshifted means are essential here. Each completed reading in the
    # correction already contains its shift in state["conditional_mean"].
    return Proposal(
        axis,
        data,
        {int(g): groups[g] for g, _, _ in retained},
        retained,
        probability[keep] / probability[keep].sum(),
        detail,
    )


def finish(source, geometry, power=12):
    runs = [correction(source, power, seed) for seed in (176989, 817849)]
    receipts = [r[2] for r in runs]
    z = np.array([r["log_evidence_correction"] for r in receipts])
    pools = np.exp(z - logsumexp(z))
    weights = np.concatenate([w * run[1] for w, run in zip(pools, runs, strict=True)])
    if not np.isfinite(weights).all() or (weights <= 0.0).any():
        raise ArithmeticError("Invalid importance weights in partial exposure comparison")
    posterior = Posterior(
        source.axis,
        source.data,
        source.groups,
        [p for r in runs for p in r[0]],
        weights,
        dict(**source.detail, corrections=receipts),
        "wrapped",
        geometry,
    )
    posterior._prepare()
    return posterior


def posterior_for(data, latitude, mode, law, power=12):
    """For beta fractions condition the unchanged field on completed readings."""
    rate = LAWS[law]
    if (data.lower_censored & ~data.interval).any():
        raise ValueError("Start from the signed point-policy fitting input")
    axis = EarthDomain.wgs84(latitude).axis_scale
    observed = data if rate is None else data.reported_bounds()
    geometry = Continuation.from_training(mode, data.xy, axis, data.xy)
    with using_numerics("accelerated"):
        if rate in (None, 0.0) or not data.reported_minimum.any():
            post = Posterior.fit(observed, latitude, power=power, covariance="wrapped", continuation=geometry)
        else:
            post = finish(build(observed, axis, geometry, rate), geometry, power)
        regional = RegionalField.from_fit(post)
        return Deposit(regional, None, regional.coherent()), post
