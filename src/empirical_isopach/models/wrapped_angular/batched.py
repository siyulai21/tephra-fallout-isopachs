"""Grouped evaluation of the wrapped model's screened component proposals.

Shapes in a covariance group share the conditional event factor. Each has its
own event offsets, damped updates and stopping iteration. The public function
restores the supplied order before any posterior weighting or sampling.
"""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpotrs

from ...core.conditioning import condition
from ...core.likelihood import censored_terms
from .conditioning import BedConditioner


def _geometry(factor):
    """Use the scalar conditioner's eigenspace after conditioning on exact beds."""
    gram = factor @ factor.T
    values, vectors = np.linalg.eigh((gram + gram.T) / 2)
    active = np.flatnonzero(values > max(1e-14, values.max(initial=0.0) * 1e-12))[::-1]
    root = np.sqrt(values[active])
    design = vectors[:, active] * root
    completion = (factor.T @ vectors[:, active]) / root
    return design, completion


def _gaussian(precision, linear):
    """Solve each Gaussian system with the LAPACK routine underlying cho_solve."""
    chol = np.linalg.cholesky(precision)
    identity = np.eye(chol.shape[-1])
    cov = np.empty_like(precision)
    for j, lower in enumerate(chol):
        cov[j], info = dpotrs(lower, identity, lower=True)
        if info:
            raise ArithmeticError(f"Conditional Gaussian solve failed with LAPACK info {info}")
    mean = (cov @ linear[..., None])[..., 0]
    logdet = np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    return mean, cov, logdet


def _proposals(factor, offsets, events, noise, geometry):
    """Run expectation propagation on remaining event rows with a standard normal prior."""
    design, completion = geometry
    rank = design.shape[1]
    if rank == 0:
        return [condition(factor, offset, events, noise) for offset in offsets]

    sd = np.hypot(events.log_sd, noise)
    target = events.log_value - offsets
    hi = events.interval_log_upper - offsets
    indices = np.arange(len(offsets))
    results = [None] * len(indices)
    tau, eta, cs = np.zeros((3, *target.shape))
    identity = np.eye(rank)
    for iteration in range(64):
        linear = (design.T @ eta[..., None])[..., 0]
        precision = identity + (design.T * tau[:, None, :]) @ design
        mean_z, cov_z, logdet = _gaussian(precision, linear)
        mu = (design @ mean_z[..., None])[..., 0]
        variance = np.maximum(1e-10, np.sum((design @ cov_z) * design, axis=-1))
        cavity = 1.0 / np.maximum(1e-10, 1.0 / variance - tau)
        center = cavity * (mu / variance - eta)
        loss, derivative, curvature = censored_terms(
            center, target[indices], np.sqrt(cavity + sd**2), events.lower_censored, hi[indices]
        )
        denominator = np.maximum(1e-10, 1 - cavity * curvature)
        proposed = curvature / denominator
        natural = (center * curvature - derivative) / denominator
        constant = (
            -loss
            - 0.5 * np.log(denominator)
            - 0.5 * ((center - cavity * derivative) ** 2 / (cavity * denominator) - center**2 / cavity)
        )
        residual = np.maximum.reduce([
            np.max(np.abs(new - old) / (1 + np.abs(new)), axis=1)
            for new, old in ((proposed, tau), (natural, eta), (constant, cs))
        ])
        done = (residual < 3e-6) | (iteration == 63)
        # Save the natural parameters of the stopping iteration before damping.
        # Only fields used by the wrapped correction and diagnostics are needed.
        for j in np.flatnonzero(done):
            i = indices[j]
            cov = np.eye(factor.shape[1]) + completion @ (cov_z[j] - identity) @ completion.T
            results[i] = dict(
                X=factor,
                mean=completion @ mean_z[j],
                cov=(cov + cov.T) / 2,
                sd=sd,
                target=target[i],
                hi=hi[i],
                lower=events.lower_censored,
                tau=tau[j].copy(),
                eta=eta[j].copy(),
                cs=cs[j].copy(),
                logz=float(cs[j].sum() + 0.5 * linear[j] @ mean_z[j] - logdet[j]),
                ep_residual=float(residual[j]),
                iterations=iteration + 1,
            )
        if done.all():
            break
        keep = ~done
        indices = indices[keep]
        tau = tau[keep] + 0.55 * (proposed[keep] - tau[keep])
        eta = eta[keep] + 0.55 * (natural[keep] - eta[keep])
        cs = cs[keep] + 0.55 * (constant[keep] - cs[keep])
    return results


def _group_states(data, events, group, shapes):
    """Build the conditional event factor once. Keep the scalar point solves."""
    exact, bound = ~data.censored, data.censored
    noise = group.independent
    kernel = group.gram + np.eye(len(exact)) * 1.0e-9
    cov = kernel[np.ix_(exact, exact)] + np.diag(noise**2 + data.log_sd[exact] ** 2)
    chol = np.linalg.cholesky(cov)
    projection = solve_triangular(chol, kernel[np.ix_(exact, bound)], lower=True)
    remaining = kernel[np.ix_(bound, bound)] - projection.T @ projection
    count = int(bound.sum())
    factor = np.linalg.cholesky(0.5 * (remaining + remaining.T) + np.eye(count) * 1.0e-11)
    geometry = _geometry(factor)
    logdet = np.log(chol.diagonal()).sum()
    normalizer = 0.5 * exact.sum() * np.log(2 * np.pi)
    # Bound the size of a single stacked covariance array for large surveys.
    block = max(1, min(32, 1_000_000 // (count * count)))
    for start in range(0, len(shapes), block):
        selected = shapes[start : start + block]
        means = np.empty((len(selected), count))
        evidence = np.empty(len(selected))
        for i, shape in enumerate(selected):
            offset = group.mean[shape]
            residual = solve_triangular(chol, data.log_value[exact] - offset[exact], lower=True)
            evidence[i] = -0.5 * residual @ residual - logdet - normalizer
            means[i] = offset[bound] + residual @ projection
        proposals = _proposals(factor, means, events, noise, geometry)
        for logz, mean, state in zip(evidence, means, proposals, strict=True):
            yield dict(
                logz=float(logz + state["logz"]),
                ep_residual=state["ep_residual"],
                bound_state=state,
                conditional_mean=mean,
            )


def evaluate_selected(data, groups, order, score_shape):
    """Return (group ID, shape ID, state) for every supplied flat screen index."""
    group_ids, shape_ids = np.unravel_index(order, score_shape)
    scalar = BedConditioner(data)
    if data.censored.sum() <= 1:
        return [
            (g, j, scalar.evaluate(g, groups[g].gram, groups[g].mean[j], groups[g].independent))
            for g, j in zip(group_ids, shape_ids, strict=True)
        ]
    parts = [None] * len(order)
    for gid in np.unique(group_ids):
        positions = np.flatnonzero(group_ids == gid)
        group = groups[gid]
        shapes = shape_ids[positions]
        if len(positions) == 1:
            state = scalar.evaluate(gid, group.gram, group.mean[shapes[0]], group.independent)
            parts[positions[0]] = gid, shapes[0], state
        else:
            states = _group_states(data, scalar.events, group, shapes)
            for i, j, state in zip(positions, shapes, states, strict=True):
                parts[i] = gid, j, state
    return parts
