"""Isolated test of simultaneous EP proposals for shapes sharing a covariance.

The scalar implementation remains the reference. This experiment reuses its
screen, event derivatives, importance correction and posterior assembly. Only
the event geometry and EP updates are batched. Individual stopping masks retain
each shape's own damped fixed point.
"""

from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpotrs
from scipy.special import logsumexp

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.likelihood import censored_terms
from src.empirical_isopach.core.observations import Observations
from src.empirical_isopach.models.wrapped_angular import regional
from src.empirical_isopach.models.wrapped_angular.conditioning import (
    BedConditioner, correction, single_event,
)
from src.empirical_isopach.models.wrapped_angular.geometry import (
    Continuation, basis, local_kernel, transported_mean,
)


def geometry(x):
    """The event block has a standard normal prior and no remaining exact rows."""
    gram = x @ x.T
    values, vectors = np.linalg.eigh(.5*(gram+gram.T))
    chosen = np.flatnonzero(values > max(1.e-14, values.max(initial=0.)*1.e-12))[::-1]
    root = np.sqrt(values[chosen])
    return vectors[:, chosen]*root, (x.T @ vectors[:, chosen])/root


def gaussian_batch(precision, linear):
    """Solve independent positive systems with the lower factor used by cho_solve."""
    chol = np.linalg.cholesky(precision)
    identity = np.eye(chol.shape[-1])
    covariance = np.empty_like(precision)
    for j, factor in enumerate(chol):
        covariance[j], info = dpotrs(factor, identity, lower=True)
        if info:
            raise ArithmeticError(f"Gaussian solve failed with LAPACK info {info}")
    mean = (covariance @ linear[..., None])[..., 0]
    logdet = np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
    return mean, covariance, logdet


def propose(x, offsets, events, noise, factors):
    """Return the state consumed by the importance correction for one block."""
    design, recovery = factors
    rank = design.shape[1]
    if not rank:
        from src.empirical_isopach.core.conditioning import condition
        return [condition(x, v, events, noise) for v in offsets]
    sd = np.hypot(events.log_sd, noise)
    target = events.log_value-offsets
    hi = events.interval_log_upper-offsets
    active = np.arange(len(offsets))
    results = [None]*len(active)
    tau, eta, cs = np.zeros((3, *target.shape))
    identity = np.eye(rank)
    for iteration in range(64):
        linear = (design.T @ eta[..., None])[..., 0]
        precision = identity+(design.T*tau[:, None, :]) @ design
        mz, cz, logdet = gaussian_batch(precision, linear)
        mu = (design @ mz[..., None])[..., 0]
        variance = np.maximum(1.e-10, np.sum((design @ cz)*design, axis=-1))
        cavity = 1./np.maximum(1.e-10, 1./variance-tau)
        centre = cavity*(mu/variance-eta)
        loss, g, curvature = censored_terms(centre, target[active], np.sqrt(cavity+sd**2),
                                            events.lower_censored, hi[active])
        denom = np.maximum(1.e-10, 1.-cavity*curvature)
        proposed = curvature/denom
        natural = (centre*curvature-g)/denom
        factor = (-loss-.5*np.log(denom)
                  -.5*((centre-cavity*g)**2/(cavity*denom)-centre**2/cavity))
        residual = np.maximum.reduce([
            np.max(np.abs(new-old)/(1.+np.abs(new)), axis=1)
            for new, old in ((proposed, tau), (natural, eta), (factor, cs))
        ])
        done = (residual < 3.e-6) | (iteration == 63)
        # Use the natural parameters of this iteration before any damping.
        for i in np.flatnonzero(done):
            j = active[i]
            cov = np.eye(x.shape[1]) + recovery @ (cz[i]-identity) @ recovery.T
            logz = cs[i].sum()+.5*linear[i] @ mz[i]-logdet[i]
            results[j] = dict(X=x, lower=events.lower_censored, sd=sd, target=target[j], hi=hi[j],
                              mean=recovery @ mz[i], cov=.5*(cov+cov.T), logz=float(logz),
                              eta=eta[i], tau=tau[i], cs=cs[i], ep_residual=float(residual[i]),
                              iterations=iteration+1)
        if done.all():
            break
        keep = ~done
        active = active[keep]
        tau = tau[keep]+.55*(proposed[keep]-tau[keep])
        eta = eta[keep]+.55*(natural[keep]-eta[keep])
        cs = cs[keep]+.55*(factor[keep]-cs[keep])
    return results


def group_states(data, group, shapes, block=32):
    """All selected shapes in a single covariance group, in their supplied order."""
    if block < 1:
        raise ValueError("Expected a positive block size")
    exact, bounded = ~data.censored, data.censored
    offset = group.mean[shapes]
    noise = group.independent
    kernel = group.gram + np.eye(len(exact))*1.e-9
    cov = kernel[np.ix_(exact, exact)] + np.diag(noise**2+data.log_sd[exact]**2)
    chol = np.linalg.cholesky(cov)
    z = solve_triangular(chol, (data.log_value[exact]-offset[:, exact]).T, lower=True).T
    evidence = -.5*np.sum(z*z, axis=1)-np.log(np.diag(chol)).sum()-.5*exact.sum()*np.log(2.*np.pi)
    if not bounded.any():
        return [dict(logz=float(v), ep_residual=0.) for v in evidence]
    projection = solve_triangular(chol, kernel[np.ix_(exact, bounded)], lower=True)
    remaining = kernel[np.ix_(bounded, bounded)] - projection.T @ projection
    x = np.linalg.cholesky(.5*(remaining+remaining.T)+np.eye(bounded.sum())*1.e-11)
    means = offset[:, bounded] + z @ projection
    events = data.subset(bounded)
    if len(x) == 1:
        proposals = [single_event(x, v, events, noise) for v in means]
    else:
        factors = geometry(x)
        proposals = []
        for start in range(0, len(means), block):
            proposals.extend(propose(x, means[start:start+block], events, noise, factors))
    return [dict(logz=float(z0+prop["logz"]), ep_residual=prop["ep_residual"],
                 bound_state=prop, conditional_mean=v)
            for z0, prop, v in zip(evidence, proposals, means, strict=True)]


def scalar_states(data, group, shapes):
    original = BedConditioner(data)
    return [original.evaluate(0, group.gram, group.mean[j], group.independent) for j in shapes]


@dataclass
class Plan:
    data: Observations
    axis: float
    continuation: Continuation
    groups: list
    selected: np.ndarray  # preserve original probability rank across groups


def plan(data, latitude, mode):
    """Mirror the original screen so both timed routines see identical selected rows."""
    axis = EarthDomain.wgs84(latitude).axis_scale
    continuation = Continuation.from_training(mode, data.xy, axis)
    d = data.canonical()
    points = d.xy*[1./axis, axis]
    local = {r: local_kernel(points, points, r) for f, r, _ in regional.ARCHIVES if f}
    groups, scores = [], []
    prior = continuation.log_shape_prior
    for s in regional.SCALES:
        mean = transported_mean(d.xy, axis, s, continuation)
        for amplitude, power in regional.GEOMETRIES:
            b = basis(d.xy, axis, s, amplitude, power, "wrapped", continuation)
            signal = b @ b.T
            for noise, (fraction, length, weight) in product(regional.NOISES, regional.ARCHIVES):
                gram = signal+fraction*noise*noise*local[length] if fraction else signal
                independent = noise*np.sqrt(1.-fraction)
                scores.append(regional.screen(d, mean, gram, independent)+prior+np.log(weight))
                groups.append(regional.Group(s, amplitude, power, noise, fraction, length,
                                             mean, b, gram, weight, independent))
    scores = np.array(scores)
    masses = np.exp(scores.ravel()-logsumexp(scores))
    order = np.argsort(-masses)
    end = max(96, 1+np.searchsorted(masses[order].cumsum(), .99999))
    selected = np.column_stack(np.unravel_index(order[:end], scores.shape))
    return Plan(d, axis, continuation, groups, selected)


def posterior(work, *, block=32, power=12, return_source=False):
    """Restore screen order before reweighting and running the unchanged correction."""
    priority = work.continuation.log_shape_prior
    parts = [None]*len(work.selected)
    scores = np.empty(len(parts))
    for gid in np.unique(work.selected[:, 0]):
        keep = np.flatnonzero(work.selected[:, 0] == gid)
        shapes = work.selected[keep, 1]
        group = work.groups[gid]
        states = group_states(work.data, group, shapes, block)
        for i, j, state in zip(keep, shapes, states, strict=True):
            parts[i] = gid, j, state
            scores[i] = state["logz"]+np.log(group.prior)+priority[j]
    weights = np.exp(scores-logsumexp(scores))
    keep = weights > 1.e-8
    parts = [part for i, part in enumerate(parts) if keep[i]]
    weights = weights[keep]/weights[keep].sum()
    source = SimpleNamespace(data=work.data, weights=weights, parts=parts)
    seeds = (176989, 817849) if work.data.censored.any() else (176989,)
    samples = [correction(source, power, seed) for seed in seeds]
    logz = np.array([r["log_evidence_correction"] for _, _, r in samples])
    pool = np.exp(logz-logsumexp(logz))
    pooled = [part for payload, _, _ in samples for part in payload]
    probability = np.concatenate([q*w for q, (_, w, _) in zip(pool, samples, strict=True)])
    detail = dict(refined=len(scores), retained=len(parts), corrections=[r for _, _, r in samples],
                  max_ep_residual=max(row[2]["ep_residual"] for row in parts))
    groups = {int(i): work.groups[i] for i in {p[0] for p in parts}}
    result = regional.Posterior(work.axis, work.data, groups, pooled, probability,
                                detail, "wrapped", work.continuation)
    result._prepare()
    if return_source:
        return result, source
    return result
