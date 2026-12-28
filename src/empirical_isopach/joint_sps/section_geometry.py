"""Update unassigned reach from intact logs."""

from collections import Counter
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize

from ..models.footprints import event
from . import fit
from .continuation import project
from .templates import EXCESS


def _basis(theta):
    """Only broad, periodic changes. No local knots or eruption-specific terms."""
    return np.column_stack([np.ones_like(theta), np.sin(theta), np.cos(theta),
                            np.sin(2 * theta), np.cos(2 * theta)]) * [.20, .20, .20, .10, .10]


def _radius(r, edge, shift):
    """Translate log(r/(edge-r)). Both endpoints stay fixed, each ray stays ordered."""
    alpha = np.exp(shift)
    return r * alpha / (1. + (r / edge) * (alpha - 1.))


def _shift(x):
    bound = np.log(2.)
    return bound * np.tanh(x / bound)


def _intact(table, sections, model):
    """Use the original events for the sum. Positive differences are never targets."""
    use = np.asarray(sections.completeness) == "complete"
    data = sections.data.subset(use)
    counts = Counter(map(tuple, data.xy))
    ids = np.asarray(sections.ids)[use]
    labels, unresolved = set(), set()
    for i, row in enumerate(table.readings):
        method, groups = fit.operator(row, model.owners, table.data, i)
        if groups:
            labels.add(row.section)
        if method not in {"package", "mixture"}:
            unresolved.add(row.section)
    # Share weight with direct bed operators. Split co-located intact visits.
    weight = np.array([(.5 if s in labels else 1.) / counts[tuple(x)]
                       for s, x in zip(ids, data.xy, strict=True)])
    allocated = ~np.isin(ids, list(unresolved))
    # For a wholly allocated interval, only its upper end constrains excess.
    closed = allocated & data.interval
    data.log_value[closed] = data.interval_log_upper[closed]
    data.interval_log_upper[closed] = np.nan
    data.lower_censored[closed] = False
    return data, weight, allocated


def _proposal(data, weight, allocated, model):
    """A conditional geometry step at current named amplitudes, prior to re-ranking."""
    excess = model.components[-1]
    field = excess.field
    background = model.log_total(data.xy, named_only=True)
    x, y = data.xy.T
    radius = np.hypot(x / field.axis, y * field.axis)
    theta = np.arctan2(x / field.axis, y * field.axis)
    basis = _basis(theta)
    edge = field.radii[-1]
    upper = np.where(data.interval, data.interval_log_upper, data.log_value)

    def mapped(shift):
        at = _radius(radius, edge, shift)
        ratio = np.divide(at, radius, out=np.ones_like(radius), where=radius > 0.)
        return excess.logs(data.xy * ratio[:, None])

    origin = model.offsets[-1]
    mu0 = model.log_total(data.xy)
    seed = np.isin(data.row_ids, excess.observations.row_ids)
    events = data.reported_bounds()
    initial_loss, initial_score = event(events, mu0, robust=1.5)

    def objective(params):
        # Refit a nuisance log amplitude so reach need not mimic normalization.
        offset, beta = params[0], params[1:]
        shift = _shift(basis @ beta)
        z = mapped(shift) + offset + origin
        mu = np.logaddexp(background, z)
        loss, gradient = event(events, mu, robust=1.5)
        # The native SPS already used positive differences. Centre these
        # convex losses in log total to avoid a second first-order pull.
        loss[seed] -= initial_loss[seed] + initial_score[seed] * (mu[seed] - mu0[seed])
        gradient[seed] -= initial_score[seed]
        # A wholly attributed stack cannot demand missing ash when the mapped
        # beds underfit. An intact lower limit has no finite ceiling.
        inactive = data.reported_minimum & allocated
        cap = allocated & ~data.reported_minimum & ~data.censored
        inactive |= cap & (mu <= upper)
        loss[inactive] = gradient[inactive] = 0.
        score = weight * gradient * np.exp(z - mu)
        eps = 1.e-5
        slope = (mapped(shift + eps) - mapped(shift - eps)) / (2. * eps)
        derivative = 1. - (shift / np.log(2.))**2
        jac = np.r_[score.sum(), (score * slope * derivative) @ basis]
        return weight @ loss + .5 * params @ params, jac + params

    result = minimize(objective, np.zeros(6), jac=True,
                      method="L-BFGS-B", options={"maxls": 60, "ftol": 1.e-11})
    if not result.success or not np.isfinite(result.fun):
        raise ArithmeticError(result.message)
    return result.x[1:]


def _transform(c, beta):
    """Resample the native interpolant along each ray. Redo support and continuation."""
    f = c.field
    shift = _shift(_basis(f.angles) @ beta)
    r = _radius(f.radii[:, None], f.radii[-1], shift)
    values = np.column_stack([np.interp(x, f.radii, y)
                              for x, y in zip(r.T, f.log10_cm.T, strict=True)])
    updated = project(EXCESS, EXCESS, replace(f, log10_cm=values), c.observations)
    return updated.segmented() if updated is not None else None


def _cost(table, sections, model):
    """Exact calibration loss after the new rank transform and volume integral."""
    objective = fit.calibration_objective(table, sections, model.components,
                                          model.prior_km3, model.factor)
    return objective(model.offsets)[0]


def refine(table, sections, model):
    """One regularized step. Re-evaluate the exact joint cost before acceptance."""
    if model.reach is not None or model.owners[-1] != EXCESS or not model.components[-1].terminal.get("segmented"):
        raise ValueError("Expected an initial segmented joint fit with excess last")
    data, weight, allocated = _intact(table, sections, model)
    beta = _proposal(data, weight, allocated, model)
    info = dict(sections=len(weight), allocated=int(allocated.sum()), proposal=beta.tolist())
    if not np.any(beta):
        return replace(model, reach=dict(info, gain=0., status="stationary"))
    c = _transform(model.components[-1], beta)
    if c is None:
        return replace(model, reach=dict(info, status="lost anchor"))
    components = model.components[:-1] + (c,)
    a = fit.calibrate(table, sections, components, model.prior_km3, model.factor)
    candidate = replace(model, components=components, offsets=a)
    gain = _cost(table, sections, model) - _cost(table, sections, candidate) - .5 * beta @ beta
    if not np.isfinite(gain):
        raise ArithmeticError("Non-finite joint objective")
    accepted = gain > 0.
    decision = dict(info, gain=gain, status="updated" if accepted else "retained")
    return replace(candidate if accepted else model, reach=decision)
