"""Experimental conditional excess when positive floors complete the support."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from . import evidence, fit, known, templates
from .templates import EXCESS


def _amount(table, sections, model, beds, addition, budget):
    """Compare the original section and bed events at fixed named predictions."""
    owners = model.owners + (EXCESS,)
    reserves = evidence._reserves(table, owners)
    for section, lo in beds.floors().items():
        reserves[section].append(((len(owners) - 1,), lo))
    terms = []
    for args in fit._blocks(table, sections, model.components + (addition,), extra=beds.extra(owners)):
        xy = args[0].xy
        terms.append((evidence._block(*args, owners, reserves, 1.),
                      model.log_components(xy), addition.logs(xy)))

    def cost(offset):
        return sum(term(np.column_stack((named, extra + offset)))[0] for term, named, extra in terms)

    # Absence to within floating point precision of the available volume.
    # Evaluate the endpoints as well as the interior optimum.
    cap = np.log(budget / addition.volume())
    low = cap - 36.
    result = minimize_scalar(cost, method="bounded", bounds=(low, cap))
    if not result.success:
        return None
    loss, offset = min((result.fun, result.x), (cost(cap), cap))
    return offset if loss < cost(low) - 1.e-8 else None


def conditional(table, sections, mesh, model, beds):
    """Retain the published solution unless a missing carrier has spatial support.

    The segmented whole-section estimate is an assumed budget in this
    sensitivity. A named field, existing excess or pool is never refitted.
    """
    if EXCESS in model.owners or known.POOL in model.owners:
        return model, "existing carrier"
    if model.prior_km3 is None or model.prior_km3 <= model.volume_km3:
        return model, "no positive budget"
    data, weight, bounded = templates.excess_evidence(
        table, sections, model.components, model.offsets, minimum_seeds="anchored")
    if not data.reported_minimum.any() or not templates.supported(data):
        return model, "insufficient positive support"
    candidate = mesh.one(EXCESS, data, templates.subtotals(table, sections))
    if candidate is None:
        return model, "no resolved join"
    candidate, applied = templates.share_shape(candidate, model.reference, weight)
    candidate = candidate.segmented()
    # A newly identified carrier needs independent thin-side and perimeter
    # support. Sparse rank brackets alone can point into an unsampled sector.
    if candidate.terminal["screen"] not in {"quarter-perimeter", "limited-perimeter", "extended-perimeter"}:
        return model, "no perimeter support"
    offset = _amount(table, sections, model, beds, candidate, model.prior_km3 - model.volume_km3)
    if offset is None:
        return model, "no training gain"
    sharing = dict(applied=applied, bounded_sections=bounded, residual_fraction=weight)
    return replace(model, components=model.components + (candidate,), offsets=np.r_[model.offsets, offset],
                   positives=len(np.unique(data.xy, axis=0)), reason="", sharing=sharing, reach=None), "added"


def _distance(xy, rays):
    """Positive, homogeneous distance along each unit ray in equal-area km.

    The uncentred second moment retains the vent as the origin. One isotropic
    contribution at the mean squared range stabilizes narrow flight paths.
    Its mean displacement is zero. The resulting moment exceeds the outer
    product of the mean, so the drift cannot cancel the distance on any ray.
    """
    positions = np.unique(xy, axis=0)
    positions = positions[np.any(positions != 0., axis=1)]
    n = len(positions)
    if not n:
        raise ValueError("Need at least one nonvent position")
    cross = positions.T @ positions
    moment = (cross + np.eye(2) * np.trace(cross) / (2. * n)) / (n + 1.)
    centre = positions.sum(axis=0) / (n + 1.)
    dual = np.linalg.solve(moment, rays.T).T
    return np.sqrt(np.sum(dual * rays, axis=1)) - dual @ centre


def _regularize(component):
    """Rescreen the attenuated native field before the segmented continuation."""
    f = component.field
    xy = component.observations.xy * [1. / f.axis, f.axis]
    rays = np.column_stack((np.sin(f.angles), np.cos(f.angles)))
    loss = .5 * f.radii[:, None] * _distance(xy, rays)
    field = replace(f, log10_cm=f.log10_cm - loss / np.log(10.))
    return templates.project(EXCESS, EXCESS, field, component.observations, allow_short=True)


def _scale(table, sections, named, beds, addition, pool):
    """Fit one log volume on the original observations, at fixed named fields."""
    owners = named.owners + (EXCESS,)
    reserves = evidence._reserves(table, owners)
    for section, lo in beds.floors().items():
        reserves[section].append(((len(owners) - 1,), lo))
    terms = []
    before = 0.
    for args in fit._blocks(table, sections, named.components + (addition,), extra=beds.extra(owners)):
        xy = args[0].xy
        block = evidence._block(*args, owners, reserves, 1.)
        fixed = named.log_components(xy)
        section = args[-1] is not None
        # Score comparable events only. A previously unmapped sparse bed
        # has no baseline prediction. Its floor still reserves section room.
        compare = section or pool is not None
        if compare:
            old = np.full(len(xy), -np.inf) if pool is None else pool[0].logs(xy) + pool[1]
            before += block(np.column_stack((fixed, old)))[0]
        terms.append((block, fixed, addition.logs(xy) - np.log(addition.volume()), compare))

    def loss(log_volume, paired=False):
        return sum(term(np.column_stack((z, shape + log_volume)))[0]
                   for term, z, shape, compare in terms if compare or not paired)

    mapped = named.volume_km3
    target = named.prior_km3

    def objective(x):
        # Use the existing log(1.25) scale, centred on the whole-section fit.
        penalty = fit.penalty(np.log([mapped + np.exp(x)]), np.zeros(1), target, 1.)[0]
        return loss(x) + penalty

    cap = np.log(target * named.factor - mapped)
    result = minimize_scalar(objective, method="bounded", bounds=(cap - 36., cap))
    if not result.success:
        return None
    _, x = min((result.fun, result.x), (objective(cap), cap))
    if not loss(x, paired=True) < before - 1.e-8:
        return None
    return x - np.log(addition.volume())


def regularized(table, sections, mesh, model, beds):
    """Fill an unresolved remainder once. Keep all named phase fields fixed."""
    if EXCESS in model.owners:
        return model, "existing excess"
    if model.reference is None or model.prior_km3 is None or model.factor is None:
        return model, "no whole-section prior"
    pool = None
    named = model
    if known.POOL in model.owners:
        index = model.owners.index(known.POOL)
        pool = model.components[index], model.offsets[index]
        named = replace(model, components=model.components[:index] + model.components[index+1:],
                        offsets=np.delete(model.offsets, index))
    if named.volume_km3 >= named.prior_km3 * named.factor:
        return model, "no positive budget"
    data, _, bounded = templates.excess_evidence(
        table, sections, named.components, named.offsets, minimum_seeds="direct")
    if not data.reported_minimum.any() or not templates.supported(data):
        return model, "insufficient positive support"
    raw = mesh.one(EXCESS, data, templates.subtotals(table, sections), ring_support=True)
    candidate = _regularize(raw) if raw is not None else None
    if candidate is None:
        return model, "no resolved join"
    candidate = candidate.segmented()
    offset = _scale(table, sections, named, beds, candidate, pool)
    if offset is None:
        return model, "no training gain"
    sharing = dict(applied=0., bounded_sections=bounded, residual_fraction=None)
    return replace(named, components=named.components + (candidate,), offsets=np.r_[named.offsets, offset],
                   positives=len(np.unique(data.xy, axis=0)), reason="", sharing=sharing, reach=None), (
                       "replaced pool" if pool is not None else "added")
