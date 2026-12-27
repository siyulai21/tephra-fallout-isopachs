"""One conditional adjustment of named SPS geometry, with a site agreement check."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.special import logsumexp

from ..models.footprints import LOG2, event
from . import fit
from .continuation import project
from .section_geometry import _basis, _cost, _radius
from .templates import EXCESS


def _window(component, r):
    """Smooth log-distance window, maximal at the typical observed radius."""
    x, y = component.observations.xy.T
    axis = component.field.axis
    distance = np.hypot(x / axis, y * axis)
    u = r / np.median(distance[distance > 0.])
    return 4. * u / (1. + u)**2


def _jacobian(model, xy, shares):
    """Derivative of a log sum in temporary amounts and five terms per named map."""
    field = model.components[0].field
    x, y = xy.T
    angle = np.arctan2(x / field.axis, y * field.axis)
    r = np.hypot(x / field.axis, y * field.axis)
    basis = .5 * _basis(angle)
    eps = 1.e-4

    def positions(step):
        at = _radius(r, field.radii[-1], step)
        return xy * np.divide(at, r, out=np.ones_like(at), where=r > 0.)[:, None]

    lo, hi = positions(-eps), positions(eps)
    terms = [shares]
    for c, p in zip(model.components, shares.T, strict=True):
        if c.owner != EXCESS:
            # Hold the area projection fixed here. Rebuild it before acceptance.
            slope = (c.logs(hi) - c.logs(lo)) / (2. * eps)
            terms.append((p * slope)[:, None] * basis * _window(c, r)[:, None])
    return np.column_stack(terms)


def _contrast(residual):
    """Robust log-ratio score, invariant to a common thickness multiplier."""
    diff = (residual - np.mean(residual)) / LOG2
    score = diff / np.hypot(1., diff / 1.5) / LOG2
    return score - np.mean(score)


def _beds(model, data, groups, weight, side, labels):
    """Use information absent from independent templates. Keep mixtures pooled."""
    counts = np.array(list(map(len, groups)))
    first = counts.cumsum() - counts
    ix = np.repeat(np.arange(len(groups)), counts)
    d = data.subset(ix)
    z = np.full((len(ix), len(model.owners)), -np.inf)
    predicted = model.log_components(data.xy)[ix]
    grouped = np.zeros(len(ix), bool)
    for i, g in enumerate(g for row in groups for g in row):
        z[i, list(g)] = predicted[i, list(g)]
        grouped[i] = len({model.owners[j] for j in g}) > 1
    mu = logsumexp(z, axis=1)
    loss, score = event(d, mu, robust=1.5)
    probability = np.exp(-loss - np.logaddexp.reduceat(-loss, first)[ix])
    active = (side[ix] == 0) | (side[ix] * (mu - d.log_value) < 0.)
    j = _jacobian(model, d.xy, np.exp(z - mu[:, None]))
    mass = active * probability * weight[ix]
    info = j.T @ ((mass / (LOG2**2 + d.log_sd**2))[:, None] * j)
    novel = (counts[ix] > 1) | (side[ix] != 0) | grouped
    contributions = j * (mass * score * novel)[:, None]

    # A directly mapped bed protects its fitted shape but cannot initiate
    # a second absolute fit. Only within-stack contrasts provide a new score.
    by_log = defaultdict(list)
    for i in np.flatnonzero(~novel & ~d.censored & ~d.reported_minimum):
        by_log[labels[d.row_ids[i]]].append(i)
    for ids in by_log.values():
        if len(ids) >= 2:
            relative = _contrast(mu[ids] - d.log_value[ids])
            contributions[ids] = j[ids] * (mass[ids] * relative)[:, None]
    return info, contributions, d.xy


def _remaining(table, ids, logs, owners):
    """Pair the unmatched fields with the disjoint remaining beds in each intact log."""
    index = {sid: i for i, sid in enumerate(ids)}
    d = table.data
    lower, upper, accounted = np.zeros((3, len(ids)))
    z = logs.copy()
    for j, row in enumerate(table.readings):
        if row.section not in index or row.section_completeness != "complete":
            continue
        i = index[row.section]
        op, groups = fit.operator(row, owners, d, j)
        high = np.inf if d.reported_minimum[j] else np.exp(
            d.interval_log_upper[j] if d.interval[j] else d.log_value[j])
        if op == "package":
            # Remove both lobes of a measured pooled bed together.
            z[i, list(groups[0])] = -np.inf
            accounted[i] += high
        else:
            if not d.censored[j] or d.interval[j]:
                lower[i] += np.exp(d.log_value[j])
            upper[i] += high

    # With all beds allocated, additional predicted ash contributes a smooth
    # log(1 + extra / stack) overrun. No observation of zero ash is created.
    complete = (upper > 0.) | (accounted > 0.)
    allocated = (upper == 0.) & (accounted > 0.)
    base = np.full(len(ids), -np.inf)
    base[allocated] = np.log(accounted[allocated])
    upper[allocated] = accounted[allocated]
    mu = np.logaddexp(logsumexp(z, axis=1), base)
    active = complete & np.isfinite(mu)
    if EXCESS not in owners:
        # A subtotal can be constrained from above. Missing ash could explain
        # an arbitrarily large deficit at an unidentified section.
        lower[:] = 0.
    lo = np.full(len(ids), -np.inf)
    hi = np.full(len(ids), np.inf)
    lo[lower > 0.] = np.log(lower[lower > 0.])
    hi[upper > 0.] = np.log(upper[upper > 0.])
    error = np.subtract(mu, np.clip(mu, lo, hi), where=active, out=np.zeros_like(mu))
    score = error / (LOG2**2 * np.hypot(1., error / (1.5 * LOG2)))
    shares = np.zeros_like(z)
    shares[active] = np.exp(z[active] - mu[active, None])
    return shares, score


def _agreement(steps):
    """Shrink by the fraction of step energy left after randomizing site signs."""
    beta = steps.sum(axis=0)
    noise = (steps**2).sum(axis=(0, 2))
    power = (beta**2).sum(axis=1)
    scale = np.maximum(0., 1. - np.divide(noise, power, out=np.ones_like(power), where=power > 0.))
    scale[scale < 1.e-10] = 0.
    return beta * scale[:, None], scale


def _proposal(table, sections, model):
    n = len(model.components)
    k = n - int(EXCESS in model.owners)
    penalty = [1. if c.owner == EXCESS else np.log(1.5)**-2 for c in model.components]
    info = np.diag(np.r_[penalty, np.ones(k * 5)])
    labels = {i: r.section for i, r in zip(table.data.row_ids, table.readings, strict=True)}
    pieces, coords = [], []
    used = 0
    for d, groups, weight, side, ids in fit._blocks(table, sections, model.components):
        if ids is None:
            block, local, xy = _beds(model, d, groups, weight, side, labels)
        else:
            shares, score = _remaining(table, ids, model.log_components(d.xy), model.owners)
            j = _jacobian(model, d.xy, shares)
            block = j.T @ ((weight / (LOG2**2 + d.log_sd**2))[:, None] * j)
            local, xy = j * (weight * score)[:, None], d.xy
            used = int(np.count_nonzero(score))
        info += block
        pieces.append(local)
        coords.append(xy)

    if not pieces:
        return np.zeros((k, 5)), np.zeros(k), used
    # Aggregate repeated visits before testing agreement. Temporary amounts
    # absorb common scale errors and are discarded after this linearization.
    sites, ix = np.unique(np.vstack(coords), axis=0, return_inverse=True)
    rows = np.zeros((len(sites), len(info)))
    np.add.at(rows, ix.ravel(), np.vstack(pieces))
    influence = -np.linalg.solve(info, rows.T).T[:, n:].reshape(len(sites), k, 5)
    beta, scale = _agreement(influence)
    return beta, scale, used


def _warp(c, beta):
    f = c.field
    limit = np.log(1.5)
    shift = limit * np.tanh((.5 * _basis(f.angles) @ beta) / limit)
    rad = f.radii[:, None]
    r = _radius(rad, f.radii[-1], shift * _window(c, rad))
    if not np.all(np.diff(r, axis=0) > 0.):
        raise ArithmeticError("Non-monotone named reach")
    values = np.column_stack([np.interp(x, f.radii, y)
                              for x, y in zip(r.T, f.log10_cm.T, strict=True)])
    update = project(c.name, c.owner, replace(f, log10_cm=values), c.observations)
    return update.segmented() if update is not None else None


def refine(table, sections, model):
    """Try once on a segmented fit, preserving the fitted unassigned geometry."""
    if model.named_reach is not None or not all(c.terminal.get("segmented") for c in model.components):
        raise ValueError("Expected an initial segmented joint fit")
    beta, scale, used = _proposal(table, sections, model)
    info = dict(used=used, proposal=beta.tolist(), agreement=scale.tolist(), gain=0.)
    if not np.any(beta):
        return replace(model, named_reach=dict(info, status="stationary"))
    parts = list(model.components)
    for i, b in enumerate(beta):
        if np.any(b):
            parts[i] = _warp(parts[i], b)
            if parts[i] is None:
                return replace(model, named_reach=dict(info, status="lost anchor"))
    components = tuple(parts)
    a = fit.calibrate(table, sections, components, model.prior_km3, model.factor)
    candidate = replace(model, components=components, offsets=a)
    gain = _cost(table, sections, model) - _cost(table, sections, candidate) - .5 * np.sum(beta**2)
    if not np.isfinite(gain):
        raise ArithmeticError("Non-finite named geometry objective")
    decision = dict(info, gain=gain, status="updated" if gain > 0. else "retained")
    if gain <= 0.:
        return replace(model, named_reach=decision)
    violation = _guard(model, candidate, sections)
    if violation:
        return replace(model, named_reach=dict(decision, status="shape retained", flag=violation))
    return replace(candidate, named_reach=decision)


def _flags(grid, levels):
    """Count the existing review flags separately at every scale and level."""
    import contourpy
    from ..models import review

    generator = contourpy.contour_generator(
        x=np.r_[grid.angles, 2. * np.pi], y=grid.radii,
        z=np.column_stack((grid.log10_cm, grid.log10_cm[:, 0])))
    for cm in levels:
        loops = review._polygons(generator, cm)
        if not loops or len(loops) != 1 or grid.log10_cm[0, 0] < np.log10(cm):
            yield None
            continue
        counts = review._measure_loop(loops[0], np.empty((0, 2)), np.empty(0, int))["by_scale"]
        yield np.array([row[key] for row in counts.values()
                        for key in ("inward_20", "inward_45", "outward_90")])


def _guard(original, candidate, sections):
    """Compare complete maps, including pooled lobes, before taking the step."""
    from ..visualization.contour_limits import inner_contour, near_levels, outer_contour
    from .review import maps

    old = {label: grid for label, _, grid, _ in maps(original, sections)}
    for name, _, grid, data in maps(candidate, sections):
        if name == "Survey":
            continue
        group = [c for c in candidate.components if c.owner == name]
        if len(group) > 1:
            data = group[0].observations
        outer = outer_contour(grid, data)
        inner = inner_contour(grid, data, outer)
        shown = near_levels(grid, outer["level_cm"], inner["level_cm"])
        levels = sorted(set(shown) | {cm for cm in (.1, .25, .5)
                                      if np.log10(cm) < grid.log10_cm.max()})
        before, after = _flags(old[name], levels), _flags(grid, levels)
        for cm, a, b in zip(levels, before, after, strict=True):
            if b is None or np.any(b > (a if a is not None else 0)):
                return name, float(cm)
    return None
