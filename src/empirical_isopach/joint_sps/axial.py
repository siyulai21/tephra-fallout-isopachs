"""Experimental direction-dependent selection of a segmented SPS join."""

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ..models.footprints import event
from ..thickness_area import terminal
from ..thickness_area.contours import superlevels
from .continuation import projection_grid


def support(field, xy):
    """Project training positions and the vent onto each chart bearing."""
    sites = xy / [field.axis, 1. / field.axis]
    unit = np.stack((np.sin(field.angles), np.cos(field.angles)))
    return (sites @ unit).max(axis=0, initial=0.)


def margin(reach, area, projected):
    """Largest unsupported reach after allowing an area-equivalent half-width."""
    valid = np.isfinite(reach) & (reach > 0.)
    if not np.any(valid):
        return -np.inf
    r = reach[valid]
    return float(np.max(r - projected[valid] - area / (np.pi * r)))


def select(c):
    """Search the existing connected band from thin to thick. Keep one octave."""
    t = c.terminal
    if t.get("screen") not in ("extended-perimeter", "quarter-perimeter", "limited-perimeter"):
        return None
    f = c.field
    start = t["outer_cm"]
    projected = support(f, c.observations.xy)
    reach = f.outer_crossings(start)
    excess = margin(reach, t["outer_sqrt_area_km"]**2, projected)
    stop = t["bracketed_ranks"] - 5
    if not np.isfinite(excess) or excess <= 0. or stop <= 0:
        return None

    def gap(rank):
        if rank == 0.:
            return excess
        cm = start * 2.**(rank/4.)
        return margin(f.outer_crossings(cm), f.area(cm), projected)

    # Bracket the first crossing. The bearing giving the largest gap can
    # change as the field turns. There is no fixed dispersal direction.
    for j in range(1, stop + 1):
        if gap(j) <= 0.:
            shift = brentq(gap, j - 1, j, xtol=1.e-7)
            break
    else:
        shift = float(stop)
    return dict(original_cm=start, shift=float(shift), first_gap_km=excess,
                limited=bool(shift == stop and gap(stop) > 0.))


def move(c):
    """Slide the slope window with the join. No change to the native geometry."""
    t = c.terminal
    if "axial" in t or not t.get("segmented"):
        return c
    info = select(c)
    if info is None:
        return c
    f = c.field
    shift = info["shift"]
    span = min(8., t["bracketed_ranks"] - 1. - shift)
    n = min(9, t["bracketed_ranks"])
    levels = t["outer_cm"] * np.exp2((shift + np.linspace(0., span, n))/4.)
    area, core, _ = superlevels(f, levels)
    if not (np.all(np.isfinite(area)) and np.all(np.diff(area) < 0.) and area[-1] > 0.):
        return c
    coarse = replace(f, radii=f.radii[::2], log10_cm=f.log10_cm[::2, ::2])
    if abs(superlevels(coarse, levels[:1])[0][0] / area[0] - 1.) > .05:
        return c
    delta = np.sqrt(area[0]) - np.sqrt(area)
    y = np.log(levels / levels[0])
    rate = float((delta @ y) / (delta @ delta))
    info["original_rate"] = t["rate_per_km"]
    info["remaining_gap_km"] = margin(f.outer_crossings(levels[0]), area[0],
                                      support(f, c.observations.xy))
    band = dict(screen=t["screen"], axial=info, outer_cm=float(levels[0]), inner_cm=float(levels[-1]),
                outer_sqrt_area_km=float(np.sqrt(area[0])), mapped_core_km3=float(core[0]), rate_per_km=rate,
                ranks=len(levels), rank_fit_rmse_log_cm=float(np.sqrt(np.mean((y-rate*delta)**2))))
    logs, roots = projection_grid(f, band)
    return replace(c, terminal=band, levels=logs, roots=roots).segmented()


def condition(c, offset=0.):
    """Allow actual observations beyond a newly advanced join to moderate the slope."""
    t = c.terminal
    info = t.get("axial")
    if not info or "geometry_rate" in info or t["rate_per_km"] <= info["original_rate"]:
        return c
    d = c.observations.reported_bounds()
    z = c.logs(d.xy, native=True)
    use = z < c.levels[-1]
    if not np.any(use):
        return c
    d = d.subset(use)
    _, inverse, n = np.unique(d.xy, axis=0, return_inverse=True, return_counts=True)
    weights = 1. / n[inverse.ravel()]
    delta = np.interp(z[use], c.levels, c.roots) - c.roots[-1]
    bounds = np.log([info["original_rate"], t["rate_per_km"]])

    def score(log_rate):
        mu = offset + c.levels[-1] - terminal.segmented_drop(np.exp(log_rate) * delta)
        prior = .5 * ((log_rate - bounds[1]) / np.log(terminal.GROWTH))**2
        return weights @ event(d, mu, robust=1.5)[0] + prior

    fit = minimize_scalar(score, bounds=bounds, method="bounded")
    if not fit.success or not np.isfinite(fit.fun):
        return c
    best = min((*bounds, fit.x), key=score)
    band = dict(t, rate_per_km=float(np.exp(best)), axial=dict(info, geometry_rate=t["rate_per_km"]))
    band["geometry_rmse_log_cm"] = band.pop("rank_fit_rmse_log_cm")
    return replace(c, terminal=band).segmented()


def exposed_fraction(c):
    """Fraction of the outer radial envelope beyond directional support."""
    field = c.field
    p = support(field, c.observations.xy)
    t = c.terminal
    radius = np.nan_to_num(field.outer_crossings(t["outer_cm"]), nan=0.)
    # Solve r - p = A/(pi*r) for r at the original contour area.
    limit = .5 * (p + np.hypot(p, 2. * t["outer_sqrt_area_km"] / np.sqrt(np.pi)))
    total = radius @ radius
    return float(np.maximum(radius**2 - limit**2, 0.).sum() / total) if total > 0 else 0.


def _breaks(start, k, stop):
    """All change points of the default segmented curve before the Earth cap."""
    x = start + terminal.STEP / k
    while x < stop:
        yield x
        k /= terminal.GROWTH
        x += terminal.STEP / k


def weighted(original, candidate, offset):
    """Pool the two log-thickness curves at common square roots of area."""
    t = candidate.terminal
    if candidate is original or t["axial"]["limited"]:
        return original
    old = original.terminal
    height = np.log(t["outer_cm"] / old["outer_cm"])
    # Compare rates at the same thickness on the smooth segment envelope.
    expected = old["rate_per_km"] * terminal.GROWTH**(height / terminal.STEP)
    growth = 1. - (expected / t["rate_per_km"])**2
    if growth <= 0.:
        return original
    fraction = exposed_fraction(original)
    weight = fraction * growth
    if weight <= 0.:
        return original

    alt = condition(candidate, offset)
    start, end = t["outer_sqrt_area_km"], old["outer_sqrt_area_km"]
    if not 0. < start < end:
        return original
    stop = np.sqrt(np.pi) * candidate.field.radii[-1]
    inner, outer = alt.terminal["rate_per_km"], old["rate_per_km"]
    # Between the joins, the reference follows native SPS. Include its
    # inverse area knots and both endpoints. Farther out the union of
    # breakpoints represents the log blend of two exponentials exactly.
    use = (candidate.roots > start) & (candidate.roots < end) & (candidate.levels > original.levels[-1])
    roots = np.r_[start, candidate.roots[use][::-1], end]
    observed_drop = np.r_[0., candidate.levels[-1] - candidate.levels[use][::-1], height]
    x = np.unique([*roots, *_breaks(start, inner, stop), *_breaks(end, outer, stop), stop])
    ref = np.interp(x, roots, observed_drop) + terminal.segmented_drop(outer * np.maximum(0., x-end))
    drop = (1.-weight) * ref + weight * terminal.segmented_drop(inner * (x-start))
    if not np.all(np.diff(drop) > 0.):
        return original
    info = dict(alt.terminal["axial"], exposed_fraction=fraction, excess_growth=growth,
                weight=weight, conditioned_rate=inner)
    band = dict(alt.terminal, profile=(x-start, drop), axial=info, rate_per_km=drop[1]/(x[1]-start))
    if "rank_fit_rmse_log_cm" in band:
        band["geometry_rmse_log_cm"] = band.pop("rank_fit_rmse_log_cm")
    return replace(alt, terminal=band).segmented()


def continue_model(model, strategy):
    """Hold the fitted allocations and native fields fixed across alternatives."""
    if strategy not in ("geometry", "conditioned", "weighted"):
        raise ValueError("Choose geometry, conditioned or weighted for the axial support experiment")
    if model is None:
        return None
    parts = tuple(move(c) for c in model.components)
    if strategy == "conditioned":
        parts = tuple(condition(c, a) for c, a in zip(parts, model.offsets, strict=True))
    elif strategy == "weighted":
        parts = tuple(weighted(c, p, a) for c, p, a in zip(model.components, parts, model.offsets, strict=True))
    return replace(model, components=parts)
