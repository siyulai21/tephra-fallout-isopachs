"""Experimental direction-dependent selection of a segmented SPS join."""

from dataclasses import replace

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ..models.footprints import event
from ..thickness_area import terminal
from ..thickness_area.contours import superlevels
from .continuation import project, projection_grid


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


def _growth_axis(field, cm):
    """Direction of area gained in the last quarter octave, in the equal-area chart."""
    outer = np.nan_to_num(field.outer_crossings(cm), nan=0.)
    inner = np.nan_to_num(field.outer_crossings(cm * 2.**.25), nan=0.)
    # Use the outer radial envelope for direction only. Keep actual areas for
    # widths and integration. Opposing growth can cancel, leaving no axis.
    area = (outer**2 - inner**2).sum()
    if area <= 0.:
        return None
    unit = np.stack((np.sin(field.angles), np.cos(field.angles)), axis=1)
    center = (2. / 3.) * ((outer**3 - inner**3) @ unit) / area
    length = np.linalg.norm(center)
    if length <= np.sqrt(np.finfo(float).eps) * outer.max():
        return None
    axis = center / length
    cosine = unit @ axis
    return axis, cosine, float(length), float((outer * cosine).max())


def _contrast(data, along, across, width, log_join):
    """Lengths demonstrating a thick axial corridor and a thinner distant flank."""
    d = data.reported_bounds()
    lower = np.where(d.censored & ~d.lower_censored, -np.inf, d.log_value)
    upper = np.where(d.interval, d.interval_log_upper, np.where(d.lower_censored, np.inf, d.log_value))
    thick = np.clip((lower - log_join) / np.log(2.), 0., 1.)
    thin = np.clip((log_join - upper) / np.log(2.), 0., 1.)
    inner = thick * (along - np.hypot(across, width))
    outer = thin * (np.hypot(along, across) - along.max())
    return float(inner.max(initial=0.)), float(outer.max(initial=0.))


def _profile_knots(component, stop):
    """Native log levels where a regular segment changes slope."""
    t = component.terminal
    roots = np.array(list(_breaks(t["outer_sqrt_area_km"], t["rate_per_km"], stop)))
    return np.interp(roots, component.roots[::-1], component.levels[::-1])


def _nonexpanding(original, refit, info):
    """Keep the thinner of two conversions at a common native SPS level.

    A new area rank can otherwise add substantial thickness behind the vent.
    Both conversions are piecewise linear in native log thickness. Add all
    intersections before expressing their envelope on the revised area grid.
    """
    stop = np.sqrt(np.pi) * refit.field.radii[-1]
    top = refit.levels[-1]
    z = np.unique(np.concatenate([original.levels, refit.levels,
                                  _profile_knots(original, stop), _profile_knots(refit, stop)]))
    z = z[(z >= refit.levels[0]) & (z <= top)]
    diff = original.project(z) - refit.project(z)
    i = np.flatnonzero(diff[1:] * diff[:-1] < 0.)
    crossings = z[i] + (z[i+1] - z[i]) * diff[i] / (diff[i] - diff[i+1])
    z = np.unique(np.r_[z, crossings])
    x = np.interp(z, refit.levels, refit.roots)[::-1]
    drop = top - np.minimum(original.project(z), refit.project(z))[::-1]
    # Remove coincident interpolation knots and roundoff at the Earth rim.
    keep = np.r_[True, (np.diff(x) > 1.e-9) & (np.diff(drop) > 1.e-11)]
    x, drop = x[keep], drop[keep]
    if len(x) < 2 or not np.isclose(x[-1], stop, rtol=1.e-10):
        return original
    x[-1] = stop
    if np.any(np.diff(x) <= 0.) or np.any(np.diff(drop) <= 0.):
        return original
    t = dict(refit.terminal, axial=info, profile=(x-x[0], drop), rate_per_km=drop[1]/(x[1]-x[0]))
    t["refit_rmse_log_cm"] = t.pop("rank_fit_rmse_log_cm")
    return replace(refit, terminal=t).segmented()


def directional(c):
    """Refit the segmented continuation after thinning beyond the observed front."""
    t = c.terminal
    if "axial" in t or not t.get("segmented"):
        return c
    decision = select(c)
    if decision is None or decision["limited"]:
        return c
    f = c.field
    growth = _growth_axis(f, t["outer_cm"])
    if growth is None:
        return c
    axis, cosine, center, reach = growth
    xy = c.observations.xy / [f.axis, 1. / f.axis]
    along = xy @ axis
    across = xy @ np.array([axis[1], -axis[0]])
    forward = float(along.max())
    if not reach > forward > 0.:
        return c
    width = t["outer_sqrt_area_km"]**2 / (np.pi * reach)
    inner, outer = _contrast(c.observations, along, across, width, np.log(t["outer_cm"]))
    overrun = reach - forward
    resolved = min(inner, outer, max(0., overrun - width))
    tail_share = t["distal_km3"] / t["volume_km3"]
    exposure = tail_share * (overrun / width) * (resolved / width)
    if not exposure > 1.:
        return c
    gain = 1. - 1. / exposure

    # The outermost occupied parabola includes every component position.
    # Match value, slope and curvature across its boundary. Scale by one
    # full transverse diameter. The fourth norm is flat near zero and
    # approaches linear log thinning far beyond the survey.
    radius = np.linalg.norm(xy, axis=1)
    front = float(((radius + along) / 2.).max())
    distance = f.radii[:, None] * ((1. + cosine) / 2.)
    # Only damp the forward part. Project a radial increment onto the
    # growth axis and its correction back onto the radial bearing.
    overlap = np.maximum(cosine, 0.)**2
    excess = gain * overlap * np.maximum(distance - front, 0.) / (2. * width)
    loss = np.sqrt(np.hypot(1., excess**2)) - 1.
    field = replace(f, log10_cm=f.log10_cm - loss / np.log(10.))
    refit = project(c.name, c.owner, field, c.observations, allow_short=False)
    if refit is None or refit.terminal["outer_cm"] != t["outer_cm"]:
        return c
    refit = refit.segmented()
    info = dict(original_cm=t["outer_cm"], original_rate=t["rate_per_km"],
                east=float(axis[0]), north=float(axis[1]), centroid_km=center, tip_km=reach,
                width_km=width, forward_km=forward, radius_km=float(radius.max()), front_km=front,
                inner_km=inner, outer_km=outer, tail_share=tail_share, exposure=exposure, gain=gain)
    info["refit_rate"] = refit.terminal["rate_per_km"]
    return _nonexpanding(c, refit, info)


def continue_model(model, strategy):
    """Hold fitted allocations fixed across alternatives."""
    if strategy not in ("geometry", "conditioned", "weighted", "directional"):
        raise ValueError("Unknown axial support experiment")
    if model is None:
        return None
    if strategy == "directional":
        return replace(model, components=tuple(map(directional, model.components)))
    parts = tuple(move(c) for c in model.components)
    if strategy == "conditioned":
        parts = tuple(condition(c, a) for c, a in zip(parts, model.offsets, strict=True))
    elif strategy == "weighted":
        parts = tuple(weighted(c, p, a) for c, p, a in zip(model.components, parts, model.offsets, strict=True))
    return replace(model, components=parts)
