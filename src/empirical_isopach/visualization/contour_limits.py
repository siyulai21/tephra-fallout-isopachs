"""Data-enclosing isopachs and matched, contour-bearing near-vent windows."""
import contourpy
import numpy as np
from shapely import covers, points
from shapely.affinity import translate
from shapely.geometry import Polygon


def outer_contour(field, data, *, archived=False):
    """Select the thickest doubling level enclosing at least 90% of accepted rows."""
    predicted = field.central(data.xy) if hasattr(field, "central") else field.at_xy(*data.xy.T)
    if not len(predicted) or not np.isfinite(predicted).all():
        raise ValueError("Every modeled observation must have a finite median on the map")
    required = (9 * len(predicted) + 9) // 10
    cutoff = np.sort(predicted)[-required]
    exponent = int(np.floor(cutoff/np.log10(2.) + 1e-12))
    # The independently signed Wrapped atlas retains its original 1 cm floor.
    chosen = 2.**max(0 if archived else -1, exponent)
    inside = predicted >= np.log10(chosen)-1e-12
    return dict(level_cm=chosen, target_fraction=.90, minimum_enclosed=required,
                accepted_rows=len(inside), inside=int(inside.sum()), target_met=bool(inside.sum()>=required),
                next_level_inside=int((predicted >= np.log10(2*chosen)-1e-12).sum()),
                row_ids=data.row_ids.tolist(), mapped_log10_cm=predicted.tolist())


def local_half_width(data):
    """Use the proximal cluster, with a 100 km ceiling when all sampling is distal."""
    distances = np.sort(np.linalg.norm(np.unique(data.xy, axis=0), axis=1))
    positive = distances[distances>1e-6]
    if not len(positive):
        return 1.
    reach = min(positive[:8][-1], 3*np.median(positive[:3]))
    width = np.clip(1.25*reach, 1., 100.)
    tick = 10.**np.floor(np.log10(width))
    return float(tick*np.ceil(width/tick))


def vent_component(contours, level):
    """Find the filled pieces connected to radius zero across the periodic bearing seam."""
    turn = 2 * np.pi
    rings, offsets = contours.filled(np.log10(level) - 1e-12, np.inf)
    polygons = []
    for xy, cuts in zip(rings, offsets, strict=True):
        outline, *holes = (xy[a:b] for a, b in zip(cuts[:-1], cuts[1:], strict=True))
        polygons.append(Polygon(outline, holes))
    connected = {i for i, p in enumerate(polygons) if p.bounds[1] == 0.0}
    if not connected:
        return []
    west = [(i, p) for i, p in enumerate(polygons) if p.bounds[0] == 0.0]
    east = [(i, translate(p, xoff=-turn)) for i, p in enumerate(polygons) if p.bounds[2] == turn]
    seams = [{i, j} for i, p in west for j, q in east if p.intersects(q)]
    while True:
        joined = connected.union(*(pair for pair in seams if pair & connected))
        if joined == connected:
            return [polygons[i] for i in sorted(connected)]
        connected = joined


def inner_contour(field, data, outer):
    """Find the thickest doubling level sharing a connected vent and observation footprint."""
    maximum = min(field.log10_cm[0, 0], max(outer["mapped_log10_cm"]))
    top = int(np.floor(maximum / np.log10(2.) + 1e-12))
    bottom = int(round(np.log2(outer["level_cm"])))
    angles = np.r_[field.angles, 2 * np.pi]
    raw = getattr(field, "native", field).log10_cm
    z = np.column_stack((raw, raw[:, 0]))
    contours = contourpy.contour_generator(x=angles, y=field.radii, z=z, fill_type="OuterOffset")
    x, y = data.xy[:, 0] / field.axis, data.xy[:, 1] * field.axis
    stations = points(np.arctan2(x, y) % (2 * np.pi), np.hypot(x, y))
    primary = np.asarray(outer["mapped_log10_cm"])
    for rank in range(top, bottom - 1, -1):
        level = 2.0**rank
        eligible = primary >= np.log10(level) - 1e-12
        inside = np.zeros(len(stations), dtype=bool)
        for part in vent_component(contours, field.native_cm(level)):
            inside[eligible] |= covers(part, stations[eligible])
        if inside.any():
            return dict(level_cm=level, inside=int(inside.sum()), row_ids=data.row_ids[inside].tolist())
    return dict(level_cm=None, inside=0, row_ids=[])


def near_levels(field, outer_cm, inner_cm):
    if inner_cm is None:
        return np.array([])
    upper = int(round(np.log2(inner_cm)))
    lower = int(round(np.log2(outer_cm)))
    levels = 2.**np.arange(lower,upper+1)
    zmin,zmax = float(field.log10_cm.min()),float(field.log10_cm.max())
    return levels[(np.log10(levels)>zmin) & (np.log10(levels)<zmax)]


def visible_levels(field,half,levels):
    """Count actual drawable contour paths spanning at least an eighth of the panel width."""
    x = np.linspace(-half,half,301)
    z = field.on_grid(x,x)
    finite = z[np.isfinite(z)]
    if not len(finite):
        return []
    lines = contourpy.contour_generator(x=x,y=x,z=np.ma.masked_invalid(z))
    visible = []
    for level in levels:
        log_cm = np.log10(level)
        if finite.min()<log_cm<finite.max():
            pieces = lines.lines(log_cm)
            if any(np.linalg.norm(np.diff(piece,axis=0),axis=1).sum()>=.25*half for piece in pieces):
                visible.append(float(level))
    return visible


def near_frame(fields, data, *, limits=None):
    """Choose the smallest tested square giving each fit two identifiable contours when available."""
    base = local_half_width(data)
    if not fields:
        raise ValueError("A near-vent frame requires a fitted field")
    if limits is None:
        borders = [outer_contour(field, data) for field in fields]
        limits = [(outer["level_cm"], inner_contour(field, data, outer)["level_cm"])
                  for field, outer in zip(fields, borders, strict=True)]
    contours = [(field, near_levels(field, lo, hi)) for field, (lo, hi) in zip(fields, limits, strict=True)]
    cap = max(max(f.axis,1/f.axis)*f.radii[-1] for f in fields)
    # Nested 1–2–5 scale with intermediate sizes limits jumps between viewports.
    candidates = {base, max(base,cap)}
    for decade in range(int(np.floor(np.log10(base))),int(np.ceil(np.log10(cap)))+1):
        candidates.update(v for n in (1,1.25,1.5,2,2.5,3,4,5,6,8)
                          if base<(v:=n*10.**decade)<cap)
    best, best_score = base, (-1,-1)
    goals = [min(2,len(levels)) for _,levels in contours]
    for half in sorted(candidates):
        counts = [min(goal,len(visible_levels(f,half,levels))) if goal else 0
                  for (f,levels),goal in zip(contours,goals,strict=True)]
        score = (sum(count>=goal for count,goal in zip(counts,goals,strict=True)),sum(counts))
        if score>best_score:
            best,best_score = half,score
        if counts==goals:
            break
    return float(best)


def contour_evidence(field, data, views, *, levels=None):
    """Compare displayed levels (or a common comparison set) with all readings."""
    predicted = field.at_xy(*data.xy.T)
    if not np.isfinite(predicted).all():
        raise ValueError("A station has no mapped median")
    measured = ~(data.censored | data.reported_minimum)
    minimum = data.reported_minimum | (data.lower_censored & ~data.interval)
    upper = data.censored & ~data.lower_censored
    if levels is None:
        levels = sorted({cm for view in views.values() for cm in view["visible_levels_cm"]})
    rows = []
    for cm in levels:
        inside = predicted >= np.log10(cm) - 1.e-12
        thick = data.log_value >= np.log(cm) - 1.e-12
        # A range spanning this threshold is compatible with either side.
        conflict = (upper & ~thick & inside) | (data.interval & (
            (thick & ~inside) | ((data.interval_log_upper < np.log(cm) - 1.e-12) & inside)))
        radius = field.outer_crossings(cm)
        valid = np.isfinite(radius)
        reach = float(np.nanmax(radius)) if valid.any() else None
        peak = np.flatnonzero(np.isclose(radius, reach, atol=1.e-8, rtol=1.e-9)) if valid.any() else []
        direction = float(np.degrees(field.angles[peak[0]])) if len(peak) == 1 else None
        rows.append(dict(
            level_cm=float(cm), views=[k for k, v in views.items() if cm in v["visible_levels_cm"]],
            longest_radius_km=reach, bearing_deg=direction,
            measured=int((measured & thick).sum()), missed_measured=int((measured & thick & ~inside).sum()),
            minima=int((minimum & thick).sum()), missed_minima=int((minimum & thick & ~inside).sum()),
            thinner_measured_inside=int((measured & ~thick & inside).sum()),
            limit_or_range_conflicts=int(conflict.sum()),
        ))
    return rows
