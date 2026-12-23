"""Geometry of whole isopach footprints, separate from fitting and prediction scores."""

import numpy as np
import shapely as sh

SECTORS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
VENT = sh.Point(0., 0.)


def _axes(area):
    """Equivalent ellipse of the uniformly filled area, including islands and holes."""
    origin = np.asarray(area.centroid.coords[0])
    moment = np.zeros((2, 2))
    for part in sh.get_parts(sh.orient_polygons(area)):
        for ring in (part.exterior, *part.interiors):
            xy = np.asarray(ring.coords) - origin
            a, b = xy[:-1], xy[1:]
            # Integrate x x^T on signed triangles with apex at the centroid.
            cross = a[:, 0]*b[:, 1] - b[:, 0]*a[:, 1]
            for v in (a, b, a+b):
                moment += (v.T * cross) @ v
    values, vectors = np.linalg.eigh(moment / (24 * area.area))
    ratio = float(np.sqrt(max(0., values[0])/values[1]))
    bearing = float(np.degrees(np.arctan2(*vectors[:, 1])) % 180)
    return dict(centroid_km=origin.tolist(), minor_major_ratio=ratio,
                axis_deg=None if np.isclose(ratio, 1.) else bearing)


def _bins(sites):
    return np.floor(((np.degrees(np.arctan2(*sites.T)) + 22.5) % 360.) / 45.).astype(int)


def _sectors(area, core, sites, witness):
    """Partition the polygon, including its interior voids, without filling radial gaps."""
    radii = np.linalg.norm(sites, axis=1)
    bins = _bins(sites)
    edges = np.radians(45*np.arange(8) - 22.5)
    rays = 2.*np.linalg.norm(sh.get_coordinates(area), axis=1).max() * np.c_[np.sin(edges), np.cos(edges)]
    wedges = [sh.Polygon([(0., 0.), rays[i], rays[(i+1) % 8]]) for i in range(8)]
    parts = sh.intersection(area, wedges)
    # Measure re-entrant flanks of the vent component alone. A hole or an
    # empty channel between islands must not register as an indentation.
    clefts = [None]*8
    if core is not None:
        outside = sh.Polygon(core.exterior)
        hull = outside.convex_hull
        clefts = sh.area(sh.intersection(hull.difference(outside), wedges)) / hull.area
    result = {}
    for i, key in enumerate(SECTORS):
        inside = (bins == i) & (radii > 0)
        thick = inside & witness
        boundary = sh.get_coordinates(parts[i])
        reach = np.linalg.norm(boundary, axis=1).max() if parts[i].area else 0.
        limit = float(radii[inside].max()) if inside.any() else None
        beyond = None
        if limit is not None:
            # The 360-sided buffer's radial error is below 0.004%.
            beyond = parts[i].difference(VENT.buffer(limit, quad_segs=90)).area if reach > limit else 0.
        result[key] = dict(
            area_km2=parts[i].area, reach_km=float(reach), hull_deficit_fraction=clefts[i],
            sites=len(np.unique(sites[inside], axis=0)),
            farthest_site_km=limit, beyond_farthest_site_km2=beyond,
            at_least_level=len(np.unique(sites[thick], axis=0)),
            farthest_at_least_km=float(radii[thick].max()) if thick.any() else None,
        )
    return result


def footprint(polygons, field, data, cm):
    """Measure closed high ground. Keep absent, truncated and ambiguous cases explicit."""
    if np.any(field.log10_cm[-1] >= np.log10(cm)):
        return dict(status="rim")
    if polygons is None or not np.isfinite(field.log10_cm).all():
        return dict(status="unresolved")
    if not polygons:
        return dict(status="missing")
    # BuildArea assigns nested boundaries by parity from the low exterior.
    lines = sh.MultiLineString([poly.exterior for poly in polygons])
    if not lines.is_simple:
        return dict(status="unresolved")
    area = sh.build_area(lines)
    if area.is_empty or not area.is_valid:
        return dict(status="unresolved")
    sites = data.xy * [1./field.axis, field.axis]
    # For intervals and minima only the lower endpoint can affirm a high.
    witness = (~data.censored | data.lower_censored) & (data.log_value >= np.log(cm)-1.e-12)
    ceiling = np.where(data.interval, data.interval_log_upper, data.log_value)
    thin = ((~data.lower_censored | data.interval) & ~data.reported_minimum
            & (ceiling < np.log(cm)-1.e-12))
    components = sorted(sh.get_parts(area), key=lambda p: -p.area)
    core = next((p for p in components if p.covers(VENT)), None)
    detached = []
    pockets = []
    for part in components:
        for ring in part.interiors:
            # Other high islands can lie in a hole. Select only the band
            # of low ground immediately inside this particular boundary.
            regions = sh.get_parts(sh.Polygon(ring).difference(area))
            low = next(p for p in regions if p.exterior.equals(ring))
            enclosed = sh.contains_xy(low, *sites.T) & thin
            pockets.append(dict(area_km2=low.area, below_level_rows=data.row_ids[enclosed].tolist()))
        if part is core:
            continue
        high = sh.intersects_xy(part, *sites.T) & witness
        detached.append(dict(area_km2=part.area, centroid_km=list(part.centroid.coords[0]),
                             at_least_level_rows=data.row_ids[high].tolist()))
    sectors = _sectors(area, core, sites, witness)
    return dict(status="resolved", area_km2=area.area, **_axes(area),
                vent_inside=core is not None, pockets=pockets,
                detached=detached, sectors=sectors,
                beyond_survey_fraction=sum(s["beyond_farthest_site_km2"] or 0. for s in sectors.values()) / area.area,
                empty_sector_fraction=sum(s["area_km2"] for s in sectors.values() if not s["sites"]) / area.area)


def contrast(reference, candidate):
    """Compare two footprint records at the same cm or two adjacent levels."""
    if reference["status"] != "resolved" or candidate["status"] != "resolved":
        return None
    ratio = candidate["area_km2"] / reference["area_km2"]
    distance = np.linalg.norm(np.subtract(reference["centroid_km"], candidate["centroid_km"]))
    a, b = reference["axis_deg"], candidate["axis_deg"]
    change = {k: candidate["sectors"][k]["area_km2"] - reference["sectors"][k]["area_km2"]
              for k in SECTORS}
    # Total variation of *normalized* angular area. Uniform inflation alone gives zero.
    variation = .5 * sum(abs(candidate["sectors"][k]["area_km2"] / candidate["area_km2"]
                             - reference["sectors"][k]["area_km2"] / reference["area_km2"])
                         for k in SECTORS)
    return dict(area_ratio=ratio, sector_area_change_km2=change, sector_redistribution=variation,
                centroid_shift_km=float(distance),
                centroid_shift_radii=float(distance / np.sqrt(reference["area_km2"]/np.pi)),
                axis_turn_deg=None if a is None or b is None else abs((a-b+90.) % 180.-90.))


def _first_exit(field, cm):
    """Follow the first vent-connected interval on each ray, ignoring later re-entry."""
    z = field.log10_cm
    below = z < np.log10(cm)
    i = below.argmax(axis=0)
    j = np.arange(len(i))
    valid = i > 0
    a, b = z[i-1, j], z[i, j]
    t = np.divide(np.log10(cm)-a, b-a, where=valid, out=np.zeros_like(a))
    return np.where(valid, field.radii[i-1] + t * (field.radii[i]-field.radii[i-1]), np.nan)


def transitions(rows, field):
    """Never bridge a missing level or combine displayed and sub-centimetre panels."""
    ordered = sorted(rows, key=lambda r: r["level_cm"])
    for lo, hi in zip(ordered, ordered[1:]):
        outer, inner = lo["footprint"], hi["footprint"]
        result = contrast(outer, inner)
        hi["from_thinner"] = dict(level_cm=lo["level_cm"], change=result)
        if result is None or not (outer["vent_inside"] and inner["vent_inside"]):
            continue
        # Sector coincidence of hull deficits, not a claim about causation.
        common = {k: min(outer["sectors"][k]["hull_deficit_fraction"],
                         inner["sectors"][k]["hull_deficit_fraction"]) for k in SECTORS}
        result["recurring_deficit_fraction"] = sum(common.values())
        result["recurring_deficit_by_sector"] = common
        distance = _first_exit(field, lo["level_cm"]) - _first_exit(field, hi["level_cm"])
        valid = np.isfinite(distance)
        result["rays"] = int(valid.sum())
        if valid.any():
            result["spacing_km_p10_p50_p90"] = np.percentile(distance[valid], [10, 50, 90]).tolist()


def _reversals(field, data, levels):
    """Find a replicated reversal on observed flanks at comparable distance."""
    sites, inverse = np.unique(data.xy, axis=0, return_inverse=True)
    if len(sites) < 4 or not levels:
        return []
    # A location gets one vote, only when every reading there affirms
    # the contrast. An upper limit can support a low, never a high.
    inverse = inverse.ravel()
    floor = np.where(data.censored & ~data.lower_censored, -np.inf, data.log_value)
    ceiling = np.where(data.interval, data.interval_log_upper,
                       np.where(data.lower_censored | data.reported_minimum, np.inf, data.log_value))
    minimum, maximum = np.full(len(sites), np.inf), np.full(len(sites), -np.inf)
    np.minimum.at(minimum, inverse, floor)
    np.maximum.at(maximum, inverse, ceiling)
    predicted = field.at_xy(*sites.T)*np.log(10.)
    xy = sites * [1./field.axis, field.axis]
    radii = np.linalg.norm(xy, axis=1)
    bins = _bins(xy)
    result = []
    for cm in levels:
        high = (minimum >= np.log(2*cm)) & (predicted <= np.log(cm/np.sqrt(2.))) & (radii > 0)
        low = (maximum <= np.log(cm/2)) & (predicted >= np.log(cm*np.sqrt(2.))) & (radii > 0)
        if high.sum() < 2 or low.sum() < 2:
            continue
        for start in np.unique(radii[high | low]):
            band = (radii >= start) & (radii <= 1.5*start)
            thick = np.flatnonzero(np.bincount(bins[band & high]) >= 2)
            thin = np.flatnonzero(np.bincount(bins[band & low]) >= 2)
            pair = next(((i, j) for i in thick for j in thin if 2 <= abs(i-j) <= 6), None)
            if pair is not None:
                i, j = pair

                def rows(mask):
                    return data.row_ids[mask[inverse]].tolist()

                result.append(dict(level_cm=cm, inner_km=float(start),
                                   thick_sector=SECTORS[i], thick_rows=rows(band & high & (bins == i)),
                                   thin_sector=SECTORS[j], thin_rows=rows(band & low & (bins == j))))
                break  # One witness set per level, never a count of independent tests.
    return result


def screen(field, data, rows):
    """Flag severe patterns for adjudication. A clear screen cannot approve a model."""
    standard = sorted((r for r in rows if r["level_cm"] >= 1.), key=lambda r: r["level_cm"])
    farthest = float(np.linalg.norm(data.xy * [1./field.axis, field.axis], axis=1).max(initial=0.))
    indented, clustered, remote = set(), set(), set()
    for row in standard:
        f, cm = row["footprint"], row["level_cm"]
        if f["status"] != "resolved":
            continue
        for loop in row["loop_metrics"]:
            scales = loop["by_scale"]
            if (min(scales[k]["inward_20"] for k in ("1pct", "2pct")) >= 3
                    and scales["2pct"]["total_inward_deg"] >= 180.):
                indented.add(cm)
                # Separated wind lobes can have very high total curvature.
                # Require a pair within the full span of the 5% chords.
                if scales["2pct"]["closest_inward_20_fraction"] <= .10:
                    clustered.add(cm)
        if (farthest > 0 and f["empty_sector_fraction"] > .5
                and row["longest_radius_km"] > 4*farthest):
            remote.add(cm)

    def pairs(flags):
        return [[cm, 2*cm] for cm in sorted(flags) if 2*cm in flags]

    evidence = dict(repeated_oscillation_cm=pairs(clustered), extreme_extension_cm=pairs(remote),
                    measured_reversals=_reversals(field, data, [r["level_cm"] for r in standard]))
    review_lobes = [pair for pair in pairs(indented) if pair not in evidence["repeated_oscillation_cm"]]
    return dict(disposition="withhold" if not len(data.xy) or any(evidence.values()) else "inspect",
                review_lobes_cm=review_lobes, **evidence)
