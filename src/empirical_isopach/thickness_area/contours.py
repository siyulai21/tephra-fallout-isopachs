"""Regional isopach areas, enclosed column volumes and evidence for fitting each rank."""

import contourpy
import numpy as np
import pandas as pd
from scipy.special import roots_legendre
from shapely.geometry import LineString, MultiPoint

from ..visualization.deposit_field import PolarField


def regional_grid(field, deposit):
    """Remove only the source-local median-map increment on the published polar mesh."""
    if deposit.source is None or deposit.source["area_km2"] is None:
        return field
    x = field.radii[:, None] * np.sin(field.angles) * field.axis
    y = field.radii[:, None] * np.cos(field.angles) / field.axis
    xy = np.column_stack((x.ravel(), y.ravel()))
    local = np.flatnonzero(deposit.local(xy))
    z = field.log10_cm.flatten()
    for start in range(0, len(local), 96):
        indices = local[start : start + 96]
        z[indices] = deposit.regional.distribution(xy[indices]).quantile(0.5) / np.log(10.0)
    if np.min(field.log10_cm.ravel() - z) < -2e-7:
        raise ValueError("Local excess decreased the median thickness")
    return PolarField(field.radii, z.reshape(field.log10_cm.shape), field.axis)


def superlevels(field, levels, order=4):
    """Return area and integrated complete columns above each level, including all patches."""
    r = field.radii
    logt = field.log10_cm * np.log(10.0)
    delta = np.roll(logt, -1, axis=1) - logt
    offsets, weights = roots_legendre(order)
    offsets, weights = (offsets + 1.0) / 2.0, weights / 2.0
    angles = 2.0 * np.pi / logt.shape[1]
    lo = np.broadcast_to(r[:-1, None], logt[:-1].shape)
    dr = np.broadcast_to(np.diff(r)[:, None], lo.shape)
    cell_area = dr * (lo + dr / 2.0)
    area, enclosed = np.zeros(len(levels)), np.zeros(len(levels))
    total = 0.0

    def columns(radius, width, z0, dz):
        return width * sum(
            w * (radius + f * width) * np.exp(z0 + f * dz) for f, w in zip(offsets, weights, strict=True)
        )

    for offset, weight in zip(offsets, weights, strict=True):
        z = logt + offset * delta
        a, b = z[:-1], z[1:]
        dz = b - a
        mass = columns(lo, dr, a, dz)
        total += weight * mass.sum()
        for i, threshold in enumerate(np.log(levels)):
            full = (a >= threshold) & (b >= threshold)
            edge = (a >= threshold) != (b >= threshold)
            fraction = (threshold - a[edge]) / dz[edge]
            lower = np.where(a[edge] >= threshold, 0.0, fraction)
            upper = np.where(a[edge] >= threshold, fraction, 1.0)
            radius = lo[edge] + lower * dr[edge]
            width = (upper - lower) * dr[edge]
            area[i] += weight * (cell_area[full].sum() + (width * (radius + width / 2.0)).sum())
            enclosed[i] += weight * (
                mass[full].sum()
                + columns(radius, width, a[edge] + lower * dz[edge], (upper - lower) * dz[edge]).sum()
            )
    return angles * area, angles * enclosed * 1.0e-5, angles * total * 1.0e-5


def perimeter_coverage(field, levels, survey):
    """Length fraction of each complete contour inside the exterior-site hull in the equal-area chart."""
    hull = MultiPoint(survey).convex_hull
    angle = np.r_[field.angles, 2 * np.pi]
    closed = np.column_stack((field.log10_cm, field.log10_cm[:, 0]))
    contours = contourpy.contour_generator(x=angle, y=field.radii, z=closed)
    fractions = []
    for t in levels:
        length, covered = 0.0, 0.0
        for line in contours.lines(np.log10(t)):
            u, r = line.T
            xy = np.column_stack((r * np.sin(u) * field.axis, r * np.cos(u) / field.axis))
            if len(xy) > 1:
                segment = LineString(xy)
                length += segment.length
                covered += segment.intersection(hull).length
        fractions.append(min(1.0, covered / length) if length else 0.0)
    return np.array(fractions)


def rank_table(field, data):
    """Screen quarter-octaves using unambiguous observed and mapped sides at distinct locations."""
    measured = ~data.censored
    lower = np.where(measured | data.interval, data.log_value, -np.inf)
    upper = np.where(data.interval, data.interval_log_upper, data.log_value)
    finite = np.r_[lower[np.isfinite(lower)], upper[np.isfinite(upper)]]
    ranks = np.arange(np.floor(finite.min() / np.log(2.0) * 4), np.ceil(finite.max() / np.log(2.0) * 4) + 1)
    levels = 2.0 ** (ranks / 4.0)
    area, inside, total = superlevels(field, levels)
    coarse = PolarField(field.radii[::2], field.log10_cm[::2, ::2], field.axis)
    if coarse.radii[-1] != field.radii[-1]:
        raise ValueError("The refinement mesh must include the antipode")
    area2, inside2, total2 = superlevels(coarse, levels)
    site_z = field.at_xy(*data.xy.T) * np.log(10.0)
    geometry = perimeter_coverage(field, levels, data.xy)
    rows = []
    for i, (rank, level) in enumerate(zip(ranks, levels, strict=True)):
        logt = np.log(level)
        thicker = (lower >= logt) & (site_z >= logt)
        thinner = (upper < logt) & (site_z < logt)
        rows.append(
            dict(
                rank=int(rank),
                thickness_cm=level,
                area_km2=area[i],
                sqrt_area_km=np.sqrt(area[i]),
                enclosed_regional_km3=inside[i],
                coarse_area_km2=area2[i],
                coarse_enclosed_km3=inside2[i],
                area_refinement=abs(area2[i] - area[i]) / area[i] if area[i] > 0 else np.nan,
                perimeter_in_hull=geometry[i],
                reaches_earth_rim=bool((field.log10_cm[-1] >= np.log10(level)).any()),
                thicker_sites=len(np.unique(data.xy[thicker], axis=0)),
                thinner_sites=len(np.unique(data.xy[thinner], axis=0)),
                thicker_row_ids=" ".join(map(str, data.row_ids[thicker])),
                thinner_row_ids=" ".join(map(str, data.row_ids[thinner])),
            )
        )
    table = pd.DataFrame(rows)
    return table, total, total2


SCREENS = {"survey-majority": 0.5, "survey-90": 0.9, "site-brackets-only": 0.0}


def select_ranks(table, minimum_coverage):
    eligible = (
        (table.thicker_sites >= 3)
        & (table.thinner_sites >= 3)
        & (table.perimeter_in_hull >= minimum_coverage)
        & (table.area_refinement <= 0.05)
        & ~table.reaches_earth_rim
        & (table.area_km2 > 0)
    )
    ix = np.flatnonzero(eligible)
    runs = np.split(ix, np.flatnonzero(np.diff(ix) != 1) + 1)
    valid = [r for r in runs if len(r) >= 5 and np.all(np.diff(table.area_km2.to_numpy()[r]) < 0)]
    # A tie retains the thicker outer anchor, minimizing the amount of mapped extrapolation used as input.
    return max(valid, key=lambda r: (len(r), r[0]), default=np.array([], dtype=int))
