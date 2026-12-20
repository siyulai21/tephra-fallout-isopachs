"""Partition the published median field by observation geometry, without refitting."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from scipy.special import roots_legendre

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.report import digest
from src.empirical_isopach.visualization.deposit_field import read_grid

from .catalogue import ROOT, result_home

TABLE = ROOT / "comparisons/survey-extent.csv"
TAU = 2. * np.pi


@dataclass(frozen=True)
class Footprint:
    """Hull of unique survey locations in physical, equal-area kilometres."""

    equations: np.ndarray
    angles: np.ndarray
    area: float

    @classmethod
    def from_sites(cls, xy):
        pts = np.unique(xy, axis=0)
        if len(pts) < 3 or np.linalg.matrix_rank(pts - pts[0]) < 2:
            return cls(np.empty((0, 3)), np.array([]), 0.)
        hull = ConvexHull(pts)
        vertices = pts[hull.vertices]
        return cls(hull.equations, np.arctan2(*vertices.T) % TAU, float(hull.volume))

    def cut(self, theta, radius):
        """Clip rays to a convex polygon, even if the vent is outside."""
        if not self.area:
            return np.zeros_like(theta), np.zeros_like(theta)
        # Each facet requires slope * r + intercept <= 0 on the ray.
        slope = self.equations[:, :2] @ np.vstack([np.sin(theta), np.cos(theta)])
        intercept = self.equations[:, 2, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = -intercept / slope
        lower = np.max(np.where(slope < 0., cross, 0.), axis=0).clip(0., radius)
        upper = np.min(np.where(slope > 0., cross, radius), axis=0).clip(0., radius)
        upper[np.any((slope == 0.) & (intercept > 0.), axis=0)] = 0.
        return np.minimum(lower, upper), upper


def radial_integral(left, right, y0, y1):
    """Integrate r * exp(y) dr exactly for linear log thickness y within one cell.

    Evaluate from the thicker end so that exponentials only decay. The limit at
    zero slope is the area of the annulus per radian times its thickness.
    """
    t = np.abs(y1 - y0)
    small = t < .001
    safe = np.where(small, 1., t)
    f = -np.expm1(-safe) / safe
    g = (f - np.exp(-safe)) / safe
    u = t[small]
    f[small] = 1. + u * (-.5 + u * (1./6 + u * (-1./24 + u/120)))
    g[small] = .5 + u * (-1./3 + u * (1./8 + u * (-1./30 + u/144)))
    distance = right - left
    centre = np.where(y1 > y0, right * f - distance * g, left * f + distance * g)
    return distance * np.exp(np.maximum(y0, y1)) * centre


def sublevel_pieces(r, values, mask, cutoff):
    """Clip each radial cell to mask < cutoff and interpolate values at both ends."""
    below = mask < cutoff
    change = below[1:] != below[:-1]
    fraction = np.zeros_like(mask[:-1], dtype=float)
    np.divide(cutoff - mask[:-1], np.diff(mask, axis=0), out=fraction, where=change)
    crossing = r[:-1, None] + fraction * np.diff(r)[:, None]
    y = values[:-1] + fraction * np.diff(values, axis=0)
    a = np.where(below[:-1], r[:-1, None], crossing)
    b = np.where(below[1:], r[1:, None], crossing)
    ya = np.where(below[:-1], values[:-1], y)
    yb = np.where(below[1:], values[1:], y)
    return a, b, ya, yb


def radial_cdf(radii, log_cm, pieces=None):
    """Cumulative volume on parallel rays, optionally restricted to part of each cell."""
    if pieces is None:
        r = np.broadcast_to(radii[:, None], log_cm.shape)
        left, right = r[:-1], r[1:]
        y0, y1 = log_cm[:-1], log_cm[1:]
    else:
        left, right, y0, y1 = pieces
    annuli = radial_integral(left, right, y0, y1)
    cumulative = np.vstack([np.zeros(log_cm.shape[1]), annuli.cumsum(axis=0)])
    j = np.arange(log_cm.shape[1])

    def through(distance):
        r = np.broadcast_to(distance, j.shape)
        k = (np.searchsorted(radii, r, side="right") - 1).clip(0, len(radii) - 2)
        a = left[k, j]
        r = np.clip(r, a, right[k, j])
        t = (r - radii[k]) / (radii[k + 1] - radii[k])
        y = log_cm[k, j] + t * (log_cm[k + 1, j] - log_cm[k, j])
        return cumulative[k, j] + radial_integral(a, r, y0[k, j], y)

    return cumulative[-1], through


def angular_rays(field, bounds, order):
    """Log thickness along all rays for one angular node in each sector."""
    width = np.diff(bounds)
    nodes, weights = roots_legendre(order)
    for node, wt in zip(nodes, weights, strict=True):
        theta = bounds[:-1] + (.5 + .5 * node) * width
        w = .5 * wt * width
        angular = theta * (len(field.angles) / TAU)
        idx = np.floor(angular).astype(int)
        t = angular - idx
        y = field.log10_cm
        ray = (1. - t) * y[:, idx % y.shape[1]] + t * y[:, (idx + 1) % y.shape[1]]
        yield theta, w, ray * np.log(10.)


def largest_gap(field, sites, order=4):
    """Bulk volume between the two most separated adjacent survey bearings.

    Use physical equal-area east/north kilometres as in assess(). A station
    at the vent has no bearing. Resolve exact ties by smallest start angle.
    """
    points = np.asarray(sites, float)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite east/north coordinates")
    off = points[np.any(points != 0., axis=1)]
    if not len(off):
        raise ValueError("No station bearing away from the vent")
    angles = np.unique(np.arctan2(*off.T) % TAU)
    widths = np.diff(np.r_[angles, angles[0] + TAU])
    i = widths.argmax()
    start, width = angles[i], widths[i]
    end = (start + width) % TAU
    bounds = np.unique(np.r_[field.angles, start, end, TAU])
    volume = total = 0.
    for theta, weights, log_cm in angular_rays(field, bounds, order):
        radial, _ = radial_cdf(field.radii, log_cm)
        terms = weights * radial
        total += terms.sum()
        volume += terms[(theta - start) % TAU < width].sum()
    return dict(start_deg=np.degrees(start), width_deg=np.degrees(width),
                gap_km3=volume * 1.e-5, fraction=volume / total)


def integrate_regions(field, sites, measured, order):
    """Integrate the same bilinear log surface used to draw the isopachs."""
    r = field.radii
    if not len(sites) or r[0] != 0 or not np.all(np.diff(r) > 0):
        raise ValueError("Expected a survey and an increasing grid from the vent")
    distance = np.linalg.norm(sites, axis=1)
    if distance.max() > r[-1]:
        raise ValueError("An observation lies outside the mapped domain")
    hulls = [Footprint.from_sites(group) for group in (sites, sites[measured])]
    # An active edge changes only at a hull vertex. Split there as well as
    # at angular grid lines. This handles very narrow and off-centre hulls.
    bounds = np.unique(np.r_[field.angles, hulls[0].angles, hulls[1].angles, TAU])
    integrals = np.zeros(7)
    for theta, w, ray in angular_rays(field, bounds, order):
        total, cdf = radial_cdf(r, ray)
        amounts = [total, cdf(distance.min()), total - cdf(distance.max())]
        for hull in hulls:
            a, b = hull.cut(theta, r[-1])
            amounts.extend([cdf(b) - cdf(a), .5 * (b - a) * (b + a)])
        integrals += np.array(amounts) @ w
    # Each hull contributes thickness times area in cm km² and area in km².
    all_area, bed_area = integrals[[4, 6]]
    v, inner, beyond, inside, bed = integrals[[0, 1, 2, 3, 5]] * 1.e-5
    area_error = max(abs(area - h.area) / max(h.area, 1.e-10)
                     for area, h in zip((all_area, bed_area), hulls, strict=True))
    metrics = dict(
        grid_km3=v, inside_nearest_km3=inner, beyond_farthest_km3=beyond,
        outside_hull_km3=v - inside, outside_measured_hull_km3=v - bed,
    )
    return metrics, [h.area for h in hulls], area_error


def assess(field, sites, measured):
    """Refine quadrature, checking both the geometry and the thickness integrals."""
    coarse, _, _ = integrate_regions(field, sites, measured, 3)
    for order in (6, 12, 24, 48):
        fine, areas, area_error = integrate_regions(field, sites, measured, order)
        total = fine["grid_km3"]
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Expected a finite positive map integral")
        difference = max(abs(fine[k] - coarse[k]) for k in fine) / total
        if difference < 1.e-5 and area_error < 1.e-5:
            break
        coarse = fine
    else:
        raise ArithmeticError(f"Footprint integration failed ({difference=}, {area_error=})")
    f = {k.removesuffix("_km3") + "_fraction": v / total for k, v in fine.items() if k != "grid_km3"}
    if not (-1.e-9 <= f["beyond_farthest_fraction"] <= f["outside_hull_fraction"] + 1.e-9
            and f["outside_hull_fraction"] <= f["outside_measured_hull_fraction"] + 1.e-9 <= 1. + 2.e-9):
        raise ArithmeticError("Inconsistent nested footprint volumes")
    distances = np.linalg.norm(sites, axis=1)
    return dict(
        sites=len(sites), unique_positions=len(np.unique(sites, axis=0)),
        measured_positions=len(np.unique(sites[measured], axis=0)),
        nearest_radius_km=distances.min(), farthest_radius_km=distances.max(),
        hull_km2=areas[0], measured_hull_km2=areas[1], **fine, **f,
        angular_order=order, max_change_fraction=difference, max_relative_area_error=area_error,
    )


def thin_regions(field, sites, stats):
    """Partition the volume with total thickness < 1 cm by survey region."""
    r, y = field.radii, field.log10_cm
    hull = Footprint.from_sites(sites)
    far = stats["farthest_radius_km"]
    # Within a sector, no radial knot changes side of the threshold.
    following = np.roll(y, -1, axis=1)
    i, j = np.where((y < 0) != (following < 0))
    crossings = (j + y[i, j] / (y[i, j] - following[i, j])) * TAU / y.shape[1]
    bounds = np.unique(np.r_[field.angles, hull.angles, crossings, TAU])

    def integrate(order):
        sums = np.zeros(4)
        for theta, w, ray in angular_rays(field, bounds, order):
            pieces = sublevel_pieces(r, ray, ray, 0.)
            volume, cdf = radial_cdf(r, ray, pieces)
            a, b = hull.cut(theta, r[-1])
            # Area of the complementary thick intervals, even for detached rings.
            lo, hi = pieces[:2]
            area = .5 * ((lo - r[:-1, None]) * (lo + r[:-1, None])
                         + (r[1:, None] - hi) * (r[1:, None] + hi)).sum(axis=0)
            sums += np.array([volume, cdf(b) - cdf(a), cdf(far), area]) @ w
        thin, inside, within = sums[:3] * 1.e-5
        return np.array([thin, inside, within - inside, thin - within, sums[3]])

    total = stats["grid_km3"]
    coarse = integrate(3)
    for order in (6, 12, 24, 48):
        fine = integrate(order)
        change = np.abs(fine - coarse)
        error = change[:4].max() / total
        if error < 1.e-5 and change[4] < 1.e-5 * max(fine[4], 1.):
            break
        coarse = fine
    else:
        raise ArithmeticError(f"Thin volume or threshold area did not converge ({change=})")
    thin, inside, between, beyond, area = fine
    parts = fine[1:4]
    regions = np.array([total - stats["outside_hull_km3"],
                        stats["outside_hull_km3"] - stats["beyond_farthest_km3"],
                        stats["beyond_farthest_km3"]])
    if (not np.isfinite(fine).all() or min(parts) < -1.e-9 * total
            or max(parts - regions) > 1.e-5 * total or thin + 1.e-5 * area > 1.00001 * total):
        raise ArithmeticError("Inconsistent thin and total volumes")
    return dict(area_ge_1cm_km2=area, thin_km3=thin, thin_inside_hull_km3=inside,
                thin_between_km3=between, thin_beyond_farthest_km3=beyond,
                thin_fraction=thin / total, thin_beyond_farthest_fraction=beyond / total,
                thin_order=order, thin_max_change_fraction=error)


def case_result(record, folder=None):
    folder = result_home(record) if folder is None else Path(folder)
    data, meta = audited_data(record["path"])
    receipt = json.loads((folder / "deposit.json").read_text(encoding="utf-8"))
    grid = folder / "median-grid.npz"
    if (meta["input_sha256"] != receipt["input_sha256"]
            or digest(grid) != receipt["median_grid_sha256"]):
        raise ValueError(f"{record['slug']} input or grid differs from the map receipt")
    field = read_grid(grid)
    domain = EarthDomain.wgs84(meta["vent_lonlat"][1])
    if not np.allclose([field.axis, field.radii[-1]], [domain.axis_scale, domain.rho_max], rtol=1.e-10):
        raise ValueError(f"{record['slug']} has an unexpected map projection")
    sites = data.xy * [1. / field.axis, field.axis]
    measured = ~(data.censored | data.reported_minimum)
    stats = assess(field, sites, measured)
    stats.update(thin_regions(field, sites, stats))
    relative = stats["grid_km3"] / receipt["median_map_volume_km3"] - 1.
    if abs(relative) > 1.e-5:
        raise ArithmeticError(f"{record['slug']} total disagrees with the published grid by {relative}")
    return dict(eruption=record["slug"], input_sha256=meta["input_sha256"],
                grid_sha256=receipt["median_grid_sha256"], **stats)


def table():
    return pd.DataFrame([case_result(r) for r in sorted(datasets(), key=lambda r: r["slug"])])


def verify(current, path=TABLE):
    archived = pd.read_csv(path)
    pd.testing.assert_frame_equal(archived, current, rtol=2.e-7, atol=1.e-9, check_dtype=False)


def independent_check(record, stats, power=19):
    """Scrambled Sobol integration with independent polygon membership in raw chart coordinates."""
    import shapely
    from scipy.stats import qmc

    data, _ = audited_data(record["path"])
    field = read_grid(result_home(record) / "median-grid.npz")
    measured = ~(data.censored | data.reported_minimum)
    hulls = [shapely.MultiPoint(pts).convex_hull for pts in (data.xy, data.xy[measured])]
    radii = np.hypot(data.xy[:, 0] / field.axis, data.xy[:, 1] * field.axis)
    expected = stats[["grid_km3", "inside_nearest_km3", "beyond_farthest_km3",
                      "outside_hull_km3", "outside_measured_hull_km3", "thin_km3",
                      "thin_inside_hull_km3", "thin_between_km3", "thin_beyond_farthest_km3"]].to_numpy(float)
    # Uniform in log(1 + r/km). The Jacobian is r (1 + r) log(1 + R).
    k = np.log1p(field.radii[-1])
    for seed in (1807, 82279):
        a, u = qmc.Sobol(2, seed=seed).random_base2(power).T
        r = np.expm1(k * u)
        x, y = r * np.cos(TAU * a) * field.axis, r * np.sin(TAU * a) / field.axis
        cm = 10.**field.at_xy(x, y)
        wt = cm * (TAU * r * k * (r + 1.)) * 1.e-5
        estimate = [wt.mean(), wt[r < radii.min()].sum() / len(wt), wt[r > radii.max()].sum() / len(wt)]
        inside, measured = [shapely.contains_xy(p, x, y) for p in hulls]
        thin, far = cm < 1., r > radii.max()
        estimate.extend(wt[mask].sum() / len(wt) for mask in (
            ~inside, ~measured, thin, thin & inside, thin & ~inside & ~far, thin & far))
        error = np.max(abs(estimate - expected)) / expected[0]
        if not np.isfinite(error) or error > .002:
            raise ArithmeticError(f"{record['slug']} independent integral differs by {error}")
        yield error


def write_report(current):
    from .survey_extent_figure import plot
    current.to_csv(TABLE, index=False, float_format="%.12g", lineterminator="\n")
    plot(current, TABLE.with_suffix(".png"))
    plot(current, TABLE.with_name("thin-fallout.png"), thin=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--output", type=Path)
    parser.add_argument("--cross-check", action="store_true", help="Also run two independent spatial integrations")
    args = parser.parse_args()
    current = table()
    if args.verify:
        verify(current)
    elif args.write:
        write_report(current)
    else:
        current.to_csv(args.output, index=False, float_format="%.12g", lineterminator="\n")
    if args.cross_check:
        lookup = current.set_index("eruption")
        worst = max((err, r["slug"]) for r in datasets()
                    for err in independent_check(r, lookup.loc[r["slug"]]))
        print(f"Largest difference relative to map volume: {worst[0]:.5%} ({worst[1]}).")
    print(f"Checked survey extent on {len(current)} whole-Earth median grids.")


if __name__ == "__main__":
    main()
