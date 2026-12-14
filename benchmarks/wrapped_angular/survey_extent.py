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


def radial_cdf(radii, log_cm):
    """Cumulative volume on parallel rays. Break each ray at all grid knots."""
    annuli = radial_integral(radii[:-1, None], radii[1:, None], log_cm[:-1], log_cm[1:])
    cumulative = np.vstack([np.zeros(log_cm.shape[1]), annuli.cumsum(axis=0)])
    j = np.arange(log_cm.shape[1])

    def through(distance):
        r = np.broadcast_to(distance, j.shape)
        k = (np.searchsorted(radii, r, side="right") - 1).clip(0, len(radii) - 2)
        a = radii[k]
        t = (r - a) / (radii[k + 1] - a)
        y0 = log_cm[k, j]
        y1 = y0 + t * (log_cm[k + 1, j] - y0)
        return cumulative[k, j] + radial_integral(a, r, y0, y1)

    return cumulative[-1], through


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
    width = np.diff(bounds)
    nodes, weights = roots_legendre(order)
    integrals = np.zeros(7)
    for node, wt in zip(nodes, weights, strict=True):
        theta = bounds[:-1] + (.5 + .5 * node) * width
        w = .5 * wt * width
        angular = theta * (len(field.angles) / TAU)
        idx = np.floor(angular).astype(int)
        t = angular - idx
        y = field.log10_cm
        ray = (1. - t) * y[:, idx % y.shape[1]] + t * y[:, (idx + 1) % y.shape[1]]
        total, cdf = radial_cdf(r, ray * np.log(10.))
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
                      "outside_hull_km3", "outside_measured_hull_km3"]].to_numpy(float)
    # Uniform in log(1 + r/km). The Jacobian is r (1 + r) log(1 + R).
    k = np.log1p(field.radii[-1])
    for seed in (1807, 82279):
        a, u = qmc.Sobol(2, seed=seed).random_base2(power).T
        r = np.expm1(k * u)
        x, y = r * np.cos(TAU * a) * field.axis, r * np.sin(TAU * a) / field.axis
        wt = 10.**field.at_xy(x, y) * (TAU * r * k * (r + 1.)) * 1.e-5
        estimate = [wt.mean(), wt[r < radii.min()].sum() / len(wt), wt[r > radii.max()].sum() / len(wt)]
        estimate.extend(wt[~shapely.contains_xy(p, x, y)].sum() / len(wt) for p in hulls)
        error = np.max(abs(estimate - expected)) / expected[0]
        if not np.isfinite(error) or error > .002:
            raise ArithmeticError(f"{record['slug']} independent integral differs by {error}")
        yield error


def write_report(current):
    from .survey_extent_figure import plot
    current.to_csv(TABLE, index=False, float_format="%.12g", lineterminator="\n")
    plot(current, TABLE.with_suffix(".png"))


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
