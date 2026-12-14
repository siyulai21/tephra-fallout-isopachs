"""Position-only 29-survey prior assessment, including a global sector witness."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.core.observations import read_observations
from src.empirical_isopach.models.wrapped_angular import geometry as production
from src.empirical_isopach.models.wrapped_angular.regional import ARCHIVES, GEOMETRIES as GRID
from .enco_radial_prior import (
    ARCS, CAPS, GEOMETRIES, REACHES, SCALES, TOLERANCE, contraction,
    profiles, residual, still_air, wedge,
)
from .enco_tail import cases


HISTORY = (Path(__file__).resolve().parents[2] /
           "comparisons/wrapped-angular-covariance/enco-tail/posterior-tails.csv")
MODES = (production.LOCAL_DIRECTION, production.NORMALIZED_TRANSPORT, production.TAPERED_ADVECTION)
REFERENCE = "zero-inner-zero-support"
LOCATIONS = ("nearest", "median", "farthest")
LABELS = [f"{d:g}km" for d in ARCS]+["antipode"]
SHAPES = np.asarray(production.SHAPES)


def validate_prior():
    """The shape and regional prior grids are part of the scientific claim."""
    np.testing.assert_array_equal(GRID, GEOMETRIES)
    np.testing.assert_array_equal(production.SCALES, SCALES)
    np.testing.assert_array_equal(np.unique(SHAPES[:, 0]), REACHES)
    np.testing.assert_array_equal(np.unique(SHAPES[:, 1]), [0., .6, .9, .98])
    np.testing.assert_allclose(sum(p for _, _, p in ARCHIVES), 1., rtol=0., atol=1.e-15)
    if len(SHAPES) != 294 or len(production.NOISES) != 4:
        raise ValueError("Changed regional prior")


def inputs(root):
    """Check historical bytes. After parsing, forward only positions and vent."""
    records = cases(root)
    identity = pd.read_csv(HISTORY, usecols=["slug", "input_sha256"]).drop_duplicates()
    if len(records) != 29 or len(identity) != 29 or set(records) != set(identity.slug):
        raise ValueError("Require exactly the historical 29-survey edition")
    yield REFERENCE, "", np.empty((0, 2)), (0., 0.)
    for slug, digest in sorted(identity.itertuples(index=False, name=None)):
        survey, metadata = read_observations(records[slug]["path"])
        if digest != metadata["input_sha256"]:
            raise ValueError(f"Changed input at {slug}")
        xy = survey.xy[np.argsort(survey.row_ids)]
        yield slug, digest, xy, tuple(metadata["vent_lonlat"])


def spatial_laws(xy, domain):
    if not len(xy):
        return tuple(production.Continuation(mode, 0., (0.,)*16) for mode in
                     (production.CROSSWIND_POLAR, *MODES[1:]))
    laws = tuple(production.Continuation.from_training(mode, xy, domain.axis_scale) for mode in MODES)
    for law in laws[1:]:
        if ((law.inner_radius_km, law.support, law.upwind_variance)
                != (laws[0].inner_radius_km, laws[0].support, laws[0].upwind_variance)):
            raise ValueError("Different spatial prior on changing the transport law")
    expected = production.LOCAL_DIRECTION if laws[0].support else production.CROSSWIND_POLAR
    if laws[0].mode != expected:
        raise ValueError("Unexpected local support rule")
    return laws


def arc_grid(domain, site_r):
    """Surface distances. Use median arc, including for an even number of rows."""
    R = domain.authalic_radius_km
    d = np.r_[ARCS, np.pi*R]
    r = 2.*R*np.sin(d/(2.*R))
    r[-1] = domain.rho_max
    if not len(site_r):
        return LABELS, d, r, np.full_like(d, np.nan)
    nearest, middle, farthest = np.quantile(domain.arc_km(site_r), [0., .5, 1.])
    d = np.r_[d, nearest, middle, farthest]
    r = np.r_[r, site_r.min(), 2.*R*np.sin(middle/(2.*R)), site_r.max()]
    gap = np.maximum.reduce((nearest-d, d-farthest, np.zeros_like(d)))
    return [*LABELS, *LOCATIONS], d, r, gap


def error(calculated, expected):
    difference = np.abs(np.asarray(calculated)-expected)
    discrepancy = np.max(difference)
    if not np.isfinite(discrepancy) or discrepancy > TOLERANCE:
        raise ArithmeticError(f"Independent radial check differs by {discrepancy!r}")
    return float(discrepancy)


def check_direct(xy, domain, design, laws, variance):
    """Reconstruct direct random-coefficient moments and a set of pair distances."""
    w = None
    for law in laws:
        actual = production.basis(xy, domain.axis_scale, *design, "wrapped", law)
        np.testing.assert_array_equal(actual[:, 0], 4.)
        if w is not None:
            np.testing.assert_array_equal(w, actual[:, 1:])
        w = actual[:, 1:]
    # The first test location must be the vent.
    np.testing.assert_array_equal(xy[0], [0., 0.])
    direct_increment = np.sum((w-w[0])**2, axis=1)
    errors = {}
    norm = lambda a: np.sum(a*a, axis=1)
    pair = norm(w-np.roll(w, 1, axis=0))
    for cap in (None, *CAPS):
        if cap is None:
            u, v = w, variance
        else:
            f = contraction(direct_increment, cap)
            u, v = w[0]+f[:, None]*(w-w[0]), variance.shrink(cap)
            key = "pair_variance_increase"
            change = norm(u-np.roll(u, 1, axis=0))-pair
            errors[key] = max(errors.get(key, 0.), error(np.maximum(change, 0.), 0.))
            if np.max(v.increment) > 2.*np.log(cap)+TOLERANCE:
                raise ArithmeticError("The mean-ratio regularizer exceeded its cap")
        for key, lhs, rhs in (
            ("zero", v.zero, norm(u[:, :7])),
            ("angular", v.angular, norm(u[:, 7:119])),
            ("local", v.local, norm(u[:, 119:])),
            ("total", v.total, norm(u)),
            ("increment", v.increment, norm(u-u[0])),
            ("covariance", v.covariance, u@u[0]),
        ):
            errors[key] = max(errors.get(key, 0.), error(lhs, rhs))
    return errors


def sign_summary(x, name):
    x = np.asarray(x)
    out = {name+"_min": x.min(), name+"_max": x.max(), name+"_median": np.median(x)}
    # Treat differences within tolerance as unresolved for *direction*.
    out.update({f"{name}_below": np.mean(x < -TOLERANCE),
                f"{name}_above": np.mean(x > TOLERANCE)})
    for factor in CAPS:
        out[f"{name}_below_{int(factor)}"] = np.mean(x < -np.log(factor))
        out[f"{name}_above_{int(factor)}"] = np.mean(x > np.log(factor))
    return out


def station_summary(key, v):
    return dict(**key, rows=len(v.total), **sign_summary(v.delta, "delta"),
                **sign_summary(v.increment/2., "half_increment"),
                **sign_summary(v.delta-v.increment/2., "difference"))


def still_air_profiles(key, arc, r, scale, profile):
    """Compare physical ratios to the same explicitly decreasing reference trend."""
    axis = np.column_stack((np.zeros_like(r), r))
    direct = production.transported_mean(axis, 1., scale)[SHAPES[:, 1] == 0.]
    for reach, logged in zip(REACHES, direct, strict=True):
        g = still_air(r, scale, reach)
        discrepancy = error(logged-logged[0], g)
        if not np.all(np.diff(g) < 0.):
            raise ArithmeticError("Still-air reference must strictly decrease")
        data = {"location": LABELS, "arc_km": arc, "radius_km": r,
                "reach_km": reach, "trend_max_difference": discrepancy}
        m, h = profile["log_ratio_of_means"], profile["log_mean_of_ratio"]
        for prefix in ("", "cap2_", "cap10_", "mix_"):
            data[prefix+"log_ratio_of_means"] = g+profile[prefix+"log_ratio_of_means"]
            data[prefix+"log_mean_of_ratio"] = g+profile[prefix+"log_mean_of_ratio"]
        data.update(log_median_ratio=g, centered_means_log_median=g-m,
                    centered_means_log_mean_of_ratio=g-m+h,
                    centered_ratio_log_median=g-h,
                    centered_ratio_log_ratio_of_means=g-h+m)
        yield pd.DataFrame({**key, **data})


def radial_tables(slug, domain, sites, laws):
    station_r = domain.rho(sites)
    label, arc, r, outside = arc_grid(domain, station_r)
    angle = np.arange(len(r))*2.637
    grid = np.column_stack((r*np.sin(angle)*domain.axis_scale, r*np.cos(angle)/domain.axis_scale))
    xy = np.vstack((grid, sites))
    results, summary, checks, air = [], [], [], []
    for scale, geom in product(SCALES, GEOMETRIES):
        key = dict(slug=slug, scale_km=scale, amplitude=geom[0], power=geom[1])
        design = (scale, *geom)
        settings = (*design, laws[0].inner_radius_km, laws[0].support)
        direct = residual(np.r_[r, station_r], *settings)
        check = check_direct(xy, domain, design, laws, direct)
        var = residual(r, *settings)
        profile = profiles(var)
        fields = dict(location=label, arc_km=arc, radius_km=r, outside_radial_span_km=outside)
        results.append(pd.DataFrame({**key, **fields, **profile}))
        if len(sites):
            summary.append(station_summary(key, residual(station_r, *settings)))
        else:
            air.extend(still_air_profiles(key, arc, r, scale, profile))
        b = np.sqrt(var.increment)
        w = profile["mix_log_ratio_halfwidth95"]
        random = b > 0.
        if np.any(w[~random] != 0.) or np.max(profile["mix_log_mean_of_ratio"]) > np.log(6.)+TOLERANCE:
            raise ArithmeticError("Invalid prior mixture")
        q = sum(.5*ndtr(w[random]/np.sqrt(var.shrink(cap).increment[random])) for cap in CAPS)
        checks.append(dict(**key, rows=len(xy), **check, cdf_error=error(q, .975)))
    return results, summary, checks, air


def shape_mass(law):
    """Sum over all noise, preservation and residual settings, with equal group choices."""
    target = (SHAPES[:, 0] == 30.) & (SHAPES[:, 1] == .98)
    prob = np.exp(law.log_shape_prior).reshape(3, -1)
    np.testing.assert_allclose(prob.sum(axis=0), production.PRIOR, rtol=0., atol=1.e-15)
    np.testing.assert_equal(len(np.flatnonzero(target)), 16)
    mix = sum(p for scale, _, _, (_, _, p) in product(SCALES, GRID, production.NOISES, ARCHIVES)
              if scale == 192.)/(len(SCALES)*len(GRID)*len(production.NOISES))
    total = prob[:, target].sum()*mix
    np.testing.assert_allclose(total, 1./96., rtol=0., atol=1.e-15)
    return total


def wedge_controls():
    """Evaluate every branch on an independent grid spanning the selected wedge."""
    which = np.flatnonzero((SHAPES[:, 0] == 30.) & (SHAPES[:, 1] == .98))
    bearings = SHAPES[which, 2]
    radii, angle = np.meshgrid(np.linspace(800., 900., 5), np.deg2rad(np.linspace(-.5, .5, 5)))
    theta = angle.ravel()+bearings[:, None]
    xy = np.stack((np.sin(theta), np.cos(theta)), axis=-1)*radii.ravel()[None, :, None]
    domain = EarthDomain.wgs84(0.)
    table = wedge(domain.authalic_radius_km)
    rows = []
    for mode, unresolved in product(MODES, (0., 1.)):
        law = production.Continuation(mode, 0., (unresolved,)*16, 1.)
        active = "archived" if mode == MODES[0] else mode
        minimum = next(item["log_trend_lower"] for item in table if item["mode"] == active)
        logged = production.transported_mean(xy.reshape(-1, 2), 1., 192., law)
        aligned = logged.reshape(3, len(SHAPES), 16, -1)[:, which, np.arange(16), :]
        for block, values in enumerate(aligned):
            gap = values.min()-minimum
            if not np.isfinite(gap) or gap < -TOLERANCE:
                raise ArithmeticError("Transport wedge check failed")
            rows.append(dict(mode=active, unresolved=unresolved, branch=block,
                             cases=values.size, minimum_log_trend=values.min(),
                             minimum_log_slack=gap, shape_mass=shape_mass(law)))
    for item in table:
        item.update(mass=1./96., probability_lower=(1./192. if item["log_excess"] > 0. else 0.))
    return pd.DataFrame(table), pd.DataFrame(rows)


def write(output, name, table, *, compress=False):
    extension = ".csv.gz" if compress else ".csv"
    compression = {"method": "gzip", "mtime": 0} if compress else None
    table.to_csv(output/(name+extension), index=False, float_format="%.15g", compression=compression)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    validate_prior()
    index, detail, station, checks, reference = [], [], [], [], []
    for slug, digest, sites, vent in inputs(args.root):
        domain = EarthDomain.wgs84(vent[1])
        laws = spatial_laws(sites, domain)
        rows, summary, check, air = radial_tables(slug, domain, sites, laws)
        masses = [shape_mass(law) for law in laws]
        index.append(dict(slug=slug, input_sha256=digest, rows=len(sites),
                          distinct=len(np.unique(sites, axis=0)), vent_lon=vent[0], vent_lat=vent[1],
                          axis=domain.axis_scale, archived=laws[0].mode,
                          inner_radius_km=laws[0].inner_radius_km, support=laws[0].support,
                          min_shape_mass=min(masses), max_shape_mass=max(masses)))
        detail.extend(rows)
        station.extend(summary)
        checks.extend(check)
        reference.extend(air)
        print(slug, len(sites), max(r["total"] for r in check), flush=True)
    bounds, sectors = wedge_controls()
    args.output.mkdir(exist_ok=True, parents=True)
    write(args.output, "surveys", pd.DataFrame(index))
    write(args.output, "station-summary", pd.DataFrame(station))
    write(args.output, "checks", pd.DataFrame(checks))
    write(args.output, "profiles", pd.concat(detail), compress=True)
    write(args.output, "still-air", pd.concat(reference), compress=True)
    write(args.output, "wedge", bounds)
    write(args.output, "sector-checks", sectors)


if __name__ == "__main__":
    main()
