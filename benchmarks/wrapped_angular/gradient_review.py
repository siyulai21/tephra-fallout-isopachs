"""Compare source-gradient fits with the registered crosswind-polar packets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.models.wrapped_angular.geometry import (
    BANDS, DEFAULT_CONTINUATION, SOURCE_GRADIENT, TILT_ONLY, source_window, upwind_variances,
)
from src.empirical_isopach.models.wrapped_angular.report import verified_release, wrapped_dataset
from src.empirical_isopach.thickness_area.estimates import verified_estimates
from src.empirical_isopach.visualization.deposit_field import read_grid
from .catalogue import result_home
from .field_validation import input_kinds, holdout_summary
from .gradient_maps import common_levels, loss_table, paired_plate


def read_json(folder, name):
    return json.loads((folder / name).read_text())


def membership(folder):
    return {k: (sorted(row["train"]), sorted(row["test"]))
            for k, row in read_json(folder, "partitions.json").items()}


def validate(folder, data, meta, mode):
    identity = read_json(folder, "artifacts.json")["identity"]
    if (identity["continuation"] != mode or identity["input_sha256"] != meta["input_sha256"]
            or not verified_release(folder, identity)
            or not verified_estimates(folder, folder / "volume-methods")):
        raise ValueError(f"Unverified edition at {folder}")
    report = read_json(folder, "report.json")
    if sorted(report["fit"]["training_rows"]) != sorted(data.row_ids):
        raise ValueError(f"An accepted row is missing at {folder}")
    return report, read_json(folder, "deposit.json"), read_grid(folder / "median-grid.npz")


def score_events(kinds, events, data):
    """Keep empty groups empty and give each populated fold the same weight."""
    values = dict(zip(data.row_ids, data.log_value, strict=True))
    events["measured"] = [kinds[i] == ("point", False) for i in events.row_id]
    events["minimum"] = [kinds[i][1] for i in events.row_id]
    delta = events.row_id.map(values) - np.log(events.bed_median_cm)
    events["bias"] = -delta
    events["absolute_error"] = delta.abs()
    events["shortfall"] = delta.clip(lower=0)
    for group in holdout_summary(kinds, events.to_dict("records")):
        if group["fold"] != "mean":
            continue
        part = events[events.design == group["design"]]
        group["measured_mae_log_cm"] = part[part.measured].groupby("fold").absolute_error.mean().mean()
        group["measured_bias_log_cm"] = part[part.measured].groupby("fold").bias.mean().mean()
        group["minimum_shortfall_log_cm"] = part[part.minimum].groupby("fold").shortfall.mean().mean()
        for kind in ("upper", "interval"):
            subset = part[part.kind == kind]
            group[kind] = len(subset)
            group[kind + "_negative_log_score"] = -subset.groupby("fold").log_score.mean().mean()
        yield group


def paired_summary(scores, candidate=SOURCE_GRADIENT):
    """Equal eruption weights. Deletion ranges describe sensitivity, not sampling intervals."""
    for (design, region), group in scores.groupby(["design", "region"]):
        for key in ("measured_negative_log_score", "measured_coverage50", "measured_coverage95",
                    "measured_mae_log_cm", "measured_bias_log_cm", "minimum_negative_log_score", "minimum_shortfall_log_cm",
                    "upper_negative_log_score", "interval_negative_log_score"):
            pairs = group.pivot(index="slug", columns="mode", values=key)
            if not pairs.isna().all(axis=1).equals(pairs.isna().any(axis=1)):
                raise ValueError("Missing paired score")
            pairs = pairs.dropna()
            if pairs.empty:
                continue
            delta = pairs[candidate] - pairs[DEFAULT_CONTINUATION]
            n = len(pairs)
            deleted = (delta.sum() - delta) / (n - 1) if n > 1 else None
            yield dict(mode=candidate, design=design, region=region, metric=key, cases=n,
                       released=pairs[DEFAULT_CONTINUATION].mean(), candidate=pairs[candidate].mean(),
                       difference=delta.mean(), decreased=(delta < -1e-8).sum(), increased=(delta > 1e-8).sum(),
                       drop_one_min=deleted.min() if n > 1 else None, drop_one_max=deleted.max() if n > 1 else None)


def shape_rows(field, receipt):
    """Vent-connected radial footprint. Flag re-entry separately, never change a contour."""
    r, z = field.radii, field.log10_cm
    angle = field.angles
    outer = receipt["outer_contour"]["level_cm"]
    inner = receipt["inner_contour"]["level_cm"]
    for cm in np.unique(np.r_[receipt["levels_cm"], 13.]):
        t = np.log10(cm)
        if t >= z[0, 0] or t <= z[-1].max():
            continue
        high = z >= t
        j = np.arange(len(angle))
        i = np.argmax(~high, axis=0) - 1
        fraction = (z[i, j] - t) / (z[i, j] - z[i + 1, j])
        first = r[i] + fraction * (r[i+1] - r[i])
        reentry = np.any(~high[:-1] & high[1:], axis=0)
        ring = Polygon(np.column_stack((first * np.sin(angle), first * np.cos(angle))))
        east, north = ring.centroid.coords[0]
        yield dict(
            level_cm=cm, mapped=bool(outer <= cm <= inner and cm != 13),
            nearest_km=first.min(), farthest_km=first.max(), west_km=first[3*len(first)//4],
            north_km=first[0], east_km=first[len(first)//4], south_km=first[len(first)//2],
            centroid_bearing_deg=np.rad2deg(np.arctan2(east, north)) % 360,
            centroid_shift_radii=np.hypot(east, north) / np.sqrt(ring.area / np.pi),
            hull_deficit=max(0., 1. - ring.area / ring.convex_hull.area), reentry_degrees=360. * reentry.mean(),
        )


def sector_volume(field, start, span, inner):
    """Integrate a wedge of the native log-bilinear surface, cutting cells at all three edges."""
    # Unwrap the gap rather than rounding it to whole grid bearings.
    step = 2 * np.pi / len(field.angles)
    t = start + (field.angles - start) % (2 * np.pi)
    t = np.unique(np.r_[start, t[t < start + span], start + span])
    r = np.r_[inner, field.radii[field.radii > inner]]
    i = np.searchsorted(field.radii, inner, side="right") - 1
    z = field.log10_cm
    f = (inner - field.radii[i]) / (field.radii[i+1] - field.radii[i])
    z = np.vstack((z[i] + f * (z[i+1] - z[i]), z[i+1:]))
    nodes, weights = np.polynomial.legendre.leggauss(4)
    dr, dt = np.diff(r)[:, None], np.diff(t)
    total = 0.
    for v, w in zip((nodes + 1) / 2, weights / 2, strict=True):
        j = (t[:-1] + v * dt) / step
        col = j.astype(int) % z.shape[1]
        plane = z[:, col] + (j % 1) * (z[:, (col+1) % z.shape[1]] - z[:, col])
        delta = np.diff(plane, axis=0)
        for u, a in zip((nodes + 1) / 2, weights / 2, strict=True):
            total += a * w * np.sum((r[:-1, None] + u * dr) * dr * dt * 10.**(plane[:-1] + u * delta))
    return total * 1e-5


def survey_gap(data, field, volume):
    """Expose unsupported volume. No survey statistic conditions a thickness prediction here."""
    x, y = data.xy.T
    physical = np.column_stack((x / field.axis, y * field.axis))
    away = np.linalg.norm(physical, axis=1) >= BANDS[1]
    angles = np.sort(np.arctan2(*physical[away].T) % (2*np.pi))
    if not len(angles):
        angles = np.zeros(1)
    gaps = np.diff(np.r_[angles, angles[0] + 2*np.pi])
    k = gaps.argmax()
    start, span = angles[k], gaps[k]
    v = sector_volume(field, start, span, BANDS[1])
    return dict(start_deg=np.rad2deg(start), end_deg=np.rad2deg(start + span) % 360,
                gap_deg=np.rad2deg(span), gap_km3=v, fraction_of_whole=v / volume)


def bearing_support(points):
    """Report the geometry prior on each ray, with and without the inner stations."""
    exterior = np.linalg.norm(points, axis=1) >= BANDS[1]
    all_sites = upwind_variances(points)
    outside = upwind_variances(points[exterior])
    # Index i refers to the opposing bearing for transport in direction i.
    for i in range(16):
        j = (i + 8) % 16
        yield dict(bearing_deg=22.5 * i, all_variance=all_sites[j], outside_variance=outside[j])


def directional_gaps(points, row_ids, folds):
    """Test an unsampled bearing using only the sites in that fold's training set."""
    r = np.linalg.norm(points, axis=1)
    azimuth = np.arctan2(*points.T)
    exterior = r >= BANDS[1]
    for key, (train, test) in folds.items():
        design, fold = key.split("-")
        use = np.isin(row_ids, train) & (r > 0)
        for i in np.flatnonzero(np.isin(row_ids, test)):
            same_ray = use & (np.cos(azimuth - azimuth[i]) >= np.cos(np.pi / 8))
            gap = exterior[i] and not np.any(same_ray & exterior)
            yield dict(design=design, fold=int(fold), row_id=row_ids[i], exterior_gap=bool(gap),
                       rim_only=bool(gap and same_ray.any()))


def refinement_rows(report):
    for step in report["joint_volume_refinement"]:
        for i, p in enumerate((.025, .5, .975)):
            a, b = step["population_quantiles_km3"]
            change = step["sample_refinement"]
            yield dict(draws_per_population=step["regional_draws_per_population"], probability=p,
                       first_km3=a[i], second_km3=b[i], pooled_km3=step["quantiles_km3"][i],
                       split=step["split_relative_difference"][i], relative_change=change[i] if change else None,
                       maximum_quadrature_error=step["maximum_field_quadrature_relative_difference"])


def summary(report, receipt, repeated):
    low, centre, high = receipt["thickness_band"]["volumes_km3"]
    lo, hi = report["conditional_interval95_km3"]
    return dict(
        input_sha256=report["input_sha256"], sites=report["observations"]["sites"],
        identical_by_construction=repeated, gradient_support=report["fit"].get("gradient_support", 0.),
        q25_map_km3=low, median_map_km3=centre, q75_map_km3=high, conditional_lo_km3=lo, conditional_hi_km3=hi,
        outer_cm=receipt["outer_contour"]["level_cm"], outer_sites=receipt["outer_contour"]["inside"],
        inner_cm=receipt["inner_contour"]["level_cm"], inner_sites=receipt["inner_contour"]["inside"],
        map_passed=receipt["integration_passed"] and receipt["thickness_band"]["passed"],
        draws_passed=report["draw_checks_passed"], prior_passed=report["prior_sensitivity"]["check"]["passed"],
        folds_passed=all(v["all_folds_passed"] for v in report["validation"].values()),
        **report["regional_numerics"], median_grid_sha256=receipt["median_grid_sha256"],
        heldout_sha256=report["artifacts_sha256"]["heldout.csv.gz"],
    )


def compare(record, scratch, output, maps, tables, tilt, refit=False, levels=None):
    slug = record["slug"]
    data, meta = audited_data(record["path"])
    kinds = input_kinds(record["path"].read_bytes())
    axis = EarthDomain.wgs84(meta["vent_lonlat"][1]).axis_scale
    # Every subset and test point is also outside the window. The additional
    # covariance and bed variance are then exactly zero throughout validation.
    physical = data.xy * [1 / axis, axis]
    local = source_window(physical) > 0.
    near = data.row_ids[local]
    # Even in subsets, fewer than three localities cannot identify a tilt.
    same_tilt = len(np.unique(data.xy[local], axis=0)) < 3
    unchanged = not local.any()
    reference = result_home(record)
    candidate = reference if unchanged else scratch / slug
    editions = [
        (DEFAULT_CONTINUATION, reference, False),
        (TILT_ONLY, reference if same_tilt else tilt / slug, same_tilt),
        (SOURCE_GRADIENT, candidate, unchanged),
    ]
    expected = membership(reference)
    tables["angular-support"].extend(dict(slug=slug, **row) for row in bearing_support(physical))
    coverage = pd.DataFrame(directional_gaps(physical, data.row_ids, expected))
    receipts, fields, keys = [], [], []
    for mode, folder, identical in editions:
        if refit and not identical and mode != DEFAULT_CONTINUATION:
            if folder.resolve() == reference.resolve():
                raise ValueError("Use a separate scratch directory")
            wrapped_dataset(record["path"], folder, continuation=mode, resume=True)
        if expected != membership(folder):
            raise ValueError(f"{slug} training or validation rows changed")
        report, receipt, field = validate(folder, data, meta, DEFAULT_CONTINUATION if identical else mode)
        receipts.append(receipt)
        fields.append(field)
        raw = pd.read_csv(folder / "heldout.csv.gz", converters={k: float for k in ("cdf", "bed_median_cm", "log_score")})
        raw = raw.merge(coverage, how="outer", on=["design", "fold", "row_id"], validate="one_to_one")
        if raw[["kind", "exterior_gap"]].isna().any().any():
            raise ValueError(f"{slug} test sites do not match archived forecasts")
        keys.append(raw[["design", "fold", "row_id", "kind"]].sort_values(["design", "fold", "row_id"]))
        if mode != DEFAULT_CONTINUATION:
            tables["predictions"].append(raw.assign(slug=slug, mode=mode))
        prefix = dict(slug=slug, mode=mode)
        tables["cases"].append({**prefix, **summary(report, receipt, identical)})
        tables["draw-refinement"].extend({**prefix, **row} for row in refinement_rows(report))
        tables["gaps"].append({**prefix, **survey_gap(data, field, receipt["median_map_volume_km3"])})
        inside = raw.row_id.isin(near)
        for region, subset in (("all", raw), ("inside", raw[inside]), ("outside", raw[~inside]),
                               ("exterior_gap", raw[raw.exterior_gap]), ("rim_only", raw[raw.rim_only])):
            if len(subset):
                tables["validation"].extend({**prefix, "region": region, **row}
                                            for row in score_events(kinds, subset.copy(), data))
        tables["contours"].extend({**prefix, **row} for row in shape_rows(field, receipt))
        volumes = pd.read_csv(folder / "volume-methods/volume-methods.csv")
        tables["volumes"].append(volumes.assign(**prefix))
    for key in keys[1:]:
        pd.testing.assert_frame_equal(keys[0].reset_index(drop=True), key.reset_index(drop=True))
    if levels:
        common_levels(output / (slug + "-common.jpg"), data, meta, receipts, fields, *levels)
    elif maps:
        size = 2 if unchanged else 3
        paired_plate(output / "maps" / (slug + ".jpg"), data, meta, receipts[:size], fields[:size], unchanged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True, help="Parent of native candidate packets by slug")
    parser.add_argument("--tilt", type=Path, required=True, help="Separate parent for tilt-only fits")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map", help="Render a single eruption without rewriting the tables")
    parser.add_argument("--common-levels", nargs=2, type=float, metavar=("LOW", "HIGH"),
                        help="Separate all-site diagnostic for --map, with the same display limits on each field")
    parser.add_argument("--skip-maps", action="store_true")
    parser.add_argument("--refit", action="store_true", help="Generate the required native candidate fits first")
    args = parser.parse_args()
    if args.scratch.resolve() == args.tilt.resolve():
        parser.error("Use separate destinations for each version")
    if args.common_levels and (not args.map or args.skip_maps):
        parser.error("Use --common-levels with --map")
    (args.output / "maps").mkdir(parents=True, exist_ok=True)
    tables = {k: [] for k in ("cases", "validation", "predictions", "contours", "volumes", "gaps",
                              "angular-support", "draw-refinement")}
    for record in sorted(datasets(), key=lambda r: r["slug"]):
        if args.map and record["slug"] != args.map:
            continue
        compare(record, args.scratch, args.output, not args.skip_maps, tables, args.tilt, args.refit,
                args.common_levels)
    if not tables["cases"]:
        raise ValueError("Unknown case")
    if not args.map:
        scores = pd.DataFrame(tables["validation"])
        loss_table(scores, args.output / "geographic.png")
        tables["summary"] = [
            row for candidate in (TILT_ONLY, SOURCE_GRADIENT)
            for row in paired_summary(scores[scores["mode"].isin([DEFAULT_CONTINUATION, candidate])], candidate)
        ]
        for key in ("cases", "validation", "contours", "summary", "gaps", "angular-support", "draw-refinement"):
            pd.DataFrame(tables[key]).to_csv(args.output / (key + ".csv"), index=False, float_format="%.12g")
        pd.concat(tables["volumes"]).to_csv(args.output / "volumes.csv", index=False, float_format="%.12g")
        pd.concat(tables["predictions"]).to_csv(
            args.output / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0},
        )


if __name__ == "__main__":
    main()
