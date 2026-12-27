"""Compare registered fields to their signed predecessors on identical training and test rows."""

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
    BANDS, CROSSWIND_POLAR, LOCAL_DIRECTION, directional_support,
)
from src.empirical_isopach.models.wrapped_angular.report import verified_release
from src.empirical_isopach.thickness_area.estimates import verified_estimates
from src.empirical_isopach.visualization.deposit_field import read_grid
from . import wrapped_records
from .catalogue import result_home
from .field_validation import input_kinds, holdout_summary
from .local_maps import paired_plate


def read_json(folder, name):
    return json.loads((folder / name).read_text())


def membership(folder):
    return {k: (sorted(row["train"]), sorted(row["test"]))
            for k, row in read_json(folder, "partitions.json").items()}


def validate(folder, data, meta, mode):
    identity = read_json(folder, "artifacts.json")["identity"]
    if (identity["continuation"] != mode or identity["input_sha256"] != meta["input_sha256"]
            or not verified_release(folder, identity)
            or not verified_estimates(folder, folder / "volume-methods", archived=True)):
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


def paired_summary(scores, candidate=LOCAL_DIRECTION):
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
            delta = pairs[candidate] - pairs[CROSSWIND_POLAR]
            n = len(pairs)
            deleted = (delta.sum() - delta) / (n - 1) if n > 1 else None
            yield dict(mode=candidate, design=design, region=region, metric=key, cases=n,
                       released=pairs[CROSSWIND_POLAR].mean(), candidate=pairs[candidate].mean(),
                       difference=delta.mean(), decreased=(delta < -1e-8).sum(), increased=(delta > 1e-8).sum(),
                       drop_one_min=deleted.min() if n > 1 else None, drop_one_max=deleted.max() if n > 1 else None)


def shape_rows(field, receipt):
    """Vent-connected radial footprint. Flag re-entry separately, never change a contour."""
    r, z = field.radii, field.log10_cm
    angle = field.angles
    outer = receipt["outer_contour"]["level_cm"]
    inner = receipt["inner_contour"]["level_cm"]
    for cm in np.unique(np.r_[receipt["levels_cm"], 1., 2., 4., 8., 12., 13., 14., 16., 32., 64., 128.]):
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
            level_cm=cm, mapped=bool(inner and outer <= cm <= inner and cm in receipt["levels_cm"]),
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


def summary(report, receipt, repeated):
    low, centre, high = receipt["thickness_band"]["volumes_km3"]
    lo, hi = report["conditional_interval95_km3"]
    return dict(
        input_sha256=report["input_sha256"], sites=report["observations"]["sites"],
        identical_by_construction=repeated, directional_support=report["fit"].get("directional_support", 0.),
        q25_map_km3=low, median_map_km3=centre, q75_map_km3=high, conditional_lo_km3=lo, conditional_hi_km3=hi,
        outer_cm=receipt["outer_contour"]["level_cm"], outer_sites=receipt["outer_contour"]["inside"],
        inner_cm=receipt["inner_contour"]["level_cm"], inner_sites=receipt["inner_contour"]["inside"],
        map_passed=receipt["integration_passed"] and receipt["thickness_band"]["passed"],
        draws_passed=report["draw_checks_passed"], prior_passed=report["prior_sensitivity"]["check"]["passed"],
        folds_passed=all(v["all_folds_passed"] for v in report["validation"].values()),
        **report["regional_numerics"], median_grid_sha256=receipt["median_grid_sha256"],
        heldout_sha256=report["artifacts_sha256"]["heldout.csv.gz"],
    )


def compare(record, baseline, output, tables):
    slug = record["slug"]
    data, meta = audited_data(record["path"])
    kinds = input_kinds(record["path"].read_bytes())
    axis = EarthDomain.wgs84(meta["vent_lonlat"][1]).axis_scale
    physical = data.xy * [1 / axis, axis]
    near = data.row_ids[np.linalg.norm(physical, axis=1) < BANDS[1]]
    current = result_home(record)
    reference = baseline / "eruptions" / slug / "results" / current.name
    expected = membership(reference)
    support = directional_support(physical)
    if not support and read_json(reference, "artifacts.json") != read_json(current, "artifacts.json"):
        raise ValueError(f"Expected unchanged signed packet for {slug}")
    coverage = pd.DataFrame(directional_gaps(physical, data.row_ids, expected))
    receipts, fields = [], []
    for mode, folder in ((CROSSWIND_POLAR, reference), (LOCAL_DIRECTION, current)):
        if expected != membership(folder):
            raise ValueError(f"{slug} training or validation rows changed")
        report, receipt, field = validate(folder, data, meta, mode if support else CROSSWIND_POLAR)
        receipts.append(receipt)
        fields.append(field)
        raw = pd.read_csv(folder / "heldout.csv.gz", converters={k: float for k in ("cdf", "bed_median_cm", "log_score")})
        raw = raw.merge(coverage, how="outer", on=["design", "fold", "row_id"], validate="one_to_one")
        if raw[["kind", "exterior_gap"]].isna().any().any():
            raise ValueError(f"{slug} test sites do not match archived forecasts")
        prefix = dict(slug=slug, mode=mode)
        tables["cases"].append({**prefix, **summary(report, receipt, mode == LOCAL_DIRECTION and not support)})
        tables["gaps"].append({**prefix, **survey_gap(data, field, receipt["median_map_volume_km3"])})
        inside = raw.row_id.isin(near)
        for region, subset in (("all", raw), ("inside", raw[inside]), ("outside", raw[~inside]),
                               ("exterior_gap", raw[raw.exterior_gap]), ("rim_only", raw[raw.rim_only])):
            if len(subset):
                tables["validation"].extend({**prefix, "region": region, **row}
                                            for row in score_events(kinds, subset.copy(), data))
        tables["contours"].extend({**prefix, **row} for row in shape_rows(field, receipt))
        if support:
            volumes = pd.read_csv(folder / "volume-methods/volume-methods.csv")
            tables["volumes"].extend(volumes.assign(**prefix).to_dict("records"))
    if support:
        paired_plate(output / (slug + ".jpg"), data, meta, receipts, fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Root of the earlier catalogue")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {k: [] for k in ("cases", "validation", "contours", "volumes", "gaps")}
    for record in sorted(wrapped_records(datasets()), key=lambda r: r["slug"]):
        compare(record, args.reference, args.output, tables)
    tables["summary"] = list(paired_summary(pd.DataFrame(tables["validation"])))
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(args.output / (key + ".csv"), index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
