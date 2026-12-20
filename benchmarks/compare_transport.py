"""Refit a wrapped transport on frozen distal splits, full surveys or known synthetic fields."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.distal_maps import fold
from benchmarks.distal_tail_replay import study_roster
from benchmarks.distal_tails import compare
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.numerics import using_numerics
from src.empirical_isopach.models.wrapped_angular.fitting import fit
from src.empirical_isopach.models.wrapped_angular.geometry import DISPERSED as DISPERSED, DISPERSED_MODES, LOCAL_MODES, SECTOR
from src.empirical_isopach.models.wrapped_angular.integrate import joint_volumes, log_volume_mean_bound
from src.empirical_isopach.models.wrapped_angular.packet import MapView
from src.empirical_isopach.models.wrapped_angular.report import numerical_checks
from src.empirical_isopach.visualization.deposit_field import PolarField, polar_nodes


def mapped_log(view, train, latitude, xy):
    """Evaluate only the grid nodes used by the ordinary periodic interpolant."""
    radii, nodes, axis = polar_nodes(train, latitude, 193, 240)
    field = PolarField(radii, np.full((len(radii), 240), np.nan), axis)
    x, y = xy[:, 0] / axis, xy[:, 1] * axis
    i = np.searchsorted(radii, np.hypot(x, y), side="right").clip(1, len(radii)-1) - 1
    j = np.searchsorted(field.angles, np.arctan2(x, y) % (2*np.pi), side="right") - 1
    for a in (i, i+1):
        for b in (j, (j+1) % 240):
            field.log10_cm[a, b] = 0
    use = np.isfinite(field.log10_cm[1:]).ravel()
    field.log10_cm[1:].reshape(-1)[use] = view.central(nodes[use])
    if (i == 0).any():
        field.log10_cm[0, :] = view.central(np.zeros((1, 2)))[0]
    result = field.at_xy(*xy.T) * np.log(10)
    if not np.isfinite(result).all():
        raise ValueError("Missing interpolation support")
    return result


def scores(test, log_map, native, cdf, score, bounds):
    """Separate the latent median map from observed bed prediction intervals."""
    # Use the same direct-map and source-qualifier rules as the archived comparison.
    sites = compare(test, log_map, native)
    measured = sites.kind.to_numpy() == "measured"
    low, high = bounds
    if not np.array_equal((low <= test.log_value) & (test.log_value <= high),
                          (cdf >= .025) & (cdf <= .975)):
        raise ValueError("Bed quantiles and CDF disagree")
    error = sites.direct_signed_error.to_numpy()[measured]
    point_error = (native - test.log_value)[measured]
    width = high - low
    misses = np.maximum(0, low - test.log_value) + np.maximum(0, test.log_value - high)
    if not np.isfinite(score).all() or not np.isfinite(width).all() or (width < 0).any():
        raise ValueError("Invalid bed scores or interval widths")
    result = dict(held=len(sites), measured=len(error), undershot=int((error < 0).sum()),
                  bias=error.mean(), mae=np.abs(error).mean(),
                  native_undershot=int((point_error < 0).sum()),
                  native_bias=point_error.mean(), native_mae=np.abs(point_error).mean(),
                  covered=int(((cdf >= .025) & (cdf <= .975) & measured).sum()),
                  log_width=width[measured].mean(), interval_score=(width + 40*misses)[measured].mean(),
                  nll=-score[measured].mean())
    for kind in ("minimum", "upper", "interval"):
        mask = sites.kind.to_numpy() == kind
        result[kind] = int(mask.sum())
        result[kind+"_met"] = int(sites.direct_satisfies[mask].sum())
        result[kind+"_loss_sum"] = -score[mask].sum()
    return result


def distal(slug, digest, mode):
    meta, train, test, identity, _ = fold(slug, digest)
    lat = meta["vent_lonlat"][1]
    deposit, post, predictions, diag = fit(train, lat, target=test, continuation=mode)
    if diag["training_rows"] != identity["train"]:
        raise ValueError("Wrong training set")
    native = np.log(predictions["primary_median_cm"])
    direct = mapped_log(MapView(deposit, lat), train, lat, test.xy)
    bed = post.distribution(test.xy, True, test.log_sd)
    bounds = bed.quantiles((.025, .975))
    # Restore minimum qualifiers only for scoring. Evaluate survival in
    # log space rather than subtracting a CDF rounded to one.
    summary = scores(test, direct, native, predictions["cdf"], bed.score(test.reported_bounds()), bounds)
    return dict(**summary, **numerical_checks(diag))


def volume(data, lat, mode):
    deposit, _, _, diag = fit(data, lat, continuation=mode)
    joint = joint_volumes(deposit, data, lat)
    low, centre, high = joint["quantiles_km3"]
    upper = np.exp(log_volume_mean_bound(deposit.regional)) if mode in DISPERSED_MODES else np.nan
    return dict(mean_bound=upper, low=low, median=centre, high=high, peak=np.max(joint["final_draws_km3"]),
                draws_per_population=joint["refinement"][-1]["regional_draws_per_population"],
                stable=joint["passed"], **numerical_checks(diag))


def complete(slug, digest, mode):
    path = next(i["path"] for i in datasets() if i["slug"] == slug)
    data, meta = audited_data(path)
    if meta["input_sha256"] != digest:
        raise ValueError(f"Changed edition for {slug}")
    return volume(data, meta["vent_lonlat"][1], mode)


def controls():
    """Known totals and common noise from the synthetic field and identifiability studies."""
    from benchmarks.wrapped_angular.calibration_design import (
        FIELDS, SEEDS, THRESHOLD, layout, surveys, true_km3,
    )
    from benchmarks.wrapped_angular.calibration_identifiability import alternative, pair
    from src.empirical_isopach.core.observations import Observations

    yield "secondary-191411-sector", true_km3("secondary"), dict(surveys("secondary", 191411))["sector"]
    for seed in SEEDS:
        _, xy, noise, masks, _ = layout(seed)
        _, broad, _, _ = pair(2, seed)
        observed = (broad + noise).round(10)
        limit = np.log(THRESHOLD)
        total = FIELDS["diffuse"][0].volume + alternative(2).volume
        for arm in ("inspected", "truncated"):
            keep = masks.get(arm, np.ones(len(xy), bool))
            original = dict(surveys("diffuse", seed))[arm]
            yield f"diffuse-{seed}-{arm}", true_km3("diffuse"), original
            yield f"extended-{seed}-{arm}", total, Observations(
                xy[keep], np.maximum(observed[keep], limit), observed[keep] < limit,
                np.zeros(keep.sum()), np.flatnonzero(keep) + 1,
            ).canonical()


def contour_controls(seed):
    """Common station pool, scatter and detection rule for two sampling designs."""
    from benchmarks.wrapped_angular.calibration_design import (
        FIELDS, METRIC, THRESHOLD, layout, polar, surveys, true_log_cm,
    )
    from src.empirical_isopach.core.observations import Observations

    bearing, xy, noise, masks, _ = layout(seed)
    radius, angle = np.meshgrid([4., 12., 32., 64., 128.], np.deg2rad(np.arange(0, 360, 5)))
    target = polar(radius.ravel(), angle.ravel() + bearing)
    for shape in FIELDS:
        truth = true_log_cm(shape, target, bearing)
        for arm, data in surveys(shape, seed):
            if arm in ("random", "sector"):
                yield shape, arm, data, target, truth

    # The circular control has no preferred direction, even if part of
    # one side is inaccessible. Reuse the single pulse's radial law.
    pulse = replace(FIELDS["single"][0], concentration=0.)
    y = (pulse.log_cm(np.linalg.norm(xy * METRIC, axis=1), 0.) + noise).round(10)
    limit = np.log(THRESHOLD)
    for arm in ("random", "sector"):
        keep = masks[arm]
        data = Observations(xy[keep], np.maximum(y[keep], limit), y[keep] < limit,
                            np.zeros(keep.sum()), np.flatnonzero(keep) + 1).canonical()
        yield "circular", arm, data, target, pulse.log_cm(radius.ravel(), 0.)


def contour_scores(truth, prediction):
    """Balanced probe errors. A crossing error is counted once per level and probe."""
    if truth.shape != prediction.shape or not np.isfinite([truth, prediction]).all():
        raise ValueError("Invalid contour probes")
    result = dict(probes=truth.size, mae_log_cm=np.mean(np.abs(prediction - truth)))
    for cm in (4, 8, 16):
        observed, modeled = truth >= np.log(cm), prediction >= np.log(cm)
        result[f"extra_{cm}cm"] = int(np.sum(modeled & ~observed))
        result[f"missed_{cm}cm"] = int(np.sum(~modeled & observed))
    return result


def evaluate(args, cases):
    if args.contours:
        from benchmarks.wrapped_angular.calibration_design import LATITUDE

        for shape, arm, data, xy, truth in contour_controls(72437):
            dep, _, _, diag = fit(data, LATITUDE, continuation=args.transport)
            median = MapView(dep, LATITUDE).central(xy) * np.log(10.)
            yield f"{shape}-72437-{arm}", dict(**contour_scores(truth, median), **numerical_checks(diag))
    elif args.controls:
        from benchmarks.wrapped_angular.calibration_design import LATITUDE

        for name, truth, data in controls():
            yield name, dict(truth=truth, **volume(data, LATITUDE, args.transport))
    else:
        measure = complete if args.volume else distal
        for slug in args.only or cases:
            yield slug, measure(slug, cases[slug], args.transport)


def main():
    cases = study_roster()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--transport", choices=(*LOCAL_MODES, SECTOR), required=True)
    parser.add_argument("--only", nargs="+", choices=cases)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--contours", action="store_true", help="Compare contours with known synthetic fields")
    group.add_argument("--controls", action="store_true", help="Integrate known synthetic deposits")
    group.add_argument("--volume", action="store_true",
                        help="Integrate coherent draws after a full refit instead of holding out sites")
    args = parser.parse_args()
    if (args.controls or args.contours) and args.only:
        parser.error("--only selects field surveys, incompatible with synthetic controls")
    with args.output.open("x") as stream, using_numerics("accelerated"):
        for n, (slug, row) in enumerate(evaluate(args, cases)):
            table = pd.DataFrame([dict(eruption=slug, mode=args.transport, **row)])
            table.to_csv(stream, index=False, header=n == 0, float_format="%.10g")
            stream.flush()
            print(slug, row["passed"], flush=True)


if __name__ == "__main__":
    main()
