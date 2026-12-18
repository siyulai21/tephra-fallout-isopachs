"""Give the training-only exponential the direct map's spatial ordering. Compare distal beds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmarks.distal_maps import NOVARUPTA, STUDY, recover, roster
from src.empirical_isopach.thickness_area.contours import SCREENS, rank_table, select_ranks, superlevels
from src.empirical_isopach.thickness_area.estimates import FAMILIES, fit_band


def thin_plateau(field, anchor):
    """A log-bilinear cell has positive area at one height iff all four corners agree."""
    z = field.log10_cm
    constant_edge = z == np.roll(z, -1, axis=1)
    return np.any(constant_edge[:-1] & constant_edge[1:] & (z[:-1] == z[1:])
                  & (z[:-1] < np.log10(anchor)))


def continue_map(field, log_cm, anchor, rate, order=4):
    """Assign thinner columns by their complete superlevel area. Hold the fitted rate fixed."""
    log_cm = np.asarray(log_cm, dtype=float)
    if not (np.isfinite(log_cm).all() and np.isfinite([anchor, rate]).all() and anchor > 0 and rate > 0):
        raise ValueError("Require finite log thicknesses, positive anchor and decreasing exponential")
    if thin_plateau(field, anchor):
        raise ValueError("A thin plateau would collapse a nonzero interval of area ranks")
    thin = log_cm < np.log(anchor)
    levels = np.r_[anchor, np.exp(log_cm[thin])]
    if np.any(levels == 0):
        raise ArithmeticError("Unresolved superlevel threshold")
    x = np.sqrt(superlevels(field, levels, order=order)[0])
    if not (np.isfinite(x).all() and x[0] > 0 and np.all(x[1:] >= x[0] - 1e-9)):
        raise ArithmeticError("Invalid outer area ranks")
    result = log_cm.copy()
    result[thin] = np.log(anchor) - rate * (x[1:] - x[0])
    ranks = np.full(len(log_cm), np.nan)
    ranks[thin] = x[1:]
    return result, ranks, x[0]


def calibration(field, train):
    table, direct, coarse = rank_table(field, train)
    row = dict(grid_km3=direct, coarse_change=abs(coarse / direct - 1))
    for screen in ("survey-majority", "site-brackets-only"):
        band = select_ranks(table, SCREENS[screen])
        if len(band):
            estimates, laws, _ = fit_band(table.iloc[band], np.sqrt(np.pi) * field.radii[-1])
            exp = estimates[0]
            rate = laws[FAMILIES[0]].rates[-1]
            return dict(**row, screen=screen, ranks=len(band), segments=exp["segments"],
                        anchor_cm=exp["outer_cm"], anchor_sqrt_km=exp["outer_sqrt_area_km"],
                        rate_per_km=rate, exponential_km3=exp["volume_km3"])
    return dict(**row, screen="unavailable")


def compare(test, direct, rival):
    """Paired absolute log loss on measurements, point agreement on each distinct constraint."""
    kind = np.select([test.reported_minimum, test.interval, test.censored],
                     ["minimum", "interval", "upper"], default="measured")
    measured = kind == "measured"
    # At 1 cm a source can resolve which side of the contour was reached,
    # even when it gives no complete bed thickness.
    reaches = np.select(
        [(kind != "upper") & (test.log_value >= 0),
         (kind == "interval") & (test.interval_log_upper < 0),
         ((kind == "upper") | measured) & (test.log_value < 0)],
        [1., 0., 0.], default=np.nan,
    )
    sites = pd.DataFrame(dict(row_id=test.row_ids, kind=kind, reaches_1cm=reaches, direct_log_cm=direct,
                              exponential_log_cm=rival))
    for label, values in [("direct", direct), ("exponential", rival)]:
        residual = values - test.log_value
        sites[label + "_signed_error"] = np.where(measured, residual, np.nan)
        ok = np.select([kind == "minimum", kind == "interval", kind == "upper"],
                       [residual >= 0, (residual >= 0) & (values <= test.interval_log_upper),
                        residual <= 0], default=False)
        sites[label + "_satisfies"] = np.where(measured | ~np.isfinite(values), np.nan, ok.astype(float))
    sites["delta"] = sites.exponential_signed_error.abs() - sites.direct_signed_error.abs()
    return sites


def average_delta(test, direct, rival):
    mask = ~test.censored & ~test.reported_minimum
    return float(np.mean((abs(rival - test.log_value) - abs(direct - test.log_value))[mask]))


def survey(folder, slug, expected, block=None, match=None):
    train, test, field, native, receipt, archived_gap = recover(folder, slug, expected, block)
    held = len(test.xy)
    if match is not None:
        keep = np.isin(test.row_ids, match)
        test, native = test.subset(keep), native[keep]
    law = calibration(field, train)
    row = dict(eruption=slug, input_sha256=expected, partitions_sha256=receipt["identity"]["partitions_sha256"],
               training=len(train.xy), held=held, mode=receipt["mode"], **receipt["diagnostics"],
               **law, max_log_archive_gap=archived_gap)
    direct = field.at_xy(*test.xy.T) * np.log(10)
    row["max_log_interpolation_gap"] = np.max(abs(direct - native))
    rival = np.full(len(direct), np.nan)
    ranks = np.full(len(direct), np.nan)
    if law["screen"] != "unavailable":
        params = (law["anchor_cm"], law["rate_per_km"])
        rival, ranks, x = continue_map(field, direct, *params)
        np.testing.assert_allclose(x, law["anchor_sqrt_km"], rtol=1e-12)
        refined, _, _ = continue_map(field, direct, *params, order=8)
        native_rival, _, _ = continue_map(field, native, *params)
        row.update(refined_delta=average_delta(test, direct, refined),
                   native_delta=average_delta(test, native, native_rival),
                   max_log_quadrature_gap=np.max(abs(refined - rival)))
    sites = compare(test, direct, rival)
    sites.insert(0, "eruption", slug)
    sites["outer_sqrt_km"] = ranks
    sites["native_log_cm"] = native
    points = sites[sites.kind == "measured"]
    row.update(measured=len(points), direct_mae=points.direct_signed_error.abs().mean(),
               exponential_mae=points.exponential_signed_error.abs().mean(), delta=points.delta.mean())
    if law["screen"] != "unavailable":
        tail = points[points.outer_sqrt_km.notna()]
        row.update(tail_measured=len(tail), tail_delta=tail.delta.mean(),
                   improved=(points.delta < -1e-9).sum(), worsened=(points.delta > 1e-9).sum())
    return row, sites


def geographic(folder, expected, match):
    rows, blocks = [], []
    for block in range(4):
        row, table = survey(folder, NOVARUPTA, expected, block, match)
        rows.append(dict(block=block, **row))
        table.insert(1, "block", block)
        blocks.append(table)
    matched = pd.concat(blocks, ignore_index=True)
    if sorted(matched.row_id) != sorted(match):
        raise ValueError("Geographic folds must recover every distal target exactly once")
    return pd.DataFrame(rows), matched


def overview(cases, sites):
    paired = cases.dropna(subset=["delta"])
    print(f"Available surveys: {len(paired)} of {len(cases)}")
    if len(paired) < 2:
        return
    d = paired.delta
    omitted = (d.sum() - d) / (len(paired) - 1)
    print("Equal survey means")
    print(paired[["direct_mae", "exponential_mae", "delta", "native_delta", "refined_delta", "tail_delta"]].mean())
    print(f"Leaving out one survey: {omitted.min():.6f} to {omitted.max():.6f}")
    print("Pooled measured beds and predictions below anchor")
    scored = sites.dropna(subset=["delta"])
    for frame in (scored, scored.dropna(subset=["outer_sqrt_km"])):
        print(len(frame), frame.delta.mean(), frame.direct_signed_error.mean(),
              frame.exponential_signed_error.mean())
    events = sites[(sites.kind != "measured") & sites.exponential_satisfies.notna()]
    print(events.groupby("kind")[["direct_satisfies", "exponential_satisfies"]].agg(["sum", "size"]))
    paired_sites = sites.dropna(subset=["exponential_log_cm"])
    direct_in = paired_sites.direct_log_cm >= 0
    exp_in = paired_sites.exponential_log_cm >= 0
    changed = paired_sites[direct_in != exp_in]
    print("Disagreements on reaching 1 cm, by recorded constraint")
    print(changed.groupby(["kind", changed.direct_log_cm >= 0, "reaches_1cm"], dropna=False).size())
    print("Mean delta where both predict below 1 cm")
    print(paired_sites[~direct_in & ~exp_in].delta.agg(["count", "mean"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("maps", type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    inputs = roster()
    rows, blocks = zip(*(survey(args.maps, slug, expected) for slug, expected in inputs.items()), strict=True)
    cases = pd.DataFrame(rows)
    sites = pd.concat(blocks, ignore_index=True)
    match = sites.loc[sites.eruption == NOVARUPTA, "row_id"]
    geo, matched = geographic(args.maps, inputs[NOVARUPTA], match)
    overview(cases, sites)
    print("Geographic matched Novarupta", matched.delta.count(), matched.delta.mean())
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
    for name, table in [("surveys.csv", cases), ("sites.csv", sites),
                        ("geographic.csv", geo), ("geographic-sites.csv", matched)]:
        if args.verify:
            pd.testing.assert_frame_equal(table, pd.read_csv(STUDY / name), check_dtype=False,
                                          check_exact=False, rtol=1e-7, atol=1e-8)
        else:
            table.to_csv(args.output / name, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
