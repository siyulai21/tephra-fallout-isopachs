"""Give the training-only exponential the direct map's spatial ordering. Compare distal beds."""

import numpy as np
import pandas as pd

from benchmarks.distal_maps import recover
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
