"""Numerical uncertainty of interval decisions and scores from stratified posterior draws."""

import numpy as np

from .calibration_precision import penalty, quantile_limits
from .calibration_receipts import require
from .enco_draws import LABELS, QUANTILES, RELEASE_BUDGETS, chernoff_interval

RUNS = 252
TARGETS = RUNS*(2+len(QUANTILES))
LIMIT = penalty(TARGETS)
METRICS = ("covered", "interval_score", "log_width", "draw_abs_log_error")


def classify(truth, below, at_most, low, high):
    """Use strict and non-strict CDF limits without requiring continuity at the truth."""
    require(below[0] <= at_most[1] and low[0] <= high[1], "Incompatible endpoint or probability limits")
    left, _, right = QUANTILES
    too_low = at_most[1] < left or truth < low[0]
    too_high = below[0] > right or truth > high[1]
    reaches_left = at_most[0] >= left or truth >= low[1]
    reaches_right = below[1] < right or truth <= high[0]
    require(not (too_low and (too_high or reaches_left) or too_high and reaches_right),
            "Incompatible threshold and endpoint decisions")
    if too_low:
        return "below"
    if too_high:
        return "above"
    return "inside" if reaches_left and reaches_right else "unresolved"


def span(interval, lower_cost, upper_cost):
    """Range of a V-shaped function of log endpoint minus log truth."""
    lo, hi = interval
    require(lo <= hi, "Inverted limits")
    minimum = max(0., -hi*lower_cost, lo*upper_cost)
    maximum = max(-lo*lower_cost, hi*upper_cost)
    return minimum, maximum


def consequences(truth, limits, status):
    """Bound the log interval score by varying endpoints separately."""
    require(0. < truth < np.inf, "Expected a positive finite target")
    with np.errstate(divide="ignore"):
        low, middle, high = np.log(np.array(limits, dtype=float))-np.log(truth)
    first, last = span(low, 1., 39.), span(high, 39., 1.)
    width = (max(0., high[0]-low[1]), high[1]-low[0])
    coverage = (int(status == "inside"), int(status in ("inside", "unresolved", "failure")))
    score = (first[0]+last[0], first[1]+last[1])
    return {f"{key}_{label}": bounds[i]
            for key, bounds in zip(METRICS, (coverage, score, width, span(middle, 1., 1.)), strict=True)
            for i, label in enumerate(("lower", "upper"))}


def cdf_record(draws, truth):
    """Retain both fixed-threshold counts and the independently inverted order statistics."""
    require(draws.ndim == 2 and draws.shape[0] == 2 and (draws > 0.).all()
            and np.isfinite(draws).all(), "Invalid coherent volume array")
    n = draws.size
    strict = int(np.count_nonzero(draws < truth))
    inclusive = int(np.count_nonzero(draws <= truth))
    below = chernoff_interval(strict, n, LIMIT)
    at_most = chernoff_interval(inclusive, n, LIMIT)
    # quantile_limits protects three targets per nominal case. Use the
    # equivalent number of triples so both inversions use the full penalty.
    require(TARGETS % len(QUANTILES) == 0, "Inconsistent simultaneous budget")
    rows = quantile_limits(draws, TARGETS//len(QUANTILES))
    for row in rows:
        if row["upper_km3"] is None:
            row["upper_km3"] = np.inf
    limits = [(r["lower_km3"], r["upper_km3"]) for r in rows]
    decision = classify(truth, below, at_most, limits[0], limits[-1])
    return dict(
        count_lt=strict, count_le=inclusive, cdf_lt_lower=below[0], cdf_lt_upper=below[1],
        cdf_le_lower=at_most[0], cdf_le_upper=at_most[1], status=decision,
        **{f"{key}_{field}": value for key, row in zip(LABELS, rows, strict=True) for field, value in row.items()},
        **consequences(truth, limits, decision),
    )


def trial_limits(draws, history, truth):
    """Keep invalid numerical cases with explicit uninformative limits."""
    try:
        sequence = tuple(row["regional_draws_per_population"] for row in history)
        require(sequence == RELEASE_BUDGETS[:len(history)] and len(sequence)
                and draws.shape == (2, sequence[-1])
                and all(row["maximum_source_refinement_km3"] == 0. for row in history),
                "Unexpected number of draws or a separate local volume contribution")
        return cdf_record(draws, truth)
    except (ArithmeticError, AssertionError, ValueError, KeyError) as exc:
        blank = {f"{label}_{key}_km3": x for label in LABELS for key, x in (("lower", 0.), ("upper", np.inf))}
        return dict(status="failure", error=f"{type(exc).__name__}: {exc}", **blank,
                    cdf_lt_lower=0., cdf_lt_upper=1., cdf_le_lower=0., cdf_le_upper=1.,
                    **consequences(truth, [(0., np.inf)]*len(QUANTILES), "failure"))
