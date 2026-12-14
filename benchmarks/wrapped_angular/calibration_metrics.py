"""Predeclared scores of volume, footprint and latent thickness. No fitting here."""

import numpy as np

from .calibration_design import layout, true_log_cm, true_km3

LEVELS_CM = (.5, 1., 8., 32.)
ALPHA = .05
COMPARISONS = (
    "covered", "abs_log_error", "log_error", "interval_score", "log_width",
    "tail_error", "iou_1", "coverage95", "passed",
)


def volume_scores(receipt, truth):
    """Use map integral for the point target and coherent draws for the interval."""
    low, median, high = receipt["joint_volume"]["quantiles_km3"]
    estimate = receipt["volumes_km3"][1]
    if not (0 < low <= median <= high < np.inf and 0 < truth < np.inf and 0 < estimate < np.inf):
        raise ValueError("Finite positive volumes and ordered endpoints are required.")
    error = np.log(estimate / truth)
    width = np.log(high / low)
    penalty = (2 / ALPHA) * max(0., np.log(low / truth), np.log(truth / high))
    return dict(
        truth_km3=truth,
        map_km3=estimate,
        draw_q025=low,
        draw_q50=median,
        draw_q975=high,
        covered=int(low <= truth <= high),
        log_error=error,
        abs_log_error=abs(error),
        log_width=width,
        interval_score=width + penalty,
    )


def spatial_scores(prediction, target, weights):
    """Score the area of superlevel sets with positive weights on the complete Earth."""
    lo, median, hi = prediction
    if not np.isfinite(prediction).all() or np.any(lo > median) or np.any(median > hi):
        raise ValueError("Expected ordered, finite log-thickness quantiles.")
    if np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError("Expected positive area weights.")
    thick = target >= np.log(.5)
    if not thick.any():
        raise ValueError("Unresolved 0.5 cm footprint.")
    scores = dict(
        coverage95=(weights @ (thick & (lo <= target) & (target <= hi))) / (weights @ thick),
        probe_truth_km3=(weights @ np.exp(target)) * 1e-5,
        probe_map_km3=(weights @ np.exp(median)) * 1e-5,
    )
    for level in LEVELS_CM:
        real = target >= np.log(level)
        pred = median >= np.log(level)
        union = weights @ (real | pred)
        if not union:
            raise ValueError("No quadrature points resolve this contour.")
        scores[f"iou_{level:g}"] = (weights @ (real & pred)) / union
    return scores


def score(shape, seed, receipt, predicted, xy, weights):
    """Average the two spatial quadrature scores and keep their discrepancy visible."""
    actual = true_log_cm(shape, xy, layout(seed)[0]).reshape(weights.shape)
    q = predicted.reshape(3, *weights.shape)
    rules = [spatial_scores(q[:, i], truth, w) for i, (truth, w) in enumerate(zip(actual, weights, strict=True))]
    summary = {}
    for key in rules[0]:
        values = [rule[key] for rule in rules]
        summary[key] = np.mean(values)
        summary[f"{key}_spread"] = np.ptp(values)
    truth = true_km3(shape)
    beyond = true_km3(shape, receipt["max_radius_km"])
    return dict(
        **volume_scores(receipt, truth),
        **summary,
        true_beyond_km3=beyond,
        map_beyond_km3=receipt["beyond_survey_km3"],
        tail_error=(receipt["beyond_survey_km3"] - beyond) / truth,
        passed=int(receipt["passed"]),
    )


def deltas(left, right):
    """Signed treatment-minus-control differences in the same block."""
    return {f"delta_{key}": int(left[key]) - int(right[key]) if key in ("passed", "covered")
            else left[key] - right[key] for key in COMPARISONS}
