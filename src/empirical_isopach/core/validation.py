"""Shared geographic partitions and predictive scoring; no model preference."""
import numpy as np
from scipy.spatial.distance import cdist
from .likelihood import observation_log_event

def spatial_folds(xy, n_folds=4):
    """Recursive spatial median partitions on unique locations, no random state.

    Split the longest coordinate span, allocating unique sites approximately
    equally among leaves. Exact colocated samples always share a fold. There is
    no minimum separation across a cell boundary (use a buffer).
    """
    xy = np.asarray(xy, float)
    unique, inverse = np.unique(xy, axis=0, return_inverse=True)
    if n_folds < 2 or n_folds > len(unique):
        raise ValueError("Need 2 <= n_folds <= number of unique locations.")
    labels = np.empty(len(unique), dtype=int)
    def partition(indices, count, first_label):
        if count == 1:
            labels[indices] = first_label
            return
        axis = int(np.argmax(np.ptp(unique[indices], axis=0)))
        ordered = indices[np.lexsort((unique[indices, 1-axis], unique[indices, axis]))]
        left_count = count//2
        cut = int(len(indices)*left_count/count)
        partition(ordered[:cut], left_count, first_label)
        partition(ordered[cut:], count-left_count, first_label+left_count)
    partition(np.arange(len(unique)), n_folds, 0)
    return labels[inverse]


def training_mask(data, folds, fold, buffer_km):
    if not np.isfinite(buffer_km) or buffer_km < 0:
        raise ValueError("buffer_km must be nonnegative and finite.")
    test = folds == fold
    train = ~test
    if buffer_km:
        train &= cdist(data.xy, data.xy[test]).min(axis=1) > buffer_km
    return train, test


def score_predictions(data, mean, variance):
    variance = np.maximum(variance, 1e-12)
    z = (data.log_value-mean)/np.sqrt(variance)
    nll = -observation_log_event(data, mean, np.sqrt(variance))
    det = ~data.censored
    return {"mean_log_score": float(np.mean(nll)),
            "rmse_log": float(np.sqrt(np.mean((data.log_value[det]-mean[det])**2))) if det.any() else None,
            "coverage95_observations": float(np.mean(abs(z[det]) <= 1.959963984540054)) if det.any() else None}


def interval_metrics(data, median, lower, upper, log_scores):
    detected = ~data.censored
    return {"mean_log_score": float(-np.mean(log_scores)),
            "rmse_log": float(np.sqrt(np.mean((data.log_value[detected]-median[detected])**2))) if detected.any() else None,
            "coverage95_observations": float(np.mean((data.log_value[detected] >= lower[detected]) &
                                                     (data.log_value[detected] <= upper[detected]))) if detected.any() else None,
            "mean_interval_width_log": float(np.mean(upper[detected]-lower[detected])) if detected.any() else None}


def valid_training(data):
    points = data.xy[~data.censored]
    return (len(points) >= 6 and len(np.unique(points, axis=0)) >= 4
            and np.linalg.matrix_rank(points-points.mean(axis=0)) == 2)


class InsufficientNestedSupport(ValueError):
    """All predeclared buffers failed the nested test."""

    def __init__(self, proposed_km, attempts):
        self.proposed_km = proposed_km
        self.attempts = attempts
        super().__init__("Not enough measurements for four outer / three inner geographic folds.")


def automatic_buffer(data, outer_folds=4, inner_folds=3):
    """Geometry-only buffer with a predeclared sample-size feasibility fallback."""
    xy = np.unique(data.xy, axis=0)
    distances = cdist(xy, xy)
    np.fill_diagonal(distances, np.inf)
    proposed = float(np.median(distances.min(axis=1)))
    labels = spatial_folds(data.xy, outer_folds)
    attempts = []
    for fraction in (1., .5, .25, 0.):
        buffer = proposed*fraction
        feasible = True
        for outer in range(outer_folds):
            train, _ = training_mask(data, labels, outer, buffer)
            subset = data.subset(train)
            if not valid_training(subset):
                feasible = False
                break
            inner_labels = spatial_folds(subset.xy, inner_folds)
            for inner in range(inner_folds):
                inner_train, _ = training_mask(subset, inner_labels, inner, buffer)
                if not valid_training(subset.subset(inner_train)):
                    feasible = False
                    break
            if not feasible:
                break
        attempts.append({"fraction": fraction, "buffer_km": buffer, "feasible": feasible})
        if feasible:
            return buffer, {"rule": "Median nearest-distinct-site distance; halve to 1/2, 1/4, then zero only if an inner training set lacks six exact values/four distinct non-collinear sites.",
                            "proposed_km": proposed, "attempts": attempts,
                            "uses": "Coordinates and observation kinds only; never thickness values."}
    raise InsufficientNestedSupport(proposed, attempts)
