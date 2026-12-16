"""One-sided held-out scores for the wrapped model when the fitted law is available."""

import numpy as np
from scipy.special import log_ndtr, logsumexp


def log_tails(weights, z):
    """Return (log P(Y <= y), log P(Y > y)) for each site.

    z[i, j] is (y_j - mean_ij) / sd_ij on the fitted scale. Components
    have positive shared weights and positive standard deviations. Weights
    can be proportional to probabilities. A tail below binary64 range can
    round the other log probability to -0.0 while its own log probability
    remains informative. Reject unrepresentable rare-event logs.
    """
    if np.iscomplexobj(weights) or np.iscomplexobj(z):
        raise ValueError("Expected real weights and standardized values")
    w = np.asarray(weights, dtype=float)
    z = np.asarray(z, dtype=float)
    if w.ndim != 1 or not w.size or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("Expected a vector of positive finite weights")
    if z.ndim != 2 or len(z) != len(w) or not np.isfinite(z).all():
        raise ValueError("Expected a finite component-by-site matrix of standardized values")
    # The linear sum may overflow, and a tiny weight lost by dividing through
    # by the largest weight may carry nearly the entire rare event.
    with np.errstate(under="ignore"):
        mass = np.log(w)[:, None]
        total = logsumexp(mass[:, 0])
        left = logsumexp(mass + log_ndtr(z), axis=0) - total
        right = logsumexp(mass + log_ndtr(-z), axis=0) - total
        small = np.minimum(left, right)
        if not np.isfinite(small).all() or (np.abs(np.logaddexp(left, right)) > 1e-12).any():
            raise ArithmeticError("Log tails out of range or inconsistent")
        # Only the smaller log probability is well separated from zero.
        large = np.log1p(-np.exp(small))
    return np.where(left <= right, small, large), np.where(left < right, large, small)


def one_sided_scores(posterior, held_out):
    """Score a single fold of one survey in nats, keyed by original row ID.

    Supply the training-only regional Posterior and held-out Observations
    from the same edition. The sign is log probability, not loss. Skip
    measured beds and two-sided intervals. No re-fitting or archive writes.
    """
    ids = held_out.row_ids
    if len(np.unique(ids)) != len(ids) or np.isin(ids, posterior.data.row_ids).any():
        raise ValueError("Expected unique held-out IDs disjoint from training rows")
    use = held_out.reported_minimum | (held_out.censored & ~held_out.interval)
    if not use.any():
        return {}
    events = held_out.subset(use)
    bed = posterior.distribution(events.xy, noise=True, log_sd=events.log_sd)
    z = (events.log_value - bed.means) / np.sqrt(bed.variances)
    left, right = log_tails(bed.weights, z)
    score = np.where(events.reported_minimum | events.lower_censored, right, left)
    return dict(zip(events.row_ids.tolist(), score.tolist(), strict=True))
