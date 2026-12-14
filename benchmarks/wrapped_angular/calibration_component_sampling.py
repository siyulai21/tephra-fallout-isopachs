"""Independent paired integration at one preassigned training shift."""

from math import exp, fsum, log

import numpy as np
from scipy.special import logsumexp

from .calibration_component_gaussian import discrepancy
from .calibration_component_interpolation import DIRECT, node
from .calibration_component_precision import BLOCK, PAIRS, aggregate
from .calibration_kostenki_unscreened_precision import stratify
from .calibration_kostenki_unscreened_sampling import cumulative, sha, validate_cdf
from .calibration_receipts import require


def stream(route, i, replicate, purpose):
    node(i)
    require((route == 0 or (route == 1 and i in DIRECT)) and replicate in (0, 1)
            and purpose in (0, 1), "Unregistered integration stream")
    seed = np.random.SeedSequence([14182731, route, i, replicate, purpose])
    return np.random.Generator(np.random.PCG64(seed))


def labels(cdf, route, i, replicate, pairs):
    validate_cdf(cdf)
    u = stratify(stream(route, i, replicate, 0).random(pairs))
    index = np.searchsorted(cdf, u, side="left")
    intervals = np.diff(cdf, prepend=0.)
    require(len(index) == pairs and np.all(np.diff(index) >= 0) and np.all(intervals[index] > 0.)
            and np.all(cdf[index] > u), "Zero weight or label boundary")
    return index


def sample(groups, thresholds, route, i, *, pairs=None, block=BLOCK, batch=BLOCK):
    """Retain the sequence in bin order. Chunk size changes only the evaluation grouping."""
    u = node(i)
    require(route == 0 or (route == 1 and i in DIRECT), "Unregistered comparison")
    pairs = PAIRS[route] if pairs is None else pairs
    require(groups and 0 < pairs and block > 0 and pairs % block == 0 and batch > 0
            and thresholds.ndim == 1 and len(thresholds) > 0 and np.isfinite(thresholds).all(),
            "Invalid integration design")
    width = len(groups[0].conditional.point)
    events = len(groups[0].event.factor)
    require(width > 0 and events > 0 and all(len(g.conditional.point) == width
            and len(g.event.factor) == events and len(g.conditional.variance) == len(thresholds)
            and g.conditional.origin == (u if route else node(32)) and (not route or g.x == 0.)
            for g in groups), "Incompatible Gaussian groups or shifts")
    weights = np.concatenate([g.log_weights(u) for g in groups])
    cdf, info = cumulative(weights)
    normalizer = float(logsumexp(weights))
    peak = float(weights.max())
    other = peak+log(fsum(exp(x-peak) for x in weights)) if i in DIRECT else None
    normalization_error = discrepancy(normalizer, other, log_values=True) if other is not None else None
    draws = np.empty((2, pairs), dtype=np.int32)
    logs = np.full((2, pairs), np.nan)
    values = np.full((2, pairs, len(thresholds)), np.nan)
    errors = np.zeros(3)
    for k in (0, 1):
        draws[k] = labels(cdf, route, i, k, pairs)
        split = np.searchsorted(draws[k], width*np.arange(len(groups)+1))
        event = stream(route, i, k, 1)
        for j, group in enumerate(groups):
            left, right = split[j:j+2]
            for start in range(left, right, batch):
                s = slice(start, min(start+batch, right))
                rows = draws[k, s]-j*width
                uniforms = event.random((len(rows), events))
                logs[k, s], values[k, s], err = group.draw(u, rows, uniforms, thresholds)
                errors = np.maximum(errors, err)
    require(np.isfinite(logs).all() and np.max(logs) <= 0. and np.isfinite(values).all()
            and np.all((0. <= values) & (values <= 1.)), "Invalid or missing completed forecasts")
    count = np.bincount(draws.ravel(), minlength=len(cdf)).astype("<i4")
    require(len(count) == len(cdf) and count.sum() == 2*pairs, "Changed sample count")
    ratios = np.exp(logs)
    info.update(route=route, node=i, shift=u, pairs=pairs, block=block,
                log_normalizer=normalizer, normalizer_error=normalization_error,
                ratio_error=float(errors[0]), event_error=float(errors[1]), density_error=float(errors[2]),
                sampled_labels=int((count > 0).sum()), sampled_groups=int((count.reshape(-1, width).max(axis=1) > 0).sum()),
                sampled_labels_sha256=sha(draws, "<i4"), sampled_log_ratios_sha256=sha(logs),
                sampled_values_sha256=sha(values), ratio_underflows=int((ratios == 0.).sum()),
                zero_probabilities=int((values == 0.).sum()), unit_probabilities=int((values == 1.).sum()),
                max_log_ratio=float(logs.max()), mean_ratio=float(ratios.mean()))
    return aggregate(ratios, values, block), info, count
