"""Ordered event integration over the whole unscreened posterior support."""

from hashlib import sha256

import numpy as np

from .calibration_kostenki_unscreened_precision import (
    BLOCK, CASES, CELLS, PAIRS, conditional, grouped, stratify, stream,
)
from .calibration_marginal_gaussian import completion
from .calibration_receipts import require


def sha(x, dtype="<f8"):
    return sha256(np.asarray(x, dtype=dtype).tobytes()).hexdigest()


def validate_cdf(cdf):
    require(cdf.ndim == 1 and cdf.size and np.isfinite(cdf).all()
            and cdf[-1] == 1. and cdf[0] >= 0. and np.all(np.diff(cdf) >= 0.),
            "Nonmonotone or incomplete proposal CDF")


def cumulative(log_weight):
    """Independent extended-precision check of all label intervals after prefix summation."""
    require(log_weight.ndim == 1 and log_weight.size and np.isfinite(log_weight).all(),
            "Invalid log weight")
    require(np.finfo(np.longdouble).eps < np.finfo(float).eps, "Need extended precision")
    w = np.exp(log_weight-log_weight.max())
    w /= w.sum()
    cdf = np.cumsum(w)
    require(abs(cdf[-1]-1.) <= 1.e-10 and abs(w.sum()-1.) <= 1.e-12, "Unnormalized proposal")
    cdf /= cdf[-1]
    validate_cdf(cdf)
    widths = np.diff(cdf, prepend=0.)
    logx = log_weight.astype(np.longdouble)
    exact = np.exp(logx-logx.max())
    exact /= exact.sum()
    error = float(np.sum(np.abs(widths-exact)))
    require(error < 1.e-9, "Proposal CDF precision guard")
    checks = dict(underflows=int((w == 0.).sum()), extended_underflows=int((exact == 0.).sum()),
                  empty_intervals=int((widths == 0.).sum()),
                  empty_mass=float(exact[widths == 0.].sum()), cumulative_error=error,
                  cdf_sha256=sha(cdf), log_mass_sha256=sha(log_weight), labels=len(w))
    return cdf, checks


def labels(cdf, replicate, pairs=PAIRS):
    validate_cdf(cdf)
    u = stratify(stream(replicate, 0).random(pairs))
    index = np.searchsorted(cdf, u, side="left")
    before = np.diff(cdf, prepend=0.)
    require(len(index) == pairs and np.all(np.diff(index) >= 0) and np.all(before[index] > 0.)
            and np.all(cdf[index] > u), "Zero weight or label boundary")
    return index


def sample(groups, pairs=PAIRS, block=BLOCK, batch=BLOCK):
    require(groups and 0 < pairs and pairs % block == 0 and batch > 0, "Invalid sample design")
    width = len(groups[0].law.point)
    events = len(groups[0].law.factor)
    require(width > 0 and events > 0 and all(len(g.law.point) == width
            and len(g.law.factor) == events and g.panel is not None for g in groups),
            "Incompatible covariance groups")
    cdf, info = cumulative(np.concatenate([g.log_weight for g in groups]))
    draws = np.empty((2, pairs), dtype=np.int64)
    logs = np.full((2, pairs), np.nan)
    values = np.full((2, pairs, len(CASES)), np.nan)
    errors = np.zeros(3)
    for k in range(2):
        draws[k] = labels(cdf, k, pairs)
        event, aux = stream(k, 1), stream(k, 2)
        split = np.searchsorted(draws[k], width*np.arange(len(groups)+1))
        for i, g in enumerate(groups):
            lo, hi = split[i:i+2]
            for start in range(lo, hi, batch):
                stop = min(start+batch, hi)
                sl = slice(start, stop)
                rows = draws[k, sl]-i*width
                means, log_ratio, err, outside = completion(g.law, g.panel, rows, event.random((len(rows), events)))
                estimates, h_error = conditional(means[:, 0], float(g.law.variance[0]), g.nu,
                                                  aux.random((len(rows), CELLS)))
                logs[k, sl], values[k, sl] = log_ratio, estimates
                errors = np.maximum(errors, [err, outside, h_error])
    require(np.isfinite(logs).all() and np.max(logs) <= 0. and np.isfinite(values).all(),
            "Invalid or missing weighted estimates")
    counts = np.bincount(draws.ravel(), minlength=len(cdf)).reshape(len(groups), width)
    require(counts.sum() == 2*pairs, "Missing label draws")
    ratio = np.exp(logs)
    info.update(pairs=pairs, block=block, cells=CELLS,
                ratio_error=float(errors[0]), event_error=float(errors[1]), tail_mean_error=float(errors[2]),
                sampled_labels=int((counts > 0).sum()), sampled_groups=int((counts.max(axis=1) > 0).sum()),
                sampled_labels_sha256=sha(draws, "<i4"), sampled_log_ratios_sha256=sha(logs),
                sampled_values_sha256=sha(values), ratio_underflows=int((ratio == 0.).sum()),
                max_log_ratio=float(logs.max()), mean_ratio=float(ratio.mean()))
    return grouped(ratio, values, block), info, counts
