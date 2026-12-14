"""Simultaneous probability limits for the discrete labels absent from a stored mixture."""

import numpy as np
from scipy.special import logsumexp

from .calibration_envelopes import classify
from .calibration_receipts import require
from .calibration_selection import posterior
from .calibration_tilt import simulate
from .enco_draws import chernoff_interval

SEED = 1570397
BINS = 8192
STRATA = 10
PENALTY = np.log(2.*22*STRATA/.05)
TARGETS = ("first", "full", "regional", "transport")


def sample(blocks, logmass, members, case, number):
    """One independent uniform per equal-probability bin in the envelope distribution."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, case, number])))
    index = np.flatnonzero(members)
    weights, _ = posterior(logmass[index])
    cdf = weights.cumsum()
    require(abs(cdf[-1]-1.) <= 1.e-10, "Unnormalized stratum proposal")
    u = (np.arange(BINS)+rng.random(BINS))/BINS
    require(np.all((0. < u) & (u < 1.)), "Probability bin endpoint")
    selected = index[np.searchsorted(cdf, u).clip(max=len(index)-1)]
    ratios = np.full(BINS, np.nan)
    width = len(blocks[0].a)
    for gid, block in enumerate(blocks):
        positions = np.flatnonzero(selected//width == gid)
        if len(positions):
            uniforms = rng.random((len(positions), len(block.r)))
            ratios[positions] = simulate(block, selected[positions] % width, uniforms)
    require(np.isfinite(ratios).all() and ratios.max() <= 0., "Bad simulated likelihood ratio")
    return selected.astype(np.int32), ratios


def ledger(logmass, category, sizes, blocks, case):
    """Store envelope sums and positive samples in each nonempty stratum."""
    require(category.shape == logmass.shape and category.min() >= 0 and category.max() < STRATA,
            "Unexpected component strata")
    require((np.isfinite(logmass) | np.isneginf(logmass)).all(), "Unusable envelope")
    total = logsumexp(logmass)
    require(np.isfinite(total), "Missing positive envelope mass")
    fractions = np.full(STRATA, -np.inf)
    draws = []
    for i in range(STRATA):
        members = (category == i) & np.isfinite(logmass)
        if members.any():
            fractions[i] = logsumexp(logmass[members])-total
            if blocks is not None:
                draws.append(sample(blocks, logmass, members, case, i))
    result = dict(log_fractions=fractions)
    if draws:
        indices, ratios = zip(*draws, strict=True)
        result.update(component=np.stack(indices), log_ratio=np.stack(ratios))
    ordered = np.sort(logmass)[::-1]
    result["top"] = np.array([logsumexp(ordered[:n])-total for n in sizes])
    return result


def masses(arrays, bounded):
    """Compute log evidence within strata, up to a common change of scale."""
    logf = arrays["log_fractions"]
    require(logf.shape == (STRATA,) and abs(logsumexp(logf)) <= 1.e-10, "Invalid envelope ledger")
    point, low, high = [logf.copy() for _ in range(3)]
    active = np.flatnonzero(np.isfinite(logf))
    if bounded:
        indices, logs = arrays["component"], arrays["log_ratio"]
        require(indices.shape == logs.shape == (len(active), BINS) and logs.max() <= 0.
                and np.isfinite(logs).all() and np.all(np.diff(indices, axis=1) >= 0)
                and 0 <= indices.min() and indices.max() < len(arrays["category"]),
                "Unexpected occupied-label simulation")
        require(np.all(arrays["category"][indices] == active[:, None]), "Crossed a stratum boundary")
        for i, values in zip(active, logs, strict=True):
            lower, upper = chernoff_interval(np.exp(values).sum(), BINS, PENALTY)
            point[i] += logsumexp(values)-np.log(BINS)
            low[i] += np.log(lower) if lower > 0. else -np.inf
            high[i] += np.log(upper)
    else:
        require("component" not in arrays and "log_ratio" not in arrays, "Simulation on a point control")
    return point, low, high


def fraction(inside, outside, default):
    """Probability of a set in log units, allowing a vacuous simulation endpoint."""
    a, b = logsumexp(inside), logsumexp(outside)
    if np.isneginf(a) and np.isneginf(b):
        return default
    return float(a-np.logaddexp(a, b))


def target(index, name):
    """In an ambiguous match full support lies between its intersection and union."""
    category = index % 5
    if name == "first":
        mask = index >= 5
    elif name == "full":
        return category >= 2, category >= 1
    elif name == "regional":
        mask = category >= 3
    elif name == "transport":
        mask = category >= 4
    else:
        raise ValueError("Unknown occupancy target")
    return mask, mask


def absent(point, low, high, name):
    """Keep the two possible plug-in endpoints separate from Monte Carlo limits."""
    lower_set, upper_set = target(np.arange(STRATA), name)
    estimated_min = fraction(point[lower_set], point[~lower_set], np.nan)
    estimated_max = fraction(point[upper_set], point[~upper_set], np.nan)
    lower = fraction(low[lower_set], high[~lower_set], -np.inf)
    upper = fraction(high[upper_set], low[~upper_set], 0.)
    log_values = np.array([lower, estimated_min, estimated_max, upper])
    values = np.exp(log_values)
    require(np.isfinite(values).all() and (np.diff(values) >= -1.e-12).all(), "Crossed probability limits")
    result = dict(zip(("lower", "estimate_min", "estimate_max", "upper"), values.tolist(), strict=True))
    result.update(underflowed=int(((values == 0.) & np.isfinite(log_values)).sum()),
                  log_estimate_min=estimated_min if np.isfinite(estimated_min) else None,
                  log_estimate_max=estimated_max if np.isfinite(estimated_max) else None,
                  vs_20ppm=classify(values[0], values[-1], 2.e-5),
                  vs_tail=classify(values[0], values[-1], .025))
    return result


def capacity(top, low):
    """Minimum absent mass forced by the number of slots, possibly vacuous."""
    total = logsumexp(low)
    if not np.isfinite(total) or top >= total:
        return 0.
    return float(-np.expm1(top-total))


def estimates(arrays, bounded):
    point, low, high = masses(arrays, bounded)
    rows = {name: absent(point, low, high, name) for name in TARGETS}
    for quantity in ("lower", "estimate_min", "estimate_max", "upper"):
        full = rows["full"][quantity]
        require(rows["first"][quantity] <= full+1.e-12
                and rows["regional"][quantity] <= full+1.e-12
                and rows["transport"][quantity] <= rows["regional"][quantity]+1.e-12,
                "Missing probabilities are not nested")
    top = arrays["top"]
    require(top.shape == (2,) and np.isfinite(top).all() and top[1] <= top[0]+1.e-12
            and top[0] <= 1.e-10, "Changed envelope order statistics")
    logs = arrays.get("log_ratio", np.empty((0, 0)))
    counts = dict(
        capacity_slots=capacity(top[0], low), capacity_occupied=capacity(top[1], low),
        draws=logs.size, positive_strata=int(np.isfinite(point).sum()),
        max_ratio=float(np.exp(logs.max())) if logs.size else None,
        ratio_underflows=int((np.exp(logs) == 0.).sum()),
        evidence_lower=float(np.exp(logsumexp(low))), evidence_upper=float(np.exp(logsumexp(high))),
    )
    return rows, counts
