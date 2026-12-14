"""Attainable event probabilities under a common Gaussian residual tilt.

The lower bound uses the *actual* independent coefficient innovation after
all readings, before restricting those readings to their event. It concerns
arbitrary state events under a probability budget. A particular volume or
thickness threshold need not realize the attainable probability.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri_exp

from .enco_overlap import LOG_TOL, TOL, extremum, transfer


MARGIN = 1.e-10
LEVEL = 0.025


def checked(p, q, shifts):
    """This study has finite, strictly positive posterior mass on every label."""
    d = np.asarray(shifts, dtype=float)
    if d.ndim != 1 or not len(d) or not np.isfinite(d).all() or np.any(d < 0.):
        raise ValueError("Need finite nonnegative displacements")
    for w in (p, q):
        if (any(x.shape != d.shape or not np.isfinite(x).all() for x in (w.low, w.high))
                or np.any(w.low > w.high) or np.any(w.high > 1.e-12)
                or logsumexp(w.low) > 1.e-12 or logsumexp(w.high) < -1.e-12):
            raise ValueError("Need aligned positive probability intervals enclosing a unit mass")
    return d


def distance(p, q, shifts, previous, *, point):
    """The joint state includes the label and the observed residual."""
    d = checked(p, q, shifts)
    a = extremum(p.high, q.low, d)
    b = extremum(q.high, p.low, d)
    lo = max(a.low, b.low, previous["label_low"])
    hi = previous["state_high"]
    if (not 0. <= lo <= hi+TOL or hi > 1.+TOL
            or point and max(abs(a.low-hi), abs(b.low-hi)) > TOL):
        raise ArithmeticError("Inconsistent variation limits")
    delta = lo-previous["label_high"]
    return dict(forward=a.low, reverse=b.low, prior_label_floor=previous["label_low"],
                state_lower=lo, state_upper=hi, label_upper=previous["label_high"],
                difference=delta, exceeds_labels=delta > TOL, numerical_width=max(a.width, b.width),
                tiny_forward=a.tiny, tiny_reverse=b.tiny, fallback_forward=a.fallback,
                fallback_reverse=b.fallback)


def close_logs(a, b):
    """Equal negative infinities represent two zero values."""
    if not (a == b == -np.inf or np.isfinite([a, b]).all() and abs(a-b) <= LOG_TOL):
        raise ArithmeticError("Inconsistent log probabilities")


def log_difference(a, b):
    if not a > b:
        raise ValueError("Need a strictly positive ordinary-scale difference")
    return a+np.log(-np.expm1(b-a))


def combine(low, high, left, right):
    return np.logaddexp(low+left, high+right)


@dataclass(frozen=True)
class Offer:
    name: str
    log_sizes: np.ndarray
    log_power: np.ndarray
    log_cost: float
    log_value: float


def offers(p, q, d, log_budget):
    """Propose sizes cheaply, then evaluate every candidate in log space."""
    source, target = p.high, q.low
    a, b = np.exp(source), np.exp(target)
    diff = target-source
    moving = d > 0.
    gaps, amount, weight = diff[moving], d[moving], a[moving]
    atoms, fixed = diff[~moving], a[~moving]

    def source_cost(z):
        with np.errstate(over="ignore"):
            x = ndtr((gaps-z)/amount-.5*amount)
        return float(weight@x+fixed[atoms > z].sum())

    budget = np.exp(log_budget)
    left, right = -32., 32.
    bracketed = source_cost(left) >= budget >= source_cost(right)
    for _ in range(28):
        z = .5*(left+right)
        if source_cost(z) > budget:
            left = z
        else:
            right = z

    values, details = [], []

    def keep(name, x, y, z=None, ties=0):
        cost, value = logsumexp(source+x), logsumexp(target+y)
        sx, sy = np.exp(x), np.exp(y)
        error = max(abs(a@sx-np.exp(cost)), abs(b@sy-np.exp(value)))
        if (not np.isfinite(error) or error > TOL or np.any(x > y) or np.any(y > 0.)):
            raise ArithmeticError("Invalid Gaussian proposal")
        values.append(Offer(name, x, y, cost, value))
        details.append(dict(proposal=name, log_lambda=z, ties=ties, source=np.exp(cost),
                            target=np.exp(value), log_source=cost, log_target=value, error=error,
                            tiny_source=int(((sx == 0.) & np.isfinite(x)).sum()),
                            tiny_target=int(((sy == 0.) & np.isfinite(y)).sum())))

    zero, full = np.full_like(d, -np.inf), np.zeros_like(d)
    keep("zero", zero, zero)
    keep("one", full, full)
    for name, z in (("left", left), ("right", right)):
        x = np.where(diff > z, 0., -np.inf)
        y = x.copy()
        with np.errstate(over="ignore"):
            bias = (gaps-z)/amount
        x[moving] = log_ndtr(bias-.5*amount)
        y[moving] = log_ndtr(bias+.5*amount)
        tied = ~moving & (diff == z)
        keep(name, x, y, z, int(tied.sum()))
        # At a tie the two deterministic decisions have identical penalized value.
        if tied.any():
            keep(name+"_ties", np.where(tied, 0., x), np.where(tied, 0., y), z, int(tied.sum()))
    return values, details, bracketed


def mix(values, log_budget):
    """Retain the best feasible lower bound, allowing convex combinations."""
    candidates = []
    for i, v in enumerate(values):
        if v.log_cost > log_budget:
            continue
        candidates.append((v.log_value, i, i, 0., -np.inf))
        if v.log_cost == log_budget:
            continue
        for j, w in enumerate(values):
            if w.log_cost <= log_budget:
                continue
            # Weights proportional to the opposite endpoint's budget slack.
            left = log_difference(w.log_cost, log_budget)
            right = log_difference(log_budget, v.log_cost)
            total = np.logaddexp(left, right)
            left, right = left-total, right-total
            value = combine(v.log_value, w.log_value, left, right)
            candidates.append((value, i, j, left, right))
    best, i, j, left, right = max(candidates, key=lambda row: row[0])
    return values[i], values[j], left, right, best


def witness(p, q, shifts, r):
    """Check the mixed conditional sizes, including the original strict budget."""
    d = checked(p, q, shifts)
    if not 0. <= r <= 1.:
        raise ValueError("Need a valid source ceiling")
    ceiling = np.log(r) if r else -np.inf
    budget = ceiling+np.log1p(-MARGIN)
    values, details, bracketed = offers(p, q, d, budget)
    v, w, left, right, best = mix(values, budget)
    x = combine(v.log_sizes, w.log_sizes, left, right)
    y = combine(v.log_power, w.log_power, left, right)
    cost = logsumexp(p.high+x)
    power = logsumexp(q.low+y)
    close_logs(np.logaddexp(left, right), 0.)
    close_logs(cost, combine(v.log_cost, w.log_cost, left, right))
    close_logs(power, best)
    if np.max(x) > 1.e-12 or cost > ceiling or power > 1.e-12:
        raise ArithmeticError("Mixed sizes over budget")
    # A single deterministic threshold at the mixed size achieves at least
    # the convex combination, by concavity of each shift comparison curve.
    direct = log_ndtr(ndtri_exp(np.minimum(0., x))+d)
    check = logsumexp(q.low+direct)
    slack = float(np.min(np.exp(direct)-np.exp(y)))
    if not np.isfinite(slack) or slack < -TOL or np.exp(check)+TOL < np.exp(power):
        raise ArithmeticError("Threshold power below the mixed lower bound")
    # Keep the larger, unclipped cost and the smaller of both power values
    # if a unit log probability rounds a few ulps above zero.
    reported = min(0., power, check)
    return dict(limit=r, adjusted=np.exp(budget), bracketed=bracketed, feasible=v.name, other=w.name,
                log_feasible_weight=left, log_other_weight=right, feasible_weight=np.exp(left),
                other_weight=np.exp(right), source=np.exp(cost), log_source=cost,
                attainable=np.exp(reported), log_attainable=reported, mixed_power=np.exp(power),
                threshold_control=np.exp(check),
                check_min_slack=slack), details


def compare(p, q, shifts, r, label_upper, state_upper, *, point):
    """Use a state witness, a label-only dual bound and the earlier state upper."""
    result, lower = witness(p, q, shifts, r)
    labels, upper = transfer(p, q, np.zeros_like(shifts), r, label_upper)
    lo, hi = result["attainable"], state_upper
    if (not 0. <= lo <= hi+TOL or hi > 1.+TOL or point and hi-lo > TOL):
        raise ArithmeticError("Inconsistent event limits or point control")
    gain = lo-labels["best"]
    decision = ("insufficient" if lo > LEVEL+TOL else
                "sufficient" if hi < LEVEL-TOL else "unresolved")
    result.update(label_upper=labels["best"], label_rule=labels["rule"],
                  label_additive=labels["additive"], label_bracketed=labels["bracketed"],
                  state_upper=hi, gain=gain, exceeds_labels=gain > TOL,
                  source_alone=decision)
    return result, lower, upper
