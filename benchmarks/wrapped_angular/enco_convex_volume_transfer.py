"""Direct and priced bounds on the same regional volume event.

The clipped size is a relaxed optimization variable. Only the unclipped
normalized-model event cap is used as a bound on its actual probability.
"""

import numpy as np
from scipy.special import log_ndtr, ndtri_exp

from .enco_convex_volume import bound
from .enco_moment_study import cutoff, widened
from .enco_moment_transfer import compare, direct, log_caps, power, TINY
from .enco_overlap import LOG_TOL, MIN_LOG, TOL
from .enco_overlap_data import POINT, REF, discrepancy


def displacement(u, sigma, d):
    """Split the translating vector along the independent intercept."""
    u, s, norm = np.broadcast_arrays(*[np.asarray(v, float) for v in (u, sigma, d)])
    if not (all(np.isfinite(v).all() for v in (u, s, norm))
            and np.all((u >= 0.) & (s > 0.) & (norm >= 0.))):
        raise ValueError("Invalid tilt, Gaussian loading or shift")
    projection = u*s/4.
    if np.any(projection > norm):
        raise ArithmeticError("Independent intercept shift exceeds full shift")
    remaining = np.sqrt((norm-projection)*(norm+projection))
    error = discrepancy(np.hypot(projection, remaining), norm)
    return projection, remaining, error


def probabilities(logs, left, right, adverse):
    """Source lower and both target uppers as point-conditioned log probabilities."""
    if not (np.isfinite(logs).all() and logs.shape[0] == 2 and logs.ndim == 4
            and 0 <= left <= right < REF):
        raise ValueError("Unexpected evidence or endpoint indices")
    if left == right == POINT:
        if np.any(logs != logs[..., :1]):
            raise ValueError("Changed unrestricted-event log mass")
        zero = np.zeros_like(logs[0, :, :, POINT])
        return zero, zero, zero
    if left == POINT or right == left:
        raise ValueError("Missing bounded-report endpoints")
    raw = logs[..., [left, right, REF]]-logs[..., [POINT]]
    lower, upper, reference = np.moveaxis(raw, -1, 0)
    if (np.any(lower > upper) or np.any(lower > LOG_TOL) or np.any(reference > LOG_TOL)
            or np.any(lower > reference+LOG_TOL) or np.any(upper < reference-LOG_TOL)):
        raise ArithmeticError("Inconsistent conditional event evidence")
    width = 2.*LOG_TOL if adverse else 0.
    low = np.minimum(0., lower[1]-width)
    hi_p, hi_q = np.minimum(0., upper+width)
    return low, hi_p, hi_q


def clip(log_p, log_q, d, weights):
    """Price surrogate and adverse correction for rounding in the inverse comparison.

    For x in [0,h_Q], reward min(G_d(x),h_P) is unchanged by reducing x
    to min(x,G_d^{-1}(h_P)). Check the maximum lost reward at each cap,
    allowing for finite-precision rounding in this reduction.
    """
    if any(not np.isfinite(x).all() for x in (log_p, log_q, d, weights)):
        raise ValueError("Incomplete target caps, displacement or masses")
    if (np.any(log_p > 0.) or np.any(weights > 0.) or np.any(log_q > 0.) or np.any(d < 0.)):
        raise ValueError("Expected nonpositive log probabilities and nonnegative shifts")
    inverse = np.where(d == 0., log_p, log_ndtr(ndtri_exp(log_p)-d))
    if not np.isfinite(inverse).all() or np.any(inverse > 0.):
        raise ArithmeticError("Failed inverse probit comparison")
    surrogate = np.minimum(log_q, inverse)
    before = np.minimum(power(log_q, d)[1], log_p)
    after = power(surrogate, d)[1]
    # Nonnegative prices only. For x below the clipped cap the old
    # envelope still holds, and above it the loss cannot exceed the
    # positive part of the drop at h_Q. Charge the weighted sum once.
    diff = after-before
    lost = diff < 0.
    raw = np.exp(weights[lost]+before[lost])*(-np.expm1(diff[lost]))
    tiny = int((raw < TINY).sum())
    charge = float(raw.sum())+tiny*TINY
    error = discrepancy(np.exp(before), np.exp(after))
    if not np.isfinite(charge) or charge > TOL:
        raise ArithmeticError("Excessive inverse clipping discrepancy")
    return before, surrogate, dict(clipped=int((surrogate < log_q).sum()), clip_error=error,
                                   clip_losses=int(lost.sum()), clip_tiny=tiny, clip_charge=charge)


def combined(p, q, arm, log_p, log_q, external, global_markov):
    """Retain the physical normalized cap separately from the priced surrogate."""
    raw_p, surrogate, correction = clip(log_p, log_q, arm, p.high)
    plain_p = direct(p.high, raw_p, np.zeros_like(arm))
    plain_q = direct(q.high, log_q, np.zeros_like(arm))
    q_budget = min(plain_q["upper"], external, global_markov)
    result, trials = compare(p, q, arm, surrogate, q_budget, 1.)
    err = discrepancy(plain_p["upper"], result["p_direct"])
    if not (result["r"] <= q_budget and result["q_direct"] <= plain_q["upper"]+TOL
            and result["p_upper"] <= result["p_direct"]+TOL):
        raise ArithmeticError("Unexpected price objective or surrogate budget")
    data = dict(**correction, direct_error=err, p_direct=plain_p["upper"], q_direct=plain_q["upper"],
                p_eval_error=plain_p["error"], q_eval_error=plain_q["error"],
                p_reserve=plain_p["reserve"], q_reserve=plain_q["reserve"],
                q_budget=q_budget, clipped_budget=result["r"], clipped_sum=result["q_direct"],
                clipped_direct=result["p_direct"], priced_raw=result["p_upper"],
                priced=widened(result["p_upper"], correction["clip_charge"]),
                unrefined=widened(result["p_unrefined"], correction["clip_charge"]),
                winning_price=result["choice"], bracketed=result["bracketed"],
                tiny_caps=result["tiny_caps"], q_underflows=result["q_underflows"],
                omitted=result["p_omitted"])
    return data, trials


def threshold(old, arguments, log_point_moment, event, u, *, points, adverse):
    """Both target laws at one volume threshold, before any physical interpretation."""
    p, q, log_moment, join, arm, log_mean = arguments
    eps = TOL if adverse else 0.
    level = np.log(old["threshold_km3"])
    src, p_upper, q_upper = event
    full = float(np.exp(min(0., log_mean-level)))
    _, old_q = log_caps(log_moment-level, join)
    discrepancy(full, old["global_markov"])
    magnitude = arm.reshape(u.shape)
    projection, remaining, error = displacement(u, join.sigma, magnitude)
    x = log_point_moment-level
    results, audit = [], []
    for target, weights, upper, c, b in (("p", p.high, p_upper, projection, remaining),
                                          ("q", q.high, q_upper, 0., 0.)):
        log_bound, diagnostics = bound(x, join.sigma, src, upper, c, b,
                                       weights.reshape(u.shape), points=points)
        if diagnostics["closed_probability_error"] > TOL:
            raise ArithmeticError("Unrestricted control exceeds tolerance")
        results.append(log_bound.ravel())
        audit.append(dict(target=target, **diagnostics,
                          min_log_cap=float(log_bound.min()), tiny_posterior=int((weights < MIN_LOG).sum())))
    log_p, proposed_q = results
    log_q = np.minimum(old_q.ravel(), proposed_q)
    objective, prices = combined(p, q, arm, log_p, log_q, old["q_previous"], full)
    best_p = min(old["p_previous"], widened(objective["priced"], eps), widened(objective["p_direct"], eps))
    best_q = min(old["q_previous"], widened(min(full, objective["q_direct"]), eps))
    unrefined = min(old["p_previous"], widened(objective["unrefined"], eps),
                    widened(objective["p_direct"], eps))
    if best_p > unrefined+TOL:
        raise ArithmeticError("Unrefined numerical check is lower")
    result = dict(p_previous=old["p_previous"], q_previous=old["q_previous"],
                  p_floor=old["p_floor"], q_floor=old["q_floor"],
                  previous_p_975=cutoff(old["p_floor"], old["p_previous"]),
                  previous_q_975=cutoff(old["q_floor"], old["q_previous"]),
                  global_markov=full, displacement_error=error,
                  improved_q=int((log_q < old_q.ravel()).sum()),
                  **objective, p_upper=best_p, q_upper=best_q, p_unrefined=unrefined,
                  p_975=cutoff(old["p_floor"], best_p), q_975=cutoff(old["q_floor"], best_q),
                  p_975_unrefined=cutoff(old["p_floor"], unrefined),
                  p_gt_q=bool(old["p_floor"] > best_q))
    return result, audit, prices
