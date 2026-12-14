"""Evaluate omitted posterior mass and a dependence-safe alternative selection rule."""

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, logsumexp

from .calibration_events import COUNTS, TAIL, adaptive, bivariate, cluster, pair_coordinates
from .calibration_receipts import require

EPS = 1.e-5
ORDERS = (64, 128, 256, 512, 1024, 2048)
TOL = 1.e-7
GROUP_COLUMNS = ("product", "joint", "product_omitted", "joint_omitted", "tv",
                 "upper_omitted", "lower_retained", "alternative_omitted",
                 "alternative_upper_omitted", "alternative_lower_retained")


@dataclass
class Rule:
    score: np.ndarray
    screen: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    alternative: np.ndarray


def posterior(log_mass):
    total = float(logsumexp(log_mass))
    require(np.isfinite(total), "Event probability not resolved")
    return np.exp(log_mass - total), total


def rank(weights):
    """Use the same cumulative criterion, sort and minimum size as production."""
    order = np.argsort(-weights)
    count = min(len(order), max(96, 1 + np.searchsorted(weights[order].cumsum(), .99999)))
    mask = np.zeros(len(order), bool)
    mask[order[:count]] = True
    return mask


def conservative(lower, upper):
    order = np.argsort(-upper)
    # Compare positive tail sums with the retained lower bound, avoiding subtraction.
    outside = np.r_[upper[order][::-1].cumsum()[::-1][1:], 0.]
    inside = lower[order].cumsum()
    ok = (inside > 0.) & ((1. - EPS) * outside <= EPS * inside)
    count = max(96, 1 + int(np.argmax(ok))) if ok.any() else len(order)
    mask = np.zeros(len(order), bool)
    mask[order[:count]] = True
    return mask


def selection(point, logp, count=1, production=None):
    """Upper and lower joint probability envelopes from the marginal probabilities."""
    require(logp.ndim == 2 and len(point) == len(logp) and count >= 1 and (logp <= 0.).all(),
            "Expected log probabilities for each component and event")
    weights, _ = posterior(point)
    lower = weights * np.maximum(0., 1. + count * np.expm1(logp).sum(axis=1))
    upper = weights * np.exp(logp.min(axis=1))
    if logp.shape[1] == count == 1:
        lower = upper.copy()
    score = point + count * logp.sum(axis=1) if production is None else production
    product, _ = posterior(score)
    return Rule(score, rank(product), lower, upper, conservative(lower, upper))


def omitting_bound(upper, lower):
    return upper / (upper + lower) if upper else 0.


def aggregates(rule, weights, group_size):
    """Retain per-group contributions to each mass and variation calculation."""
    product, _ = posterior(rule.score)
    inside = rule.screen
    parts = [product, weights, product * ~inside, weights * ~inside, .5 * abs(weights - product),
             rule.upper * ~inside, rule.lower * inside, weights * ~rule.alternative,
             rule.upper * ~rule.alternative, rule.lower * rule.alternative]
    groups = np.stack([part.reshape(-1, group_size).sum(axis=1) for part in parts])
    return groups.T


def metrics(groups):
    product, joint, nominal, omitted, tv, high, low, alternative, high2, low2 = groups.sum(axis=0)
    np.testing.assert_allclose([product, joint], [1., 1.], atol=1e-10, rtol=0.)
    return dict(screen_loss=nominal, actual_loss=omitted, total_variation=tv,
                loss_bound=omitting_bound(high, low), alternative_loss=alternative,
                alternative_bound=omitting_bound(high2, low2))


def numerical_step(order, point, log_event, rule, previous, tail_count=0):
    weights, evidence = posterior(point + log_event)
    omitted = float(weights[~rule.screen].sum())
    logz = evidence - logsumexp(point)
    truncation = np.exp(np.log(2. * tail_count) + log_ndtr(-TAIL) - logz) if tail_count else 0.
    result = dict(order=order, actual_loss=omitted, log_event_probability=logz, truncation_bound=truncation,
                  evidence_change=None, mass_change=None, weight_change_tv=None)
    if previous is not None:
        old_weights, old = previous
        result.update(evidence_change=abs(result["log_event_probability"] - old["log_event_probability"]),
                      mass_change=abs(omitted - old["actual_loss"]),
                      weight_change_tv=.5 * np.abs(weights - old_weights).sum())
    return weights, result


def stable(step):
    if step["order"] == 0:
        return True
    changes = [step[k] for k in ("evidence_change", "mass_change", "weight_change_tv")]
    return (all(v is not None and v < TOL for v in changes) and step["truncation_bound"] < 1.e-10)


def assess(point, rule, weights, history, group_size, checks=()):
    last = history[-1]
    groups = aggregates(rule, weights, group_size)
    score = metrics(groups)
    difference = score["actual_loss"]
    change = last["mass_change"] or 0.
    good = stable(last) and all(t["absolute_log_difference"] < 1.e-5 for t in checks)

    def classify(limit):
        if not good or abs(difference - limit) <= change:
            return "unresolved"
        return "above" if difference > limit else "below"

    if good:
        require(difference <= score["loss_bound"] + TOL, "Marginal loss bound violated")
        require(score["alternative_bound"] <= EPS + 1e-12, "Conservative screen failed")
        require(score["alternative_loss"] <= score["alternative_bound"] + TOL, "Alternative loss bound violated")
    record = dict(
        proposed=len(point), screen_selected=int(rule.screen.sum()), joint_selected=int(rank(weights).sum()),
        alternative_selected=int(rule.alternative.sum()), **score,
        log_joint_over_product=last["log_event_probability"] + logsumexp(point) - logsumexp(rule.score),
        final_order=last["order"], resolved=bool(good), nominal=classify(EPS), numerical=classify(2. * EPS),
    )
    return record, history, list(checks), groups


def closed_form(point, log_event, rule, group_size):
    weights, step = numerical_step(0, point, log_event, rule, None)
    return assess(point, rule, weights, [step], group_size)


def real_result(panel):
    rule = selection(panel.point, panel.logp, production=panel.screen)
    if panel.logp.shape[1] == 1:
        return closed_form(panel.point, panel.logp[:, 0], rule, panel.group_size)
    coords = pair_coordinates(panel)
    previous = None
    history = []
    for n in ORDERS:
        log_event = bivariate(coords, n)
        previous = numerical_step(n, panel.point, log_event, rule, previous)
        weights, step = previous
        history.append(step)
        if stable(step):
            break
    indices = {"largest": int(weights.argmax())}
    if not rule.screen.all():
        indices["largest_omitted"] = int(np.where(rule.screen, -1., weights).argmax())
    checks = [dict(location=key, **adaptive(coords, i, log_event[i])) for key, i in indices.items()]
    return assess(panel.point, rule, weights, history, panel.group_size, checks)


def repeated_results(point, logp, limit, correlation, counts, group_size):
    """Compute all requested cluster sizes together and retain the first passing order of each."""
    rules = {m: selection(point, logp[:, None], m) for m in counts}
    previous = {m: None for m in counts}
    history = {m: [] for m in counts}
    complete = {}
    for order in ORDERS:
        block = cluster(limit, correlation, order)
        with np.errstate(divide="ignore"):
            logs = np.log(block)
        for m in counts:
            if m in complete:
                continue
            j = COUNTS.index(m)
            previous[m] = numerical_step(order, point, logs[:, j], rules[m], previous[m], tail_count=m)
            weights, step = previous[m]
            history[m].append(step)
            if stable(step) or order == ORDERS[-1]:
                complete[m] = assess(point, rules[m], weights, history[m], group_size)
        if len(complete) == len(counts):
            break
    return complete
