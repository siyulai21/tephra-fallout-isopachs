"""Aggregate nominal and bounded-event regional survival probabilities."""
from itertools import combinations

import numpy as np

from .enco_joint_checks import condition, independent
from .enco_joint_data import covariance
from .enco_joint_gaussian import Limits, cdf, evaluate, frechet, select
from .enco_joint_limits import CUTS, ROLES
from .enco_overlap_data import SHAPES, TOL, discrepancy, geo

PAIRS = tuple(combinations(range(len(ROLES)), 2))
FIXED = CUTS.index("2-cm")
MEDIAN = CUTS.index("q0.5")


def stack(boxes):
    return Limits(*(np.stack([getattr(v, k) for v in boxes], axis=1) for k in ("low", "high")))


def select_item(box, index):
    return Limits(box.low[index], box.high[index])


def totals():
    n = len(CUTS)
    return {name: Limits(np.zeros((k, n)), np.zeros((k, n))) for name, k in
            (("m", len(ROLES)), ("j", len(PAIRS)), ("h", len(PAIRS)), ("l", len(PAIRS)))}


def accumulate(out, weights, values):
    values.verify()
    out.low[:] += np.einsum("i,ijk->jk", weights, values.low)
    out.high[:] += np.einsum("i,ijk->jk", weights, values.high)


def product(a, b):
    return Limits(a.low*b.low, a.high*b.high).verify()


def same_label(a, b, event):
    """Bound a*b/e by intersecting with the separate marginal upper bounds.

    Choose the smaller ratio before multiplying to avoid overflow when the
    reading event is tiny. If e_low=0 the separate cap remains valid.
    """
    left = np.divide(a.low, event.high, out=np.zeros_like(a.low), where=event.high > 0.)
    ratio = np.minimum(a.high, event.low)
    right = np.divide(ratio, event.low, out=np.ones_like(a.high), where=event.low > 0.)
    value = Limits(left*b.low, np.minimum.reduce([a.high, b.high, right*b.high]))
    return value.intersect(Limits(np.zeros_like(a.low), np.broadcast_to(event.high, a.low.shape)))


def normalized(raw, lo=1., hi=1., omitted=0.):
    """All numerators share one denominator, including skipped labels."""
    if not 0. < lo <= hi <= 1. or not 0. <= omitted <= hi+TOL:
        raise ValueError("Invalid evidence or omitted mass")
    out = {}
    for k, v in raw.items():
        upper = np.minimum(1., (v.high+omitted)/lo)
        lower = np.maximum(0., v.low/hi)
        out[k] = Limits(lower, upper).verify()
    return out


def labelled(assigned, weights, single):
    """Preserve every native label, independently redrawing its completion."""
    labels, unique = np.unique(assigned[:, 0]*SHAPES+assigned[:, 1], return_inverse=True)
    mass = np.bincount(unique, weights, minlength=len(labels))
    if not (mass > 0.).all() or abs(mass.sum()-1.) > 1.e-10:
        raise ArithmeticError("Invalid per-label slot masses")
    within = weights/mass[unique]
    discrepancy(np.bincount(unique, within), np.ones_like(mass), 1.e-10)

    def collapse(value):
        total = np.zeros((len(mass), *value.shape[1:]))
        np.add.at(total, unique, within[:, None, None]*value)
        if (total > 1.+1.e-12).any():
            raise ArithmeticError("Invalid per-label probabilities")
        return np.minimum(total, 1.)

    collapsed = Limits(collapse(single.low), collapse(single.high)).verify()
    components = [product(select_item(collapsed, (slice(None), j)),
                          select_item(collapsed, (slice(None), k))) for j, k in PAIRS]
    return mass, stack(components)


def packet(field, assigned, xy, cuts, observed):
    """Use the full stored mixture, including actual weights and duplicated slots."""
    raw = field.weights
    if not (raw > 0.).all() or abs(raw.sum()-1.) > 1.e-10 or not np.isfinite(raw).all():
        raise ValueError("Inactive or unnormalized packet weights")
    weights = raw/raw.sum()
    result = totals()
    shape = (len(weights), len(xy), len(CUTS))
    single = Limits(np.full(shape, np.nan), np.full(shape, np.nan))
    minimum = np.inf
    for slots in field.groups:
        basis = geo.basis(xy, field.axis, *slots.design, field.covariance, field.continuation)
        base = geo.transported_mean(xy, field.axis, slots.design[0], field.continuation)
        cov = basis@slots.covariance@basis.T
        sd, corr = covariance(cov)
        minimum = min(minimum, sd.min()**2)
        if minimum <= 1.e-12:
            raise ArithmeticError("Changed packet variance floor")
        offset = base[slots.shape]+slots.beta@basis.T
        x = (offset[:, :, None]-cuts)/sd[None, :, None]
        local = cdf(x)
        single.low[slots.index] = local.low
        single.high[slots.index] = local.high
        joint, independent_residual = [], []
        for j, k in PAIRS:
            u = select_item(local, (slice(None), j))
            v = select_item(local, (slice(None), k))
            if np.array_equal(xy[j], xy[k]):
                value = cdf(np.minimum(x[:, j], x[:, k]))
            else:
                if abs(corr[j, k]) >= 1.:
                    raise ArithmeticError("Singular stored forecast pair")
                value = cdf(x[:, j], x[:, k], corr[j, k])
            joint.append(value.widen().intersect(frechet(u, v)))
            independent_residual.append(product(u, v))
        w = weights[slots.index]
        accumulate(result["j"], w, stack(joint))
        accumulate(result["h"], w, stack(independent_residual))
    accumulate(result["m"], weights, single)
    mass, by_label = labelled(assigned, weights, single)
    accumulate(result["l"], mass, by_label)
    out = normalized(result)
    gap = np.maximum(out["m"].low-(1.-observed), (1.-observed)-out["m"].high)
    if np.max(gap) > TOL:
        raise ArithmeticError("Stored packet differs at a marginal probe")
    return out, dict(unique_labels=len(mass), min_stored_variance=minimum,
                     stored_weight_error=abs(raw.sum()-1.), marginal_miss=max(0., gap.max()))


def solve_group(obj, xy, evidence):
    """Per-label joint numerators conditional on exact readings, before aggregation."""
    count = len(obj.x)
    bounded = obj.b.size > 0
    event = Limits(obj.event.low[:, None], obj.event.high[:, None])
    lo, hi = obj.lo[:, None, :], obj.hi[:, None, :]
    orders = []

    def intersection(indices, kind):
        sel = list(indices)
        prior = obj.ah if kind == "h" else obj.a
        block = prior[np.ix_(sel, sel)]
        cuts = obj.x[:, sel].transpose(0, 2, 1)
        duplicate = (kind == "j" and np.array_equal(xy[sel[0]], xy[sel[-1]]))
        if bounded:
            result, rule, allowance = evaluate(block, obj.b, obj.c[sel], cuts, lo, hi,
                                               evidence, event, coincident=duplicate)
            orders.append(dict(kind=kind, first=ROLES[sel[0]], second=ROLES[sel[-1]],
                               labels=count, rho=rule.rho, order=rule.order, met=rule.goal_met,
                               factor=rule.remainder, analytic=allowance,
                               width=(result.high-result.low).max()))
            return result
        if kind == "m":
            return cdf(cuts[..., 0])
        if duplicate:
            return cdf(np.min(cuts, axis=-1)).widen()
        if abs(block[0, 1]) >= 1.:
            raise ArithmeticError("Singular point-conditioned pair")
        return cdf(cuts[..., 0], cuts[..., 1], block[0, 1]).widen()

    single = [intersection((i,), "m") for i in range(len(ROLES))]
    joint, shared, label = [], [], []
    for i, j in PAIRS:
        a, b = single[i], single[j]
        # Given the reading event, neither pair can exceed either local
        # numerator. The common denominator is its event probability e.
        cap = Limits(np.maximum(0., a.low+b.low-event.high), np.minimum(a.high, b.high)).verify()
        coherent = intersection((i, j), "j").intersect(cap)
        if bounded:
            correlated = intersection((i, j), "h").intersect(cap)
            redrawn = same_label(a, b, event).intersect(cap)
        else:
            correlated = redrawn = product(a, b).intersect(cap)
        joint.append(coherent)
        shared.append(correlated)
        label.append(redrawn)
    return dict(m=stack(single), j=stack(joint), h=stack(shared), l=stack(label)), orders


def recheck(obj, xy, answers, row, group, shape, evidence):
    """Only the highest-ranked native label in each survey receives this extra check."""
    records = []
    tests = []
    for pos, (i, j) in enumerate(PAIRS):
        same = np.array_equal(xy[i], xy[j])
        if same:
            raise ArithmeticError("The independent archive check requires distinct locations")
        ix = [i, j]
        a = obj.a[np.ix_(ix, ix)]
        c = obj.c[ix]
        if not obj.b.size:
            for t, cut in enumerate(CUTS):
                value, error = condition(*obj.x[row, ix, t], a[0, 1])
                low, high = [float(x[row, pos, t]) for x in (answers["j"].low, answers["j"].high)]
                if error > TOL or not low-TOL <= value <= high+TOL:
                    raise ArithmeticError("Point-only conditional integration failed")
                records.append(dict(group=group, shape=shape, first=ROLES[i], second=ROLES[j],
                                    threshold=cut, kind="j", integrated=value, order_error=error,
                                    floor=low, ceiling=high))
        else:
            tests.append((select(a, obj.b, c, evidence).rho, pos))
    if tests:
        rho, pos = max(tests, key=lambda item: item[0])
        i, j = PAIRS[pos]
        ix = [i, j]
        for kind, covariance in (("j", obj.a), ("h", obj.ah)):
            for t in (FIXED, MEDIAN):
                result = independent(obj.lo[row], obj.hi[row], covariance[np.ix_(ix, ix)],
                                     obj.b, obj.c[ix], obj.x[row, ix, t],
                                     select_item(answers[kind], (row, pos, t)))
                records.append(dict(group=group, shape=shape, first=ROLES[i], second=ROLES[j],
                                    threshold=CUTS[t], kind=kind, coherent_rho=rho, **result))
    return records


def full(objects, audit):
    """Retain all denominators, bounding a skipped numerator by its event probability."""
    raw = totals()
    orders, checks, groups = [], [], []
    for j, block in enumerate(objects["models"]):
        ranks = objects["ranks"][j]
        keep = np.flatnonzero(ranks <= audit["retained"])
        weights = objects["weights"][j]
        groups.append(dict(group=j, first=int(ranks.min()), kept=len(keep),
                           event_lower=weights@block.event.low, event_upper=weights@block.event.high,
                           omitted_upper=weights@(block.event.high*(ranks > audit["retained"]))))
        if not len(keep):
            continue
        obj = block.subset(keep)
        states, rules = solve_group(obj, objects["xy"], audit["lower"])
        for k, v in states.items():
            accumulate(raw[k], weights[keep], v)
        orders.extend(dict(group=j, **r) for r in rules)
        if ranks.min() == 1:
            row = int(np.argmin(ranks[keep]))
            checks = recheck(obj, objects["xy"], states, row, j, int(keep[row]), audit["lower"])
    if (sum(g["kept"] for g in groups) != audit["retained"] or not checks
            or abs(sum(g["omitted_upper"] for g in groups)-audit["omitted"]) > TOL):
        raise ArithmeticError("Incomplete full posterior checks")
    result = normalized(raw, audit["lower"], audit["upper"], audit["omitted"]+audit["tiny_reserve"])
    return result, orders, checks, groups
