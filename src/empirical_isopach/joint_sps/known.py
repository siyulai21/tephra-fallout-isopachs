"""Conditional joint SPS accounting for beds without a separate map."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..core.observations import Observations
from ..models.footprints import event
from ..thickness_area.terminal import segmented_drop
from . import continuation, evidence, fit
from .templates import EXCESS, atoms, certain


POOL = "Pooled known"


@dataclass(frozen=True)
class Beds:
    """Disjoint lower budgets and an audit of labels held out of the pool."""

    labels: tuple
    deferred: tuple
    sections: tuple
    data: Observations
    mixed: tuple
    starts: tuple

    def floors(self):
        d = self.data
        return {s: d.log_value[i] for i, s in enumerate(self.sections)
                if not d.censored[i] or d.interval[i]}

    def extra(self, owners):
        """A measured A+B bounds A+remainder from below, not the remainder alone."""
        if EXCESS not in owners:
            return {}
        extra = {}
        floors = self.floors()
        for j, s in enumerate(self.sections):
            if s in floors:
                extra[self.starts[j]] = ((owners.index(EXCESS),), floors[s], self.data.reported_minimum[j])
        # Distinct reports A+B and C in one log imply A+R >= (A+B)+C.
        # Retain R >= C as well. Never spend the same remainder twice.
        groups = defaultdict(list)
        for info in self.mixed:
            groups[info[0]].append(info)
        for s, rows in groups.items():
            names = frozenset().union(*(item[2] for item in rows))
            indices = tuple(k for k, owner in enumerate(owners)
                            if owner == EXCESS or atoms(owner) & names)
            lo = logsumexp([floors.get(s, -np.inf), *(item[3] for item in rows)])
            extra[rows[0][1]] = indices, lo, any(item[4] for item in rows)
        return extra


def inventory(table, owners, *, exclude=(), confirmed=()):
    """Use a disjoint log containing mapped beds or an explicit stratigraphic link.

    A name alone need not be additive across different classification schemes.
    The section reduction upstream checks that rows in a log are disjoint.
    """
    if POOL in owners:
        raise ValueError("Apply sparse accounting only once, to the original joint")
    mapped = frozenset().union(*(atoms(s) for s in owners if s != EXCESS))
    log = defaultdict(list)
    rows = defaultdict(list)
    present = set()
    linked = set(confirmed)
    for i, row in enumerate(table.readings):
        log[row.section].append(i)
        if certain(row):
            names = atoms(row.phases)
            present.update(names)
            if not names.intersection(exclude):
                rows[row.section].append((i, names))
    for group in rows.values():
        names = frozenset().union(*(u for _, u in group))
        if names & mapped:
            linked.update(names)
    labels = (present & linked) - mapped - set(exclude)
    deferred = present - mapped - labels
    ids, starts, bounds, mixed = [], [], [], []
    d = table.data.reported_bounds()
    for section, group in rows.items():
        ix, seen = [], set()
        for i, names in group:
            if not names & labels or names - mapped - labels:
                continue
            if names & mapped:
                if not d.censored[i] or d.lower_censored[i]:
                    mixed.append((section, i, names, d.log_value[i], d.lower_censored[i] and not d.interval[i]))
            else:
                ix.append(i)
                seen.update(names)
        if not ix:
            continue
        low = logsumexp(np.where(d.censored[ix] & ~d.lower_censored[ix], -np.inf, d.log_value[ix]))
        # A partial log bounds the pool above only with every constituent.
        # For a closed stack, subtract the *lower* endpoints of fully mapped
        # packages from its upper endpoint. Unattributed material stays available.
        high = (logsumexp(np.where(d.interval[ix], d.interval_log_upper[ix],
                                   np.where(d.lower_censored[ix], np.inf, d.log_value[ix])))
                if seen == labels else np.inf)
        if seen != labels and table.readings[ix[0]].section_completeness == "complete":
            other = [i for i in log[section] if i not in ix]
            upper = np.where(d.interval[ix], d.interval_log_upper[ix],
                             np.where(d.lower_censored[ix], np.inf, d.log_value[ix]))
            room = [logsumexp(upper)]
            for i in other:
                right = d.interval_log_upper[i] if d.interval[i] else (
                    np.inf if d.lower_censored[i] else d.log_value[i])
                row = table.readings[i]
                if certain(row) and atoms(row.phases) <= mapped and (not d.censored[i] or d.interval[i]):
                    if right == d.log_value[i]:
                        continue
                    right += np.log(-np.expm1(d.log_value[i] - right))
                room.append(right)
            high = logsumexp(room)
        if not np.isfinite(low) and not np.isfinite(high):
            continue
        starts.append(ix[0])
        ids.append(section)
        bounds.append((low, high))
    lo, hi = np.asarray(bounds).reshape(-1, 2).T
    span = np.isfinite(lo) & np.isfinite(hi) & (lo < hi)
    data = Observations(d.xy[starts], np.where(np.isfinite(lo), lo, hi),
                        span | ~np.isfinite(lo), d.log_sd[starts], d.row_ids[starts],
                        lower_censored=span, interval_log_upper=np.where(span, hi, np.nan),
                        reported_minimum=~np.isfinite(hi))
    return Beds(tuple(sorted(labels)), tuple(sorted(deferred)), tuple(ids), data, tuple(mixed), tuple(starts))


def _coordinates(xy, axis):
    return xy * np.array([1. / axis, axis])


def _distance(xy, length, drift):
    """SPS gauge with orthogonal flank vector. The vent is a focus."""
    dot = xy @ drift
    return (np.linalg.norm(xy, axis=-1) * np.sqrt(1. + drift @ drift) - dot) / length


def _pool(model, beds, table, sections):
    """Regularize one compact field, using neither another bed's wind nor its mass."""
    d = beds.data
    f = model.components[0].field
    xy = _coordinates(d.xy, f.axis)
    positive = ~d.censored | d.interval
    sites = np.unique(xy[positive], axis=0)
    if len(sites) < 3 or np.linalg.matrix_rank(sites - sites.mean(axis=0)) < 2:
        return None, "insufficient positions"
    if not np.any(~d.reported_minimum):
        return None, "lower bounds alone"
    radii = np.linalg.norm(sites, axis=1)
    length = np.median(radii[radii > 0.]) / 2.
    # Peak is weakly anchored to the median detection plus two e-folds.
    rays = sites[radii > 0.] / radii[radii > 0., None]
    mean = rays.mean(axis=0)
    direction = mean / np.sqrt(1. + 1./len(rays) - mean @ mean)
    peak = np.median(d.log_value[positive]) + 2.
    counts = Counter(map(tuple, d.xy))
    w = np.array([1. / counts[tuple(x)] for x in d.xy])
    # Complete sections limit the space left after resolved beds. Use the
    # actual mapped sum or the disjoint observed floors, whichever is larger.
    sd = sections.data.reported_bounds()
    finite = ~sd.lower_censored | sd.interval
    labels = np.asarray(sections.ids)[finite]
    ceiling = evidence._ceiling(labels, evidence._reserves(table, model.owners), len(model.owners))
    named = ceiling(model.log_components(sd.xy[finite]))[0]
    high = np.where(sd.interval, sd.interval_log_upper, sd.log_value)[finite]
    budget_xy = _coordinates(sd.xy[finite], f.axis)
    visits = Counter(map(tuple, budget_xy))
    weight = np.array([1. / visits[tuple(x)] for x in budget_xy])
    width = np.hypot(np.log(2.), sd.log_sd[finite])
    stop = np.sqrt(np.pi) * f.radii[-1]
    bounds = d.reported_bounds()

    def parameters(z):
        drift = direction + z[2:] / np.sqrt(1. + direction @ direction)
        scale = length * np.exp(.7 * z[1]) / np.sqrt(1. + drift @ drift)
        return peak + 2. * z[0], scale, drift

    def objective(z):
        top, scale, drift = parameters(z)
        q = _distance(xy, scale, drift)
        join = np.max(q[positive])

        def projected(q):
            return top - np.minimum(q, join) - segmented_drop(np.maximum(0., q - join))

        cost = .5 * (z @ z) + w @ event(bounds, projected(q), robust=1.5)[0]
        total = np.logaddexp(named, projected(_distance(budget_xy, scale, drift)))
        gap = (np.maximum(0., total - high) - np.maximum(0., named - high)) / width
        cost += .5 * (weight @ (gap * gap))
        if model.prior_km3:
            h = scale * np.sqrt(np.pi * np.sqrt(1. + drift @ drift))
            core = 2.e-5 * np.exp(top) * h**2 * (1. - (1. + join) * np.exp(-join))
            band = dict(outer_cm=np.exp(max(-700., top - join)), outer_sqrt_area_km=h * join,
                        rate_per_km=1./h, mapped_core_km3=core)
            added = continuation.segmented_tail(band, stop)["volume_km3"]
            cost += fit.penalty(np.log([model.volume_km3, added]), np.zeros(2),
                                model.prior_km3, model.factor)[0]
        return cost

    result = minimize(objective, np.zeros(4), method="L-BFGS-B", bounds=[(-3., 3.)]*4,
                      options={"maxls": 50})
    if not result.success or not np.isfinite(result.fun):
        return None, "unstable fit"
    top, scale, drift = parameters(result.x)
    join = np.max(_distance(xy[positive], scale, drift))
    rays = np.column_stack((np.sin(f.angles), np.cos(f.angles)))
    q = f.radii[:, None] * _distance(rays, scale, drift)
    if join >= q[-1].min() or join > 700.:
        return None, "unsupported terminal ellipse"
    field = replace(f, log10_cm=(top - q) / np.log(10.))
    t = np.exp(top - join)
    area, core, direct = continuation.superlevels(field, [t])
    root = np.sqrt(area[0])
    band = dict(outer_cm=t, outer_sqrt_area_km=root, mapped_core_km3=core[0],
                screen="conditional sparse pool", ranks=0, rate_per_km=join / root)
    levels = top - join - np.expm1(np.linspace(np.log1p(q.max() - join), 0., 2049))
    roots = np.sqrt(continuation._areas(field, levels))
    roots[-1] = root
    roots = np.maximum.accumulate(roots[::-1])[::-1]
    component = continuation.Component(POOL, POOL, field, d, direct, band, levels, roots).segmented()
    return component, "conditional pool"


def complete(table, sections, base, joint, *, exclude=(), confirmed=()):
    """Finish the primary joint fit using the sparse inventory of this register."""
    beds = inventory(table, joint.owners, exclude=exclude, confirmed=confirmed)
    result = joint
    status = "no direct lower evidence"
    if EXCESS in joint.owners:
        # A previously sufficient remainder needs no new geometry. Compare
        # discrepancies with the actual projected fields, including mixed beds.
        extra = beds.extra(joint.owners)
        if not extra:
            return joint, beds, "shared remainder / " + status
        ix = list(extra)
        limits = np.asarray([extra[i][1] for i in ix])

        def shortfall(trial):
            z = trial.log_components(table.data.xy[ix])
            predicted = np.array([logsumexp(row[list(extra[i][0])]) for i, row in zip(ix, z, strict=True)])
            return np.sum(np.maximum(limits - predicted, 0.)**2)

        before = shortfall(joint)
        if before == 0.:
            return joint, beds, "shared remainder / covered"
        trial, decision = evidence.refine(joint, table, sections, beds=beds)
        if shortfall(trial) < before:
            result, status = trial, decision["status"]
        else:
            status = "retained"
        return result, beds, "shared remainder / " + status
    if beds.floors():
        result, _ = evidence.refine(base, table, sections, beds=beds)
        pooled, status = _pool(result, beds, table, sections)
        if pooled is not None:
            result = replace(result, components=result.components + (pooled,),
                             offsets=np.append(result.offsets, 0.))
    return result, beds, status


def accounting(model, beds):
    """Keep local evidence and spatial predictions separate, including any deficits."""
    if not beds.sections:
        return
    floors = beds.floors()
    d = beds.data
    carrier = next((s for s in (EXCESS, POOL) if s in model.owners), None)
    values = np.exp(model.log_components(d.xy))
    for i, section in enumerate(beds.sections):
        lo = float(np.exp(floors.get(section, -np.inf)))
        hi = None if d.reported_minimum[i] else float(np.exp(
            d.interval_log_upper[i] if d.interval[i] else d.log_value[i]))
        total = float(values[i].sum())
        share = float(values[i, model.owners.index(carrier)]) if carrier else None
        deficit = max(0., lo - (share or 0.))
        yield dict(section=section, lower_cm=lo, upper_cm=hi, carrier=carrier,
                   carrier_cm=share, deficit_cm=deficit, map_sum_cm=total,
                   reserved_sum_cm=total + deficit)


def classification(owners, labels):
    """One carrier at most. Unresolved alternative names never establish extra mass."""
    if owners.count(EXCESS) + owners.count(POOL) > 1:
        raise ValueError("Sparse beds would be counted twice")
    if POOL in owners:
        if not labels:
            raise ValueError("A conditional pool needs identified beds")
        return "conditional_pool"
    if EXCESS in owners:
        return "shared_excess" if labels else "unassigned_only"
    return "local_only" if labels else "mapped_only"


def description(model, beds, status, table):
    """The component list is additive. A local floor is never another component."""
    kind = classification(model.owners, beds.labels)
    names = ", ".join(beds.labels)
    scope = {
        "conditional_pool": f"Conditional pool of sparse phases ({names}). One mapped contribution, "
                            "with no separate excess. Its reach and volume depend on the assumed dispersal.",
        "shared_excess": f"Unassigned excess with sparse beds ({names}). The same field can carry those "
                         "beds and other unresolved fallout. Their individual volumes are unknown.",
        "unassigned_only": "Unassigned excess only. No distinct sparse beds were identified for this field.",
        "local_only": f"Mapped subtotal. Sparse beds ({names}) have local constraints only. "
                      "Their volume is missing from this sum.",
        "mapped_only": "Mapped phases only. No separate pooled or excess field.",
    }[kind]
    if beds.deferred:
        scope += " Unresolved correlations (" + ", ".join(beds.deferred) + ") add no separate volume."
    return dict(kind=kind, scope=scope, status=status, known=beds.labels, unresolved=beds.deferred,
                mixed_evidence=[table.readings[i].evidence for _, i, *_ in beds.mixed],
                local_budgets=list(accounting(model, beds)))
