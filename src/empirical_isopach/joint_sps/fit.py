"""Calibrate disjoint SPS components and constrain excess with intact sections."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..models.footprints import event
from .templates import (EXCESS, atoms, certain, excess_evidence, prepare, resolve, share_shape,
                        subtotals, supported)


VOLUME_FACTOR = 2.


def alternatives(row, owners):
    """Require all interpretations to be evaluable, including every pooled lobe."""
    if not certain(row) and not (row.attribution == "ambiguous" and "|" in row.phases):
        return ()
    groups = tuple(resolve(group, owners) for group in row.phases.split("|"))
    return groups if all(groups) else ()


def operator(row, owners, data, i):
    """Return a sum, a mixture, or a guaranteed one-sided package constraint."""
    direct = alternatives(row, owners)
    if direct:
        return ("mixture" if len(direct) > 1 else "package"), direct
    if not certain(row) and not (row.attribution == "ambiguous" and "|" in row.phases):
        return "section", ()
    groups = [atoms(label) for label in row.phases.split("|")]
    if any("ALL" in group for group in groups):
        return "section", ()
    common, union = frozenset.intersection(*groups), frozenset.union(*groups)
    parts = [(j, atoms(name)) for j, name in enumerate(owners) if name != EXCESS]
    # A reported A+B(+...) caps A even if B is missing. Conversely a
    # reading of A puts a floor on an inseparable A+B map.
    inside = tuple(j for j, p in parts if p <= common)
    if inside and not data.reported_minimum[i]:
        return "cap", (inside,)
    covering = tuple(j for j, p in parts if p & union)
    if (covering and (not data.censored[i] or data.interval[i])
            and union <= frozenset.union(*(atoms(owners[j]) for j in covering))):
        return "floor", (covering,)
    return "section", ()


def _term(data, groups, components, weight, *, direction=None):
    """Composite log discrepancy and its gradient in the log multipliers."""
    counts = np.array(list(map(len, groups)))
    at = np.repeat(np.arange(len(counts)), counts)
    first = counts.cumsum() - counts
    mask = np.full((len(at), len(components)), -np.inf)
    for i, group in enumerate(g for row in groups for g in row):
        mask[i, list(group)] = 0.
    base = mask + np.column_stack([c.logs(data.xy) for c in components])[at]
    expanded = data.subset(at).reported_bounds()
    side = None if direction is None else np.asarray(direction)[at]

    def evaluate(offsets):
        z = base + offsets
        mu = logsumexp(z, axis=1)
        loss, grad = event(expanded, mu, robust=1.5)
        if side is not None:
            # Positive for a floor, negative for a cap. Neither pushes an
            # already feasible sum towards the threshold.
            satisfied = (side != 0) & ~expanded.censored & (side * (mu - expanded.log_value) >= 0.)
            loss[satisfied] = grad[satisfied] = 0.
        logp = np.logaddexp.reduceat(-loss, first)
        factor = weight[at] * grad * np.exp(-loss - logp[at])
        jac = np.exp(z - mu[:, None]).T @ factor
        return weight @ (np.log(counts) - logp), jac

    return evaluate


def _blocks(table, sections, components, *, extra=None):
    """Share operators and location weights between calibration and geometry."""
    owners = tuple(c.owner for c in components)
    rows, groups, labels, sides = [], [], [], []
    open_sections = set()
    pooled = {}
    for i, r in enumerate(table.readings):
        method, options = operator(r, owners, table.data, i)
        if method in {"section", "cap", "floor"}:
            open_sections.add(r.section)
        if options:
            sides.append({"cap": -1, "floor": 1}.get(method, 0))
            rows.append(i)
            groups.append(options)
            labels.append(r.section)

        if extra and i in extra:
            indices, value, minimum = extra[i]
            pooled[len(rows)] = value, minimum
            rows.append(i)
            groups.append((indices,))
            labels.append(r.section)
            sides.append(1)

    # A complete log supplies a total even when attribution is uncertain.
    # When no unassigned field can be fitted, an unresolved stack can only
    # bound the subtotal from above. Never turn a partial stack into a cap.
    d = sections.data
    caps = np.array([s in open_sections and EXCESS not in owners for s in sections.ids])
    keep = (~caps & (~d.reported_minimum | np.isin(sections.ids, list(open_sections))))
    keep |= caps & ~d.reported_minimum
    selected = d.subset(keep)
    cap = caps[keep]
    selected.log_value[cap & selected.interval] = selected.interval_log_upper[cap & selected.interval]
    selected.interval_log_upper[cap] = np.nan
    selected.censored[cap] = True
    selected.lower_censored[cap] = False

    # Share one unit per location across visits. A log with both components
    # and their derived total divides its weight evenly between the two views.
    coords = {r.section: tuple(xy) for r, xy in zip(table.readings, table.data.xy, strict=True)}
    totals = [s for s, use in zip(sections.ids, keep, strict=True) if use]
    used = set(labels) | set(totals)
    n = Counter(coords[s] for s in used)
    visits = {s: 1./n[coords[s]] for s in used}
    both = set(labels) & set(totals)
    for s in both:
        visits[s] *= .5
    if rows:
        count = Counter(labels)
        weight = np.array([visits[s] / count[s] for s in labels])
        obs = table.data.subset(rows)
        for k, (lo, minimum) in pooled.items():
            obs.log_value[k] = lo
            obs.reported_minimum[k] = minimum
        side = np.asarray(sides)
        high = (side == -1) & obs.interval
        obs.log_value[high] = obs.interval_log_upper[high]
        obs.interval_log_upper[side != 0] = np.nan
        obs.censored[side != 0] = obs.lower_censored[side != 0] = False
        yield obs, groups, weight, side, None
    if totals:
        # Score the named sum at fully allocated sections. An excess
        # component can consume unused budget but cannot fill a named misfit.
        all_parts = (tuple(range(len(components))),)
        named = (tuple(j for j, owner in enumerate(owners) if owner != EXCESS),)
        weight = np.array([visits[s] for s in totals])
        yield selected, [all_parts if s in open_sections else named for s in totals], weight, selected.reported_minimum.astype(int), totals


def _evidence(table, sections, components):
    for data, groups, weight, side, _ in _blocks(table, sections, components):
        yield _term(data, groups, components, weight, direction=side)


def penalty(log_volume, offsets, target, factor):
    """Soft box, flat inside. The volume derivative is the component mass share."""
    z = log_volume + offsets
    total = logsumexp(z)
    deviation = total - np.log(target)
    edge = np.log(factor)
    gap = deviation - np.clip(deviation, -edge, edge)
    precision = np.log(1.25)**-2
    return .5 * precision * gap**2, precision * gap * np.exp(z - total)


def calibration_objective(table, sections, components, target, factor):
    if target is not None and (not np.isfinite(target) or target <= 0. or
                               not np.isfinite(factor) or factor < 1.):
        raise ValueError("Need a positive reference volume and factor of at least one")
    terms = list(_evidence(table, sections, components))
    volumes = np.log([c.volume() for c in components])
    precision = np.array([1. if c.name == EXCESS else np.log(1.5)**-2 for c in components])

    def objective(a):
        value, gradient = .5 * (a * a) @ precision, a * precision
        for term in terms:
            loss, grad = term(a)
            value += loss
            gradient += grad
        if target is not None:
            loss, grad = penalty(volumes, a, target, factor)
            value += loss
            gradient += grad
        return value, gradient

    return objective


def calibrate(table, sections, components, target=None, factor=VOLUME_FACTOR):
    objective = calibration_objective(table, sections, components, target, factor)
    result = minimize(objective, np.zeros(len(components)), method="L-BFGS-B", jac=True,
                      options={"ftol": 1.e-12, "maxiter": 500, "maxls": 50})
    if not result.success or not np.isfinite(result.fun):
        raise ArithmeticError(result.message)
    return result.x


@dataclass(frozen=True)
class Joint:
    components: tuple
    offsets: np.ndarray
    reference: object
    positives: int
    omitted: tuple
    reason: str
    prior_km3: float | None = None
    factor: float | None = None
    reach: dict | None = None
    sharing: dict | None = None

    @property
    def owners(self):
        return tuple(c.owner for c in self.components)

    @property
    def volumes(self):
        return {c.name: c.volume(a) for c, a in zip(self.components, self.offsets, strict=True)}

    @property
    def volume_km3(self):
        return sum(self.volumes.values())

    @property
    def named_km3(self):
        return sum(v for key, v in self.volumes.items() if key != EXCESS)

    def log_components(self, xy):
        return np.column_stack([c.logs(xy) for c in self.components]) + self.offsets

    def log_total(self, xy, *, named_only=False):
        logs = self.log_components(xy)
        if named_only:
            logs = logs[:, np.array(self.owners) != EXCESS]
        return logsumexp(logs, axis=1)

    def grids(self):
        return {c.name: c.grid(a) for c, a in zip(self.components, self.offsets, strict=True)}

    def total_grid(self, *, named_only=False):
        grids = self.grids()
        if named_only:
            grids.pop(EXCESS, None)
        field = next(iter(grids.values()))
        total = logsumexp([g.log10_cm * np.log(10.) for g in grids.values()], axis=0)
        return replace(field, log10_cm=total / np.log(10.))


def assemble(table, sections, mesh, reference, named, omitted, *, factor=VOLUME_FACTOR,
             segmented=True, published_km3=None, minimum_seeds="off"):
    """Seed excess from positive differences and refine its segmented reach.

    Only full-data publication may supply a matching single-field estimate.
    Holdouts always use the single field fitted to the training sections.
    """
    if not named:
        raise ValueError("No named phase with a resolved terminal contour")
    if segmented:
        if reference is not None:
            reference = reference.segmented()
        named = tuple(c.segmented() for c in named)
    initial = calibrate(table, sections, named)
    mixed = minimum_seeds in {"mixed", "adaptive"}
    seed_policy = "direct" if mixed else minimum_seeds
    positive, weight, bounded = excess_evidence(
        table, sections, named, initial, minimum_seeds=seed_policy)
    sharing = None
    count = len(np.unique(positive.xy, axis=0))
    reason = "Insufficient distinct positive excesses" if count else "No supported positive excess"
    components = tuple(named)
    if supported(positive):
        observed = subtotals(table, sections) if positive.reported_minimum.any() else None
        mixed = mixed and positive.reported_minimum.any()
        if mixed:
            from .minimum import mixed_template
            excess, applied, trace = mixed_template(
                mesh, positive, observed, reference, weight, adaptive=minimum_seeds == "adaptive")
            sharing = dict(bounded_sections=bounded, residual_fraction=weight, applied=applied, **trace)
        else:
            excess = mesh.one(EXCESS, positive, observed)
        if excess is None:
            reason = "No resolved excess anchor"
        else:
            if segmented and not mixed:
                excess, applied = share_shape(excess, reference, weight)
                sharing = dict(bounded_sections=bounded, residual_fraction=weight, applied=applied)
            components += (excess.segmented() if segmented else excess,)
            reason = ""
    free = calibrate(table, sections, components) if not reason else initial
    joint = Joint(components, free, reference, count, omitted, reason, sharing=sharing)
    target = published_km3
    if target is None and reference is not None:
        target = reference.volume()

    def finish(model):
        if not segmented or reason:
            return model
        from .section_geometry import refine

        return refine(table, sections, model)

    unconstrained = finish(joint)
    if target is None or factor is None:
        return unconstrained, unconstrained
    # The constrained and free fits must each start from their own amplitudes.
    scaled = calibrate(table, sections, components, target, factor)
    return unconstrained, finish(replace(joint, offsets=scaled, prior_km3=target, factor=factor))


def fit(table, *, resolution=(289, 480), split=None, exclude=(), factor=VOLUME_FACTOR, segmented=True):
    """Return the initialization control and the evidence-conditioned joint fit.

    Non-segmented or custom-prior experiments retain the historical API.
    """
    if segmented and factor == VOLUME_FACTOR:
        from .evidence import reconstruct
        _, _, base, result, _ = reconstruct(table, resolution=resolution, split=split, exclude=exclude)
        if result is None:
            raise ValueError("No named phase with a resolved terminal contour")
        return base, result
    return assemble(table, *prepare(table, resolution=resolution, split=split, exclude=exclude),
                    factor=factor, segmented=segmented)
