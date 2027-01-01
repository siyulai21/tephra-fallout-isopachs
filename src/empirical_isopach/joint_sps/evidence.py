"""Fit bounds on segmented SPS fields, conditional on the survey or phase templates."""
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..models.footprints import LOG2, event
from ..visualization.contour_limits import inner_contour, near_levels, outer_contour
from . import fit
from .continuation import project
from .section_geometry import _radius
from .templates import certain, resolve


POLICY = "sps-section-exposure-v1+ring-support-v1"
JOINT_POLICY = POLICY + "+known-beds-v1+shared-shape-v1+named-ring-support-v1"


def _reserves(table, owners):
    """Reserve only disjoint, resolved lower endpoints. Never split a pooled map."""
    result = defaultdict(list)
    d = table.data.reported_bounds()
    for i, row in enumerate(table.readings):
        if not certain(row) or (d.censored[i] and not d.lower_censored[i]):
            continue
        ids = resolve(row.phases, owners)
        if ids:
            result[row.section].append((ids, d.log_value[i]))
    return result


def _ceiling(labels, reserves, n):
    """Log of the sum with each directly measured package at least its lower end.

    Gives the largest violation across all complements without treating a
    derived difference as another observation. Unknown beds stay in the sum.
    """
    ii, jj, group, floor = [], [], [], []
    fixed = np.full(len(labels), -np.inf)
    for i, name in enumerate(labels):
        for indices, lo in reserves.get(name, ()):
            # An observed bed with no spatial carrier still consumes room.
            if not indices:
                fixed[i] = np.logaddexp(fixed[i], lo)
                continue
            group.extend([len(floor)] * len(indices))
            ii.extend([i] * len(indices))
            jj.extend(indices)
            floor.append(lo)
    ii, jj, group = (np.asarray(a, int) for a in (ii, jj, group))
    if len(set(zip(ii, jj))) != len(ii):
        raise ValueError("Overlapping package reservations")
    first = np.flatnonzero(np.diff(group, prepend=-1))

    def evaluate(z):
        if z.shape != (len(labels), n):
            raise ValueError("Unexpected component matrix")
        values = z.copy()
        active = np.ones(z.shape, bool)
        if len(first):
            low = np.logaddexp.reduceat(z[ii, jj], first) < floor
            active[ii, jj] = ~low[group]
            values[~active] = -np.inf
            k = first[low]
            values[ii[k], jj[k]] = np.asarray(floor)[low]
        total = np.logaddexp(logsumexp(values, axis=1), fixed)
        return total, np.exp(z - total[:, None]) * active

    return evaluate


def _block(data, groups, weight, side, labels, owners, reserves, pressure):
    """One contribution per location shared between stack and bed evidence."""
    counts = np.array(list(map(len, groups)))
    at = np.repeat(np.arange(len(counts)), counts)
    first = counts.cumsum() - counts
    mask = np.full((len(at), len(owners)), -np.inf)
    for i, group in enumerate(g for row in groups for g in row):
        mask[i, list(group)] = 0.
    obs = data.subset(at).reported_bounds()
    sign = np.asarray(side)[at]
    ceiling = _ceiling(labels, reserves, len(owners)) if labels is not None else None
    high = np.where(data.interval, data.interval_log_upper, data.log_value)
    finite = ~data.reported_minimum & (~data.lower_censored | data.interval)
    sd = np.hypot(LOG2, data.log_sd)

    def evaluate(logs):
        z = logs[at] + mask
        total = logsumexp(z, axis=1)
        loss, grad = event(obs, total, robust=1.5)
        # A structural inequality for a partly resolved package is a hinge.
        # A reported minimum instead has a smooth survival likelihood.
        satisfied = (sign != 0) & ~obs.censored & (sign * (total - obs.log_value) >= 0.)
        loss[satisfied] = grad[satisfied] = 0.
        logp = np.logaddexp.reduceat(-loss, first)
        cost = weight @ (np.log(counts) - logp)
        influence = weight[at] * grad * np.exp(-loss - logp[at])
        score = np.add.reduceat(influence[:, None] * np.exp(z - total[:, None]), first, axis=0)
        if ceiling and pressure:
            budget, shares = ceiling(logs)
            gap = np.where(finite, np.maximum((budget - high) / sd, 0.), 0.)
            cost += .5 * pressure * (weight @ (gap * gap))
            score += (pressure * weight * gap / sd)[:, None] * shares
        return cost, score
    return evaluate


def _reliability(c):
    # Shrink reach for thinly sampled phases by one location per parameter.
    count = len(np.unique(c.observations.xy, axis=0))
    return count / (count + 8.)


def _reach(c, r, angle):
    x, y = c.observations.xy.T
    radius = np.hypot(x / c.field.axis, y * c.field.axis)
    mid = np.median(radius[radius > 0.]) if np.any(radius > 0.) else 1.
    weight = r / (r + mid)
    # cos^6((a-b)/2) is positive semidefinite and vanishes on opposing rays.
    # A score at one bearing therefore has no direct leverage on the opposite
    # side. A common amplitude and shared observations can still couple them.
    modes = np.arange(1, 4)
    theta = angle[..., None] * modes
    basis = np.concatenate((np.ones_like(theta[..., :1]), np.cos(theta), np.sin(theta)), axis=-1)
    scales = np.sqrt(np.array([10., 15., 6., 1., 15., 6., 1.]) / 32.)
    return .55 * _reliability(c) * weight[..., None] * basis * scales


def _design(c, xy):
    """Local response of the final projected map to a smooth change of reach."""
    axis = c.field.axis
    x, y = xy.T
    u, v = x / axis, y * axis
    r = np.hypot(u, v)
    eps = 1.e-3

    def logs(step):
        q = _radius(r, c.field.radii[-1], step)
        return c.logs(xy * np.divide(q, r, out=np.ones_like(r), where=r > 0.)[:, None])

    slope = (logs(eps) - logs(-eps)) / (2. * eps)
    if c.observations.reported_minimum.all():
        slope = np.zeros_like(slope)
    return np.column_stack((np.full(len(x), .25), slope[:, None] * _reach(c, r, np.arctan2(u, v))))


def _flags(grid, levels):
    """Count the existing review flags separately at every scale and level."""
    import contourpy
    from ..models import review

    generator = contourpy.contour_generator(
        x=np.r_[grid.angles, 2. * np.pi], y=grid.radii,
        z=np.column_stack((grid.log10_cm, grid.log10_cm[:, 0])))
    for cm in levels:
        loops = review._polygons(generator, cm)
        if not loops or len(loops) != 1 or grid.log10_cm[0, 0] < np.log10(cm):
            yield None
            continue
        counts = review._measure_loop(loops[0], np.empty((0, 2)), np.empty(0, int))["by_scale"]
        yield np.array([row[key] for row in counts.values()
                        for key in ("inward_20", "inward_45", "outward_90")])


def _safe(old, new, data):
    """One closed vent-containing loop with no added bends on each reviewed rank."""
    outer = outer_contour(new, data)
    inner = inner_contour(new, data, outer)
    shown = near_levels(new, outer["level_cm"], inner["level_cm"])
    if not len(shown):
        before = outer_contour(old, data)
        if inner_contour(old, data, before)["level_cm"] is not None:
            return False
    levels = sorted(set(shown) | {cm for cm in (.1, .25, .5) if np.log10(cm) < new.log10_cm.max()})
    for a, b in zip(_flags(old, levels), _flags(new, levels), strict=True):
        if b is None or np.any(b > (a if a is not None else 0)):
            return False
    return True


def _move(c, beta):
    if c.observations.reported_minimum.all() or not beta.any():
        # No finite thin-side evidence. Retain the starting shape and its
        # assumed tail, and allow only a prior-regularized amount to move.
        return c
    f = c.field
    bound = np.log(4.)
    delta = bound * np.tanh((_reach(c, f.radii[:, None], f.angles) @ beta) / bound)
    r = _radius(f.radii[:, None], f.radii[-1], delta)
    if np.any(np.diff(r, axis=0) <= 0.):
        return None
    z = np.column_stack([np.interp(x, f.radii, y)
                         for x, y in zip(r.T, f.log10_cm.T, strict=True)])
    moved = project(c.name, c.owner, replace(f, log10_cm=z), c.observations,
                    allow_short=c.name != "Survey")
    return moved.segmented() if moved else None


def _risk(model, terms, reserves):
    """Measure excess above finite budgets, with one contribution per location."""
    rows = [args for args in terms if args[-1] is not None]
    if not rows:
        return lambda trial: 0.
    (d, _, weight, _, labels), = rows
    use = ~d.reported_minimum & (~d.lower_censored | d.interval)
    if not use.any():
        return lambda trial: 0.
    ceiling = _ceiling(np.asarray(labels)[use], reserves, len(model.components))
    hi = np.where(d.interval, d.interval_log_upper, d.log_value)[use]
    w = weight[use] / np.hypot(LOG2, d.log_sd[use])**2
    xy = d.xy[use]

    def risk(z):
        positive = np.maximum(ceiling(z)[0] - hi, 0.)
        return w @ (positive * positive)

    initial = risk(model.log_components(xy))

    def correction(trial):
        # Project along the common log amplitude only. This preserves shares
        # at every point. A reserved package never gives back unused room.
        z = trial.log_components(xy)
        if risk(z) <= initial + 1.e-12:
            return 0.
        lo, high = -LOG2, 0.
        if risk(z + lo) > initial + 1.e-12:
            return None
        for _ in range(28):
            mid = .5 * (lo + high)
            if risk(z + mid) <= initial + 1.e-12:
                lo = mid
            else:
                high = mid
        return lo
    return correction


def refine(model, table, sections, *, pressure=1., beds=None):
    """Penalized conditional update with exact re-screening and a shape veto."""
    if not np.isfinite(pressure) or pressure < 0.:
        raise ValueError("Use a finite nonnegative budget weight")
    if table is None or sections is None:
        raise ValueError("Supply the phase register and reduced sections for a joint fit")
    if not all(c.terminal.get("segmented") for c in model.components):
        raise ValueError("Budget fitting requires segmented SPS templates")
    reserves = _reserves(table, model.owners)
    terms = []
    extra = None
    carrier = ()
    if beds is not None:
        from .templates import EXCESS
        carrier = (model.owners.index(EXCESS),) if EXCESS in model.owners else ()
        for section, low in beds.floors().items():
            reserves[section].append((carrier, low))
        extra = beds.extra(model.owners)
    blocks = list(fit._blocks(table, sections, model.components, extra=extra))
    correction = _risk(model, blocks, reserves)
    for args in blocks:
        xy = args[0].xy
        jac = np.stack([_design(c, xy) for c in model.components], axis=1)
        term = _block(*args, model.owners, reserves, pressure)
        terms.append((xy, model.log_components(xy), jac, term))
    mass = np.log(list(model.volumes.values()))
    # First-order homothetic area response at the pivot. The trial uses
    # the rebuilt volumes, including changes of terminal support and slope.
    slope = np.zeros((len(mass), 8))
    slope[:, 0] = .25
    slope[:, 1] = -.55 * np.sqrt(10. / 32.)
    for i, c in enumerate(model.components):
        slope[i, 1] *= 0. if c.observations.reported_minimum.all() else _reliability(c)

    def objective(v, candidate=None):
        step = v.reshape(-1, 8)
        cost, grad = .5 * (v @ v), step.copy()
        for xy, z, jac, term in terms:
            mu = (z + np.einsum('ijk,jk->ij', jac, step) if candidate is None
                  else candidate.log_components(xy))
            loss, score = term(mu)
            cost += loss
            grad += np.einsum('ijk,ij->jk', jac, score)
        if model.prior_km3:
            logs = mass + np.sum(step * slope, axis=1) if candidate is None else np.log(list(candidate.volumes.values()))
            extra, score = fit.penalty(logs, np.zeros(len(mass)), model.prior_km3, model.factor)
            cost += extra
            grad += score[:, None] * slope
        return cost, grad.ravel()

    # Sparse detections inside a shared remainder constrain that field alone.
    # A pre-existing measured phase cannot donate thickness to an omitted bed.
    limits = [(-3., 3.) if not carrier or i in carrier else (0., 0.)
              for i in range(len(mass)) for _ in range(8)]
    start = np.zeros(8 * len(mass))
    result = minimize(objective, start, method="L-BFGS-B", jac=True,
                      bounds=limits, options={"maxls": 50})
    if not result.success or not np.isfinite(result.fun):
        raise ArithmeticError(result.message)
    initial = objective(start)[0]
    status = "retained"
    # Backtrack the affected field, so an unstable component cannot
    # shut down the update for every other bed at an intact section.

    limit = np.log(1.5)

    @lru_cache(None)
    def proposal(i, scale):
        row = scale * result.x.reshape(-1, 8)[i]
        c = model.components[i]
        part = _move(c, row[1:])
        if part is None:
            return None
        # Project onto the component volume box at its actual (re-screened)
        # slope. Never spend more than one prior SD reversing an amount.
        offset = model.offsets[i] + .25*row[0]
        change = np.log(part.volume(offset)) - mass[i]
        adjustment = np.clip(change, -limit, limit) - change
        if abs(adjustment) > .25 or abs(.25*row[0] + adjustment) > .75:
            return None
        if not _safe(c.grid(model.offsets[i]), part.grid(offset+adjustment), c.observations):
            return None
        return part, adjustment

    for scale, geometry in ((1., True), (.5, True), (.25, True), (1., False), (.5, False)):
        v = scale * result.x
        step = v.reshape(-1, 8)
        if not geometry:
            step[:, 1:] = 0.
        parts = list(model.components)
        if geometry:
            for i in carrier or range(len(parts)):
                for local in (scale, scale/2., scale/4.):
                    candidate = proposal(i, local)
                    if candidate is not None:
                        parts[i], adjust = candidate
                        step[i] *= local/scale
                        step[i, 0] += adjust/.25
                        break
                else:
                    step[i] = 0.
        parts = tuple(parts)
        trial = replace(model, components=parts, offsets=model.offsets + .25 * step[:, 0])
        shift = correction(trial)
        if shift is None or (carrier and shift):
            status = "budget veto"
            continue
        step[:, 0] += shift / .25
        trial = replace(trial, offsets=trial.offsets + shift)
        log_change = np.log(list(trial.volumes.values())) - mass
        if np.any(np.abs(log_change) > limit + 1.e-12):
            status = "volume veto"
            continue
        gain = initial - objective(v, trial)[0]
        if not np.isfinite(gain):
            raise ArithmeticError("Invalid projected budget objective")
        if gain <= 1.e-7:
            status = "no gain"
            continue
        pairs = zip(model.components, model.offsets, parts, trial.offsets, strict=True)
        if (geometry and not shift) or all(_safe(a.grid(u), b.grid(w), b.observations) for a, u, b, w in pairs):
            status = "geometry" if any(a is not b for a, b in zip(model.components, parts, strict=True)) else "amount"
            return trial, dict(scale=scale, gain=float(gain), status=status, shift=shift)
        status = "shape veto"
    return model, dict(scale=0., gain=0., status=status, shift=0.)


def survey(component):
    """The segmented field inherits the full censored geometric fit."""
    if not component.terminal.get("segmented"):
        raise ValueError("Expected a segmented single field")
    model = fit.Joint((component,), np.zeros(1), None, 0, (), "")
    return model, dict(status="field", gain=0.)


def reconstruct(table, *, resolution=(289, 480), split=None, exclude=(), confirmed=(), known_beds=True,
                named_directional=True, minimum_seeds="off"):
    """Fit both section products from one training register.

    Return the reduction, single field, pre-update joint fit, final joint fit
    and decisions. A missing supported field stays absent in held-out folds.
    Each named package uses its own directional evidence by default. Set
    named_directional=False to replay the earlier joint method, retaining
    directional support for the single-field reference in both editions.

    Minimum seeds are off for publication. Research modes "direct" and
    "anchored" initialize the ordinary joint optimization. "conditional"
    can add a missing excess only after the original sparse-bed accounting.
    "regularized" can also replace one sparse pool with a common remainder.
    "mixed" initializes excess with lower bounds during joint assembly,
    including when bounded residuals already identify a field. "adaptive"
    tests this shrinkage only if the all-seed contours trigger review.
    """
    post_fit = minimum_seeds in {"conditional", "regularized"}
    if not post_fit and minimum_seeds not in {"off", "direct", "anchored", "mixed", "adaptive"}:
        raise ValueError("Unknown minimum seed policy")
    if post_fit and not known_beds:
        raise ValueError("Conditional excess needs sparse-bed accounting")
    prepared = fit.prepare(table, resolution=resolution, split=split, exclude=exclude,
                           named_directional=named_directional)
    sections, mesh, reference, named, _ = prepared
    single = base = joint = None
    decisions = {}
    if reference is not None:
        single, decisions["single"] = survey(reference.segmented())
    if named:
        _, base = fit.assemble(table, *prepared,
                               published_km3=single.volume_km3 if single else None,
                               minimum_seeds="off" if post_fit else minimum_seeds)
        joint, decisions["joint"] = refine(base, table, sections)
        if base.sharing is not None:
            decisions["joint"]["shape_sharing"] = base.sharing
        if known_beds:
            from . import known
            joint, beds, status = known.complete(table, sections, base, joint,
                                                exclude=exclude, confirmed=confirmed)
        if minimum_seeds in {"mixed", "adaptive"} and (base.sharing or {}).get("directional_prior"):
            from .minimum import limit_sparse_volume
            joint = limit_sparse_volume(joint)
        if known_beds:
            if post_fit:
                from . import minimum
                update = minimum.conditional if minimum_seeds == "conditional" else minimum.regularized
                joint, result = update(table, sections, mesh, joint, beds)
                decisions["joint"]["minimum_seeds"] = result
                if result in {"added", "replaced pool"}:
                    status = f"{minimum_seeds} excess from positive lower bounds"
                    decisions["joint"]["shape_sharing"] = joint.sharing
            decisions["joint"]["sparse"] = known.description(joint, beds, status, table)
    result = sections, single, base, joint, decisions
    if minimum_seeds != "adaptive":
        return result

    from .minimum import select_shape

    def retry():
        return reconstruct(table, resolution=resolution, split=split, exclude=exclude,
                           confirmed=confirmed, known_beds=known_beds,
                           named_directional=named_directional, minimum_seeds="mixed")

    return select_shape(result, retry)
