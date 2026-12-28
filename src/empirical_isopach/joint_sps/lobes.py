"""Experimental multi-lobe alternatives to one unassigned SPS field.

Use compare() on training sections only. A spatial lobe is not a phase ID.
The published reconstruction and its named components remain unchanged.
"""
from dataclasses import dataclass, replace
from itertools import combinations

import numpy as np
from scipy.optimize import minimize

from ..models.footprints import LOG2
from ..visualization.contour_limits import inner_contour, near_levels, outer_contour
from . import evidence, fit
from .templates import EXCESS, Mesh, excess_support, supported


@dataclass(frozen=True)
class Trial:
    count: int
    reason: str
    model: fit.Joint | None = None
    gain: float | None = None
    penalty: float | None = None
    overrun_change: float | None = None


def _bisect(unit):
    """Two spherical means initialized by the largest angular variance."""
    x = unit - unit.mean(axis=0)
    _, vec = np.linalg.eigh(x.T @ x)
    labels = x @ vec[:, -1] > 0.
    for _ in range(50):
        if labels.all() or not labels.any():
            return None
        axes = np.array([unit[labels == k].mean(axis=0) for k in (0, 1)])
        length = np.linalg.norm(axes, axis=1)
        if length.min() < 1.e-8:
            return None
        directions = axes / length[:, None]
        new = (unit @ (directions[1] - directions[0])) > 0.
        if np.array_equal(labels, new):
            return labels
        labels = new
    return None


def _groups(data, axis, count):
    """One bearing vote per location. Require radial overlap for every pair."""
    xy, back = np.unique(data.xy, axis=0, return_inverse=True)
    back = back.ravel()
    chart = xy * [1. / axis, axis]
    r = np.linalg.norm(chart, axis=1)
    use = np.flatnonzero(r > 0.)
    if len(use) < count * 8:
        return (), "few positions"
    unit = np.divide(chart, r[:, None], out=np.zeros_like(chart), where=r[:, None] > 0.)
    groups = [use]
    while len(groups) < count:
        possible = [ix for ix in groups if len(ix) >= 16]
        if not possible:
            return (), "small sector"
        parent = max(possible, key=lambda ix: len(ix) - np.linalg.norm(unit[ix].sum(axis=0)))
        side = _bisect(unit[parent])
        if side is None:
            return (), "indistinct bearings"
        groups = [g for g in groups if g is not parent] + [parent[side], parent[~side]]
    dirs = np.array([unit[ix].mean(axis=0) for ix in groups])
    lengths = np.linalg.norm(dirs, axis=1)
    if lengths.min() < 1.e-8:
        return (), "indistinct bearings"
    dirs /= lengths[:, None]
    for i, j in combinations(range(count), 2):
        if dirs[i] @ dirs[j] > .5 + 1.e-10:
            return (), "less than 60 degrees"
        u, v = r[groups[i]], r[groups[j]]
        if min(np.sum((z >= other.min()) & (z <= other.max()))
               for z, other in ((u, v), (v, u))) < 2:
            return (), "different distance bands"
    order = np.argsort(np.arctan2(*dirs.T) % (2*np.pi))
    parts = [data.subset(np.isin(back, groups[i])).canonical() for i in order]
    if not all(supported(d) for d in parts):
        return (), "sparse sector"
    return parts, ""


def _section_term(table, sections, model):
    # Direct named-bed terms cancel exactly when the named fields are fixed.
    rows, = [args for args in fit._blocks(table, sections, model.components)
             if args[-1] is not None]
    d, _, w, _, ids = rows
    reserves = evidence._reserves(table, model.owners)
    cost = evidence._block(*rows, model.owners, reserves, 1.)
    budget = evidence._ceiling(ids, reserves, len(model.owners))
    hi = np.where(d.interval, d.interval_log_upper, d.log_value)
    hi = np.where(d.reported_minimum, np.inf, hi)
    scale = np.hypot(LOG2, d.log_sd)
    z = model.log_components(d.xy)
    volumes = np.log(list(model.volumes.values()))

    def evaluate(a):
        loss, grad = cost(z + a)
        if model.prior_km3:
            extra, slope = fit.penalty(volumes, a, model.prior_km3, model.factor)
            return loss + extra, grad.sum(axis=0) + slope
        return loss, grad.sum(axis=0)

    def overrun(a):
        return float(w @ np.maximum((budget(z + a)[0] - hi) / scale, 0.)**2)

    return evaluate, overrun


def _calibrate(table, sections, model, n):
    """Only fit the n new amplitudes. No synthetic component targets."""
    cost, risk = _section_term(table, sections, model)
    delta = np.zeros(len(model.components))

    def objective(x):
        delta[-n:] = x
        value, grad = cost(delta)
        return value + .5 * (x @ x) / LOG2**2, grad[-n:] + x / LOG2**2

    opt = minimize(objective, np.zeros(n), jac=True, method="L-BFGS-B",
                   bounds=[(-3 * LOG2, 3 * LOG2)] * n)
    if not opt.success or not np.isfinite(opt.fun):
        raise ArithmeticError(opt.message)
    delta[-n:] = opt.x
    return replace(model, offsets=model.offsets + delta), opt.fun, risk(delta)


def _clean(c, offset):
    g = c.grid(offset)
    outer = outer_contour(g, c.observations)
    inner = inner_contour(g, c.observations, outer)
    levels = near_levels(g, outer["level_cm"], inner["level_cm"])
    if not len(levels):
        return False
    probes = [x for x in (.1, .25, .5) if np.log10(x) < g.log10_cm.max()]
    for f in evidence._flags(g, sorted(set(levels).union(probes))):
        if f is None or f.reshape(3, 3)[1].any():
            return False
    return True


def _dominates(model, n):
    for i, c in enumerate(model.components[-n:]):
        xy = np.unique(c.observations.xy, axis=0)
        z = model.log_components(xy)[:, -n:]
        if np.sum(z[:, i] > np.max(np.delete(z, i, axis=1), axis=1)) < 4:
            return False
    return True


def _outside(model):
    if not model.prior_km3:
        return 0.
    return max(0., abs(np.log(model.volume_km3 / model.prior_km3)) - np.log(model.factor))


def _trial(table, sections, control, mesh, n):
    parts, reason = _groups(control.components[-1].observations, mesh.axis, n)
    if reason:
        return Trial(n, reason)
    branches = []
    for j, d in enumerate(parts, 1):
        component = mesh.one(f"{EXCESS} {j}", d)
        if component is None:
            return Trial(n, "unresolved anchor")
        branches.append(replace(component.segmented(), owner=EXCESS))
    return _assess(table, sections, control, branches, np.zeros(n))


def _assess(table, sections, control, branches, start):
    n = len(branches)
    cost, over = _section_term(table, sections, control)
    zero = np.zeros(len(control.components))
    baseline, risk = cost(zero)[0], over(zero)
    complete = np.asarray(sections.completeness) == "complete"
    locations = len(np.unique(sections.data.xy[complete], axis=0))
    candidate = replace(control, components=control.components[:-1] + tuple(branches),
                        offsets=np.r_[control.offsets[:-1], start], reach=None)
    candidate, loss, overrun = _calibrate(table, sections, candidate, n)
    gain = baseline - loss
    penalty = 2. * (n - 1) * np.log(locations)
    failures = []
    if not _dominates(candidate, n):
        failures.append("weak local support")
    if not all(_clean(c, a) for c, a in zip(branches, candidate.offsets[-n:], strict=True)):
        failures.append("contour screen")
    if _outside(candidate) > _outside(control) + 1.e-10:
        failures.append("volume range")
    if overrun > risk + 1.e-10:
        failures.append("section ceilings")
    if gain <= penalty:
        failures.append("limited gain")
    return Trial(n, ", ".join(failures), candidate, float(gain), float(penalty), overrun - risk)


def compare(table, sections, control):
    """Return the training-selected model and all trial decisions, including refusals.

    Supply matching outputs from evidence.reconstruct on this exact training
    table. In validation repeat that reconstruction and selection in every fold.
    """
    mesh = _mesh(table, control)
    if mesh is None:
        return control, (Trial(0, "no excess map"),)
    trials = tuple(_trial(table, sections, control, mesh, n) for n in (2, 3))
    accepted = [t for t in trials if not t.reason]
    if not accepted:
        return control, trials
    return max(accepted, key=lambda t: t.gain - t.penalty).model, trials


def _mesh(table, control):
    if control is None or EXCESS not in control.owners:
        return None
    if (control.owners.count(EXCESS) != 1 or control.owners[-1] != EXCESS or
            not all(c.terminal.get("segmented") for c in control.components)):
        raise ValueError("Expected one segmented unassigned component last")
    grid = control.components[-1].field
    mesh = Mesh(table.data, table.vent[1], grid.log10_cm.shape)
    if not np.array_equal(grid.radii, mesh.r) or grid.axis != mesh.axis:
        raise ValueError("Control and training mesh differ")
    return mesh


def overlap(table, sections, control):
    """Exploratory alternative. Keep the dominant geometry and allow overlap.

    Positive complete-section discrepancies above the fitted joint total
    initialize a second shape. Re-estimate both amounts on original events.
    """
    mesh = _mesh(table, control)
    if mesh is None:
        return Trial(0, "no excess map")
    d = excess_support(table, sections, control.components, control.offsets)
    if not supported(d):
        return Trial(2, "sparse remainder")
    second = mesh.one("Unassigned 2", d)
    if second is None:
        return Trial(2, "unresolved anchor")
    branches = (replace(control.components[-1], name="Unassigned 1"),
                replace(second.segmented(), owner=EXCESS))
    return _assess(table, sections, control, branches, [control.offsets[-1], 0.])
