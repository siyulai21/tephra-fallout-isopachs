"""Jointly calibrate independently supported shapes against local evidence and a volume."""
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from ..core.earth import EarthDomain
from ..core.phases import design
from ..core.sections import reduce_sections
from ..visualization.deposit_field import PolarField
from ..visualization.deposit_integrals import within_cells
from . import footprints, phase_flanks, phase_transport
from .fractions import _coordinates


@dataclass(frozen=True)
class Reconstruction:
    names: tuple[str, ...]
    owners: tuple[str, ...]
    shapes: tuple[footprints.Shape, ...]
    withheld: tuple[str, ...]
    pivot: np.ndarray
    coefficients: np.ndarray
    reference_km3: float | None
    constraints: dict
    open_budget: bool = False

    def logs(self, xy):
        """No whole-field predictor at this interface, even at new sites."""
        if not self.shapes:
            return np.empty((len(xy), 0))
        raw = np.column_stack([s.log_cm(xy) for s in self.shapes])
        offset, core, tail = self.coefficients.T
        shift, _ = _transform(raw-self.pivot, np.exp(core), np.exp(tail))
        return self.pivot + offset + shift

    def observed_logs(self, xy):
        values = self.logs(xy)
        return {name: logsumexp(values[:, np.array(self.owners) == name], axis=1)
                for name in dict.fromkeys(self.owners)}

    def grids(self, grid):
        if not self.shapes:
            return {}
        earth = self.shapes[0].earth
        if (not np.isclose(grid.axis, earth.axis_scale, rtol=1e-12, atol=0.)
                or not np.isclose(grid.radii[-1], earth.rho_max, rtol=1e-12, atol=0.)
                or grid.radii[0] != 0. or np.any(np.diff(grid.radii) <= 0.)):
            raise ValueError("Use a whole-Earth grid on the training chart")
        xy = _coordinates(grid, grid.radii[:, None], grid.angles)
        return {name: PolarField(grid.radii, z.reshape(grid.log10_cm.shape)/np.log(10.), grid.axis)
                for name, z in zip(self.names, self.logs(xy).T, strict=True)}

    def balance(self, grid):
        volumes = {name: within_cells(g)[0] for name, g in self.grids(grid).items()}
        difference = None if self.reference_km3 is None else self.reference_km3 - sum(volumes.values())
        available = (self.withheld or self.open_budget) and self.shapes and difference is not None and difference >= 0.
        return dict(sequence_km3=self.reference_km3, mapped_km3=volumes, difference_km3=difference,
                    residual_km3=difference if available else None)


def _split(names, split):
    if split is None:
        return None, None, ()
    unit, bearing, cw, ccw = split
    if (unit not in names or cw == ccw or not np.isfinite(float(bearing))
            or any(not v or v.strip() != v or v in names or v in {"ALL", "undifferentiated"}
                   or "+" in v or "|" in v for v in (cw, ccw))):
        raise ValueError("Provide a pooled unit, a finite bisector and two new branch names")
    return unit, float(bearing), (cw, ccw)


def _events(study, sections, owners, *, open_budget=False):
    """Use disjoint local operators once and allow an unlocated positive remainder."""
    indices, operators, used = [], [], set()
    for i, op in enumerate(study.operators):
        row = study.table.readings[i]
        if row.scope == "cumulative_all" or (
                (open_budget or row.section_completeness == "partial") and "ALL" in row.phases.split("|")):
            # Neither a partial stack nor an open subtotal supports ALL here.
            continue
        groups = tuple(tuple(study.names[k] for k in g) for g in op)
        if any(set(g)-set(owners) for g in groups):
            continue   # never discard just one interpretation of a mixture
        indices.append(i)
        operators.append(groups)
        used.add(row.section)
    yield study.table.data.subset(np.array(indices, int)), operators, "package"

    # The section field already includes ALL informative sections. Only unused
    # sections can supply a new local calibration term. A partial log can
    # never put an upper bound on the sequence. If a phase is unmapped it can
    # absorb any deficit. Only an intact upper endpoint can constrain the rest.
    missing = open_budget or set(owners) != set(study.names)
    d = sections.data
    keep = np.array([s not in used for s in sections.ids])
    if missing:
        keep &= ~d.reported_minimum
    obs = d.subset(keep)
    if missing:
        obs.log_value = np.where(obs.interval, obs.interval_log_upper, obs.log_value)
        obs.censored[:] = True
        obs.lower_censored[:] = False
        obs.interval_log_upper[:] = np.nan
    yield obs, [(tuple(dict.fromkeys(owners)),)] * len(obs.xy), "cap" if missing else "section"


def _transform(raw, core, tail):
    """Smooth increasing recalibration. Relax the distal slope below the pivot."""
    far = np.log(2.) - np.logaddexp(0., -raw)
    near = raw - far
    parts = (core*near, tail*far)
    return parts[0] + parts[1], parts


def _term(obs, operators, owners, shapes, pivot, *, whole):
    """Differentiate the mixture score, sharing weight at repeated positions."""
    counts = np.array(list(map(len, operators)))
    index = np.repeat(np.arange(len(counts)), counts)
    first = counts.cumsum()-counts
    alternatives = [g for op in operators for g in op]
    mask = np.array([[0. if u in g else -np.inf for u in owners] for g in alternatives])
    expanded = obs.subset(index)
    raw = np.column_stack([s.log_cm(expanded.xy) for s in shapes])-pivot
    keys = [(tuple(p), tuple(sorted(op))) for p, op in zip(obs.xy, operators, strict=True)]
    repeats = Counter(keys)
    weights = np.array([1./repeats[k] for k in keys])

    def score(offset, core, tail):
        shift, deriv = _transform(raw, core, tail)
        values = mask + pivot + offset + shift
        mu = logsumexp(values, axis=1)
        loss, grad = footprints.event(expanded, mu, robust=1.5 if whole else None)
        if whole:
            # Reduce the leverage of whole deposits on any particular unit.
            loss *= .4
            grad *= .4
        logp = np.logaddexp.reduceat(-loss, first)
        g = grad*weights[index]*np.exp(-loss-logp[index])
        a = np.exp(values-mu[:, None])*g[:, None]
        return weights @ (np.log(counts)-logp), np.column_stack([a.sum(0), *((a*d).sum(0) for d in deriv)])
    return score


def _volume_rule(earth, shapes, pivot):
    """Log-radius quadrature for a soft volume constraint. Report on the full mesh."""
    r = np.geomspace(.001, earth.rho_max, 121)
    r = np.r_[0., r]
    a = np.arange(96)*np.pi/48.
    rays = np.c_[earth.axis_scale*np.sin(a), np.cos(a)/earth.axis_scale]
    xy = (.5*(r[1:]+r[:-1])[:, None, None]*rays).reshape(-1, 2)
    area = np.repeat(np.diff(r*r)*np.pi*1.e-5/len(a), len(a))
    raw = np.column_stack([s.log_cm(xy) for s in shapes])-pivot

    def volume(offset, core, tail):
        shift, deriv = _transform(raw, core, tail)
        amount = area[:, None]*np.exp(pivot + offset + shift)
        total = amount.sum()
        grad = np.column_stack([amount.sum(0), *((amount*d).sum(0) for d in deriv)])
        return np.log(total), grad/total
    return volume


def direct(study, index, open_budget):
    """ALL can stand for a single listed unit only in a closed partition."""
    selected = study.direct(index)
    if open_budget:
        selected &= np.array([row.scope != "cumulative_all" for row in study.table.readings], bool)
    return selected


def _guarded(model, study):
    # Freeze calibration before increasing distance. Otherwise a volume
    # target can undo the contraction and inflate the observed corridor.
    shapes = []
    for j, (owner, shape) in enumerate(zip(model.owners, model.shapes, strict=True)):
        obs = study.table.data.subset(direct(study, study.names.index(owner), model.open_budget)).canonical()
        membership = None
        if shape.pooled:
            logs = model.logs(obs.xy)
            total = logsumexp(logs[:, np.array(model.owners) == owner], axis=1)
            membership = np.exp(logs[:, j]-total)
        guard = phase_flanks.learn(obs, shape.earth, membership)
        shapes.append(replace(shape, guard=guard))
    return replace(model, shapes=tuple(shapes))


def fit(table, names, sequence_km3, *, split_lobes=None, flanks=False, open_budget=False,
        transport=False, core=False):
    """The only input from Regional Reach is a training-only scalar volume."""
    if core and not transport:
        raise ValueError("A narrow phase core requires phase transport")
    if not np.isfinite(sequence_km3) or sequence_km3 <= 0.:
        raise ValueError("Supply a finite positive training volume")
    if transport and not flanks:
        raise ValueError("Phase transport requires phase flanks")
    sections = reduce_sections(table)
    study = design(table, names, undifferentiated_as_total=False)
    earth = EarthDomain.wgs84(table.vent[1])
    unit, bisector, labels = _split(study.names, split_lobes)
    shapes, outputs, owners, sparse, pivot = [], [], [], [], []
    for j, name in enumerate(study.names):
        obs = study.table.data.subset(direct(study, j, open_budget)).canonical()
        if not footprints.supported(obs):
            sparse.append(name)
            continue
        group = footprints.infer(obs, earth, bisector=bisector if unit == name else None)
        for key, shape in zip(labels if unit == name else (name,), group, strict=True):
            outputs.append(key)
            owners.append(name)
            shapes.append(phase_transport.fit(shape, obs, core=core) if transport else shape)
            pivot.append(np.median(obs.log_value[~obs.censored]))
    if not shapes:
        return Reconstruction((), (), (), tuple(sparse), np.empty(0), np.empty((0, 3)),
                              sequence_km3, {}, open_budget)
    pivot = np.array(pivot)
    terms, counts = [], {}
    for obs, ops, kind in _events(study, sections, owners, open_budget=open_budget):
        counts[kind] = len(obs.xy)
        if len(obs.xy):
            terms.append(_term(obs, ops, owners, shapes, pivot, whole=kind == "section"))
    coef = _calibrate(earth, shapes, pivot, terms, sequence_km3, partial=bool(sparse or open_budget))
    model = Reconstruction(tuple(outputs), tuple(owners), tuple(shapes), tuple(sparse), pivot,
                           coef, sequence_km3, counts, open_budget)
    return _guarded(model, study) if flanks else model


def fit_single(data, latitude, sequence_km3=None, *, transport=False, core=False, minimum_support=False):
    """Compare a whole survey as one unit, without assigning it a stratigraphy.

    Supply the accepted fitting observations (reported minima at threshold).
    A supplied volume adds a soft training-only constraint. Without it, calibration
    uses the observed thicknesses and regularization of the fitted thinning slopes.
    Minimum support can include reported minima for a whole survey.
    """
    if core and not transport:
        raise ValueError("A narrow phase core requires phase transport")
    if sequence_km3 is not None and (not np.isfinite(sequence_km3) or sequence_km3 <= 0.):
        raise ValueError("Supply a finite positive training volume")
    if np.any(data.lower_censored & ~data.interval):
        raise ValueError("Use fitting observations with lower limits at the reported minimum")
    obs = data.canonical()
    earth = EarthDomain.wgs84(latitude)
    shape, = footprints.infer(obs, earth, minimum_support=minimum_support)
    if transport:
        shape = phase_transport.fit(shape, obs, core=core)
    names = ("deposit",)
    pivot = np.array([np.median(obs.log_value[~obs.censored])])
    term = _term(obs, [(names,)]*len(obs.xy), names, [shape], pivot, whole=False)
    coef = _calibrate(earth, [shape], pivot, [term], sequence_km3, partial=False)
    shape = replace(shape, guard=phase_flanks.learn(obs, earth))
    return Reconstruction(names, names, (shape,), (), pivot, coef, sequence_km3,
                          dict(package=len(obs.xy), section=0))


def _calibrate(earth, shapes, pivot, terms, sequence_km3, *, partial):
    volume = _volume_rule(earth, shapes, pivot) if sequence_km3 is not None else None
    sigma = np.array([.35, .18, .23])

    def objective(v):
        coef = v.reshape(-1, 3)
        offset, b, c = coef.T
        core, tail = np.exp(b), np.exp(c)
        loss, grad = .5*np.sum((coef/sigma)**2), coef/sigma**2
        for term in terms:
            f, g = term(offset, core, tail)
            loss += f
            grad += g
        if volume is not None:
            log_v, slope = volume(offset, core, tail)
            excess = log_v - np.log(sequence_km3)
            if not partial or excess > 0.:
                loss += .5*(excess/.06)**2
                grad += slope*(excess/.06**2)
        return loss, grad.ravel()

    result = minimize(objective, np.zeros(3*len(shapes)), jac=True, method="L-BFGS-B",
                      bounds=[(-1., 1.), (-.35, .35), (-.45, .5)]*len(shapes),
                      options={"ftol": 1.e-11, "maxiter": 500})
    if not result.success or not np.isfinite(result.fun):
        raise ArithmeticError("Joint calibration failed")
    return result.x.reshape(-1, 3)
