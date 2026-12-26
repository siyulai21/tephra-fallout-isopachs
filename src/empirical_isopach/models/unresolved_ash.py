"""Conditional scenarios for unassigned fallout. None identifies a process."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import logsumexp

from ..core.observations import Observations
from ..visualization.deposit_field import PolarField
from ..visualization.deposit_integrals import within_cells
from . import footprints, phase_flanks, phase_transport
from .fractions import _coordinates


@dataclass(frozen=True)
class Continuation:
    """Attenuate only the extrapolated part of a free excess fit."""
    radius_km: float
    exterior_fraction: float

    @property
    def strength(self):
        return 2.*np.clip(4.*self.exterior_fraction-1., 0., 1.)

    def loss(self, radius):
        # C2 join. At full strength the asymptotic slope cancels the r²
        # area factor per log radius without imposing an outer cutoff.
        u = np.log(np.maximum(1., radius/self.radius_km))
        return self.strength*np.maximum(0., u-.1*np.arctan(10.*u))


def _outside(field, radius):
    """Split a log-bilinear field at the exact equal-area chart radius."""
    r, z = field.radii, field.log10_cm
    if radius >= r[-1]:
        return 0.
    if radius <= r[0]:
        return within_cells(field)[0]
    j = np.searchsorted(r, radius, side="right")
    alpha = (radius-r[j-1])/(r[j]-r[j-1])
    edge = (1.-alpha)*z[j-1]+alpha*z[j]
    return within_cells(PolarField(np.r_[radius, r[j:]], np.vstack([edge, z[j:]]), field.axis))[0]


@dataclass(frozen=True)
class Scenario:
    shape: footprints.Shape
    grid: PolarField
    fitted_km3: float
    log_scale: float
    continuation: Continuation | None = None

    def log_cm(self, xy):
        values = self.shape.log_cm(xy) + self.log_scale
        if self.continuation is not None:
            values -= self.continuation.loss(self.shape.earth.rho(xy))
        return values

    def continued(self, data, background):
        if self.continuation is not None:
            raise ValueError("Continuation already applied")
        # Protect every positive lower endpoint including partial minima.
        # Upper limits and complete mapped-only logs cannot extend support.
        positive = (~data.censored | data.interval) & (data.log_value > background)
        radius = self.shape.earth.rho(data.xy[positive]).max(initial=0.)
        if radius <= 0.:
            return self
        fraction = _outside(self.grid, radius)/self.fitted_km3
        tail = Continuation(radius, fraction)
        cost = tail.loss(self.grid.radii[:, None])
        field = replace(self.grid, log10_cm=self.grid.log10_cm - cost/np.log(10.))
        return replace(self, continuation=tail, grid=field, fitted_km3=within_cells(field)[0])


@dataclass(frozen=True)
class Conditional:
    data: Observations
    background: np.ndarray
    guard: phase_flanks.Guard | None
    target: float | None = None
    nodes: np.ndarray | None = None
    log_area: np.ndarray | None = None

    def constrain(self, earth, remaining):
        """Log-radius midpoint quadrature during optimization, in physical km."""
        r = np.r_[0., np.geomspace(.001, earth.rho_max, 121)]
        theta = np.arange(96)*np.pi/48.
        unit = np.column_stack((np.sin(theta), np.cos(theta)))
        nodes = (.5*(r[1:]+r[:-1])[:, None, None]*unit).reshape(-1, 2)
        area = np.repeat(np.diff(r*r)*np.pi*1.e-5/len(theta), len(theta))
        return replace(self, target=remaining, nodes=nodes, log_area=np.log(area))

    def response(self, x, params, threshold):
        def evaluate(points):
            raw, jac = footprints.profile(points, params, derivative=True, guard=self.guard)
            values, derivative = footprints.taper(raw, threshold)
            return values, derivative[:, None]*jac

        values, jac = evaluate(x)
        if self.target is not None:
            # Refit geometry with its own normalizer. An amplitude change
            # after a free fit alone cannot respond to a volume conflict.
            field, grad = evaluate(self.nodes)
            mass = field + self.log_area
            volume = logsumexp(mass)
            values += np.log(self.target)-volume
            jac -= np.exp(mass-volume) @ grad
        return values, jac


def _constraints(table, sections, model):
    # Only unresolved records, ALL or unmapped beds can supply positive
    # evidence. A complete log of mapped units alone can still cap the sum.
    eligible = set()
    for row in table.readings:
        if (row.attribution != "certain" or "ALL" in row.phases.split("|")
                or set(row.phases.split("+")) - set(model.owners)):
            eligible.add(row.section)
    complete = np.array([status == "complete" for status in sections.completeness])
    mixed = np.array([s in eligible for s in sections.ids])
    use = mixed | (complete & ~sections.data.reported_minimum)
    data = sections.data.subset(use)
    caps = ~mixed[use]
    data.log_value[caps & data.interval] = data.interval_log_upper[caps & data.interval]
    data.interval_log_upper[caps] = np.nan
    data.censored[caps] = True
    data.lower_censored[caps] = False
    return data.canonical()


def _support(data, background):
    """Only bounded, complete positive differences can establish a corridor."""
    keep = ((~data.censored | data.interval) & ~data.reported_minimum
            & (data.log_value > background))
    support = data.subset(keep)
    # These are initialization and spatial weights only. Never log a
    # clipped zero or recode a negative discrepancy as a non-detection.
    for endpoint in (support.log_value, support.interval_log_upper):
        m = np.isfinite(endpoint)
        endpoint[m] += np.log(-np.expm1(background[keep][m]-endpoint[m]))
    return support


def fit(table, sections, model, grid, *, flanks=False, transport=False, continuation=False):
    """Condition on frozen mapped phases. Abstain on missing support or budget."""
    if continuation and not transport:
        raise ValueError("Excess continuation requires phase transport")
    if transport and not flanks:
        raise ValueError("Phase transport requires phase flanks")
    if not model.open_budget:
        raise ValueError("Use an open phase budget for the unresolved ash scenario")
    if not model.shapes:
        return {}, dict(reason="No mapped subtotal")
    remaining = model.balance(grid)["difference_km3"]
    if remaining is None:
        raise ValueError("Closure needs a volume reference")
    data = _constraints(table, sections, model)
    background = logsumexp(model.logs(data.xy), axis=1)
    support = _support(data, background)
    info = dict(remaining_km3=remaining, scored_sections=len(data.xy),
                positive_positions=len(np.unique(support.xy, axis=0)),
                support_row_ids=support.row_ids.tolist())
    if remaining <= 0.:
        return {}, dict(**info, reason="No positive volume remainder")
    if not footprints.supported(support):
        return {}, dict(**info, reason="Too few spatially distinct bounded positive excesses")
    earth = model.shapes[0].earth
    guard = phase_flanks.learn(support, earth) if flanks else None
    free = Conditional(data, background, guard)
    info["bands"] = guard.regional.summary() if guard else []
    xy = _coordinates(grid, grid.radii[:, None], grid.angles)
    scenarios = {}
    for key, objective in (("excess", free), ("closure", free.constrain(earth, remaining))):
        shape, = footprints.infer(support, earth, conditional=objective)
        shape = replace(shape, guard=guard)
        if transport:
            shape = phase_transport.fit(shape, support, conditional=objective)
        values = shape.log_cm(xy).reshape(grid.log10_cm.shape)
        field = PolarField(grid.radii, values / np.log(10.), grid.axis)
        raw = within_cells(field)[0]
        if not np.isfinite(raw) or raw <= 0.:
            raise ArithmeticError("Unresolved field has no finite positive volume")
        scale = 0.
        if objective.target is not None:
            # Reconcile the normalization on the actual review mesh.
            scale = np.log(remaining/raw)
            field = replace(field, log10_cm=field.log10_cm + scale/np.log(10.))
        volume = within_cells(field)[0]
        scenarios[key] = Scenario(shape, field, volume, scale)
        info[key] = dict(fitted_km3=volume, difference_after_fit_km3=remaining-volume,
                         shape=shape.params.tolist(), log_scale=scale, taper_cm=np.exp(shape.taper_log_cm))
        if transport:
            info[key]["transport"] = shape.transport.summary() if shape.transport else None
    if continuation:
        scenarios["continued"] = scenarios["excess"].continued(data, background)
        scenario = scenarios["continued"]
        tail = scenario.continuation
        info["continued"] = dict(source="excess", fitted_km3=scenario.fitted_km3,
                                 difference_after_fit_km3=remaining-scenario.fitted_km3,
                                 positive_radius_km=tail.radius_km if tail else None,
                                 free_exterior_fraction=tail.exterior_fraction if tail else None,
                                 strength=tail.strength if tail else 0.)
        radius = earth.rho(sections.data.xy).max()
        info["section_radius_km"] = radius
        for key, scenario in scenarios.items():
            info[key]["beyond_sections_km3"] = _outside(scenario.grid, radius)
    return scenarios, info
