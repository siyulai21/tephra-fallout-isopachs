"""Experimental Steered Phase Shapes with independent thickness–area continuations."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from ..core.earth import EarthDomain
from ..core.observations import Observations
from ..core.phases import design
from ..core.sections import reduce_sections
from ..thickness_area import continuation
from ..visualization.deposit_field import PolarField, polar_nodes
from . import footprints, phase_budget, phase_flanks, phase_transport, unresolved_ash
from .fractions import _coordinates


@dataclass(frozen=True)
class Component:
    native: PolarField
    support: Observations
    law: continuation.Continuation | None
    screening: pd.DataFrame

    def apply(self, log_cm):
        return log_cm if self.law is None else self.law.apply(log_cm)

    def grid(self):
        return self.native if self.law is None else self.law.project(self.native)


def _component(field, obs, mode, predict, *, positive_xy=None):
    if mode == "native":
        return Component(field, obs, None, pd.DataFrame())
    protect = None
    if mode in ("protected", "terminal"):
        # The slope screen can end well inside the sampled deposit.
        # Respect both the analytic predictor and its mesh interpolant.
        if positive_xy is None:
            positive_xy = obs.xy[~obs.censored | obs.interval]
        on_grid = field.at_xy(*positive_xy.T) * np.log(10.)
        protect = np.minimum(on_grid, predict(positive_xy)).min()
    elif mode != "screened":
        raise ValueError("Choose native, screened, protected or terminal continuation")
    law, table = continuation.estimate(field, obs, protect=protect, terminal=mode == "terminal")
    return Component(field, obs, law, table)


@dataclass(frozen=True)
class Fit:
    model: phase_budget.Reconstruction
    named: dict[str, Component]
    excess: Component | None = None
    excess_shape: footprints.Shape | None = None
    abstention: str | None = None

    def logs(self, xy):
        """Natural log cm in model.names order, followed by excess when available."""
        values = self.model.logs(xy)
        for j, name in enumerate(self.model.names):
            values[:, j] = self.named[name].apply(values[:, j])
        if self.excess is not None:
            ash = self.excess.apply(self.excess_shape.log_cm(xy))
            values = np.column_stack((values, ash))
        return values

    def total_grid(self):
        """Sum columns in linear cm. The mixture has no imposed thinning law."""
        if not self.named:
            raise ValueError("No mapped components")
        fields = [unit.grid() for unit in self.named.values()]
        if self.excess is not None:
            fields.append(self.excess.grid())
        z = logsumexp([g.log10_cm * np.log(10.) for g in fields], axis=0)
        return replace(fields[0], log10_cm=z / np.log(10.))

    def total_log_cm(self, xy):
        """Mapped sum, possibly incomplete. Never turn an empty fit into zero ash."""
        if not self.named:
            raise ValueError("No mapped components")
        return logsumexp(self.logs(xy), axis=1)


def _mesh(data, latitude, resolution):
    n, m = resolution
    if n < 5 or m < 4 or n % 2 == 0 or m % 2:
        raise ValueError("Use odd radial and even angular counts for the refinement check")
    r, _, axis = polar_nodes(data, latitude, n, m)
    return PolarField(r, np.zeros((n, m)), axis)


def fit_single(data, latitude, *, resolution=(193, 240), mode="protected"):
    """One survey, retaining the supported narrow crest adjustment."""
    grid = _mesh(data, latitude, resolution)
    model = phase_budget.fit_single(data, latitude, None, transport=True, core=True)
    native = model.grids(grid)["deposit"]
    obs = data.canonical()
    return Fit(model, {"deposit": _component(native, obs, mode, lambda xy: model.logs(xy)[:, 0])})


def _support(model, study, j):
    owner = model.owners[j]
    selected = phase_budget.direct(study, study.names.index(owner), True)
    obs = study.table.data.subset(selected).canonical()
    if model.owners.count(owner) > 1:
        # A split is latent. Partition endpoints only for the rank screen.
        # The original measurement still constrains the sum once in the fit.
        share = model.logs(obs.xy)[:, j] - model.observed_logs(obs.xy)[owner]
        obs = replace(obs, log_value=obs.log_value + share,
                      interval_log_upper=obs.interval_log_upper + share)
    return obs


def fit(table, names, *, split_lobes=None, resolution=(193, 240), mode="protected"):
    """Calibrate locally, continue each mapped unit, then infer conditional excess."""
    grid = _mesh(table.data, table.vent[1], resolution)
    names = tuple(names)
    model = phase_budget.fit(table, names, None, split_lobes=split_lobes, flanks=True,
                             open_budget=True, transport=True, core=True)
    return _project(table, names, grid, model, mode)


def _project(table, names, grid, model, mode):
    if mode not in ("native", "screened", "protected", "terminal"):
        raise ValueError("Choose native, screened, protected or terminal continuation")
    if not model.shapes:
        return Fit(model, {}, abstention="No mapped subtotal")
    study = design(table, names, undifferentiated_as_total=False)
    fields = model.grids(grid)
    named = {}
    for j, name in enumerate(model.names):
        obs = _support(model, study, j)
        named[name] = _component(fields[name], obs, mode, lambda xy, j=j: model.logs(xy)[:, j])
    result = Fit(model, named)
    data = unresolved_ash._constraints(table, reduce_sections(table), model)
    background = result.total_log_cm(data.xy)
    support = unresolved_ash._support(data, background)
    if not footprints.supported(support):
        return replace(result, abstention="Too few spatially distinct bounded positive excesses")
    earth = EarthDomain.wgs84(table.vent[1])
    guard = phase_flanks.learn(support, earth)
    objective = unresolved_ash.Conditional(data, background, guard)
    shape, = footprints.infer(support, earth, conditional=objective)
    shape = phase_transport.fit(replace(shape, guard=guard), support, conditional=objective)
    xy = _coordinates(grid, grid.radii[:, None], grid.angles)
    z = shape.log_cm(xy).reshape(grid.log10_cm.shape)
    ash_field = replace(grid, log10_cm=z / np.log(10.))
    # Positive minima may delay the join but cannot establish a corridor.
    positive = (~data.censored | data.interval) & (data.log_value > background)
    ash = _component(ash_field, support, mode, shape.log_cm, positive_xy=data.xy[positive])
    return replace(result, excess=ash, excess_shape=shape)
