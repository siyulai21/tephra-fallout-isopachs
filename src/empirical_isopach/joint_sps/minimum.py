"""Experimental conditional excess when positive floors complete the support."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from . import evidence, fit, known, templates
from .templates import EXCESS


def _amount(table, sections, model, beds, addition, budget):
    """Compare the original section and bed events at fixed named predictions."""
    owners = model.owners + (EXCESS,)
    reserves = evidence._reserves(table, owners)
    for section, lo in beds.floors().items():
        reserves[section].append(((len(owners) - 1,), lo))
    terms = []
    for args in fit._blocks(table, sections, model.components + (addition,), extra=beds.extra(owners)):
        xy = args[0].xy
        terms.append((evidence._block(*args, owners, reserves, 1.),
                      model.log_components(xy), addition.logs(xy)))

    def cost(offset):
        return sum(term(np.column_stack((named, extra + offset)))[0] for term, named, extra in terms)

    # Absence to within floating point precision of the available volume.
    # Evaluate the endpoints as well as the interior optimum.
    cap = np.log(budget / addition.volume())
    low = cap - 36.
    result = minimize_scalar(cost, method="bounded", bounds=(low, cap))
    if not result.success:
        return None
    loss, offset = min((result.fun, result.x), (cost(cap), cap))
    return offset if loss < cost(low) - 1.e-8 else None


def conditional(table, sections, mesh, model, beds):
    """Retain the published solution unless a missing carrier has spatial support.

    The segmented whole-section estimate is an assumed budget in this
    sensitivity. A named field, existing excess or pool is never refitted.
    """
    if EXCESS in model.owners or known.POOL in model.owners:
        return model, "existing carrier"
    if model.prior_km3 is None or model.prior_km3 <= model.volume_km3:
        return model, "no positive budget"
    data, weight, bounded = templates.excess_evidence(
        table, sections, model.components, model.offsets, minimum_seeds="anchored")
    if not data.reported_minimum.any() or not templates.supported(data):
        return model, "insufficient positive support"
    candidate = mesh.one(EXCESS, data, templates.subtotals(table, sections))
    if candidate is None:
        return model, "no resolved join"
    candidate, applied = templates.share_shape(candidate, model.reference, weight)
    candidate = candidate.segmented()
    # A newly identified carrier needs independent thin-side and perimeter
    # support. Sparse rank brackets alone can point into an unsampled sector.
    if candidate.terminal["screen"] not in {"quarter-perimeter", "limited-perimeter", "extended-perimeter"}:
        return model, "no perimeter support"
    offset = _amount(table, sections, model, beds, candidate, model.prior_km3 - model.volume_km3)
    if offset is None:
        return model, "no training gain"
    sharing = dict(applied=applied, bounded_sections=bounded, residual_fraction=weight)
    return replace(model, components=model.components + (candidate,), offsets=np.r_[model.offsets, offset],
                   positives=len(np.unique(data.xy, axis=0)), reason="", sharing=sharing, reach=None), "added"
