"""Compare the exact sum and its contouring grid. No extra tail on the sum."""

import numpy as np

from ..models import review
from ..models.joint_review import levels, sum_grid
from ..visualization.deposit_integrals import within_cells
from .templates import EXCESS


def maps(result, sections):
    """Yield the native control, fitted map and conditioning sites at each scale."""
    if result.reference:
        single = result.reference
        yield "Survey", single.field, single.grid(), sections.data
    if EXCESS in result.owners:
        yield "Subtotal", None, result.total_grid(named_only=True), sections.data
    yield "Joint", None, result.total_grid(), sections.data
    grids = result.grids()
    for c in result.components:
        yield c.name, c.field, grids[c.name], c.observations
    for owner in dict.fromkeys(result.owners):
        group = [c for c in result.components if c.owner == owner]
        if len(group) > 1:
            yield owner, None, sum_grid([grids[c.name] for c in group]), sections.data


def contours(grid):
    """Use the repository's shape tests. Excess sites provide context only."""
    for cm in levels(grid):
        if cm <= 10.**grid.log10_cm.max():
            yield cm


def inspect(grid, data):
    rows = review.support(grid, data, {}, list(contours(grid)))
    for row in rows["contours"]:
        footprint, loops = row["footprint"], row["loop_metrics"]
        result = dict(cm=row["level_cm"], loops=None if loops is None else len(loops),
                      radius_km=row["longest_radius_km"], bearing_deg=row["bearing_deg"],
                      vent=footprint.get("vent_inside"), empty=footprint.get("empty_sector_fraction"),
                      beyond=footprint.get("beyond_survey_fraction"),
                      peak_km=rows["grid_peak"]["radius_km"], screen=rows["geological_screen"]["disposition"])
        for size in ("1pct", "2pct", "5pct"):
            for flag in ("inward_20", "outward_90"):
                result[flag + "_" + size] = (sum(loop["by_scale"][size][flag] for loop in loops)
                                              if loops is not None else None)
        yield result


def check(result):
    """Comparison only. Grid interpolation and pointwise addition need not commute."""
    grids = result.grids()
    total = result.total_grid()
    components = np.array([within_cells(g)[0] for g in grids.values()])
    target = np.array(list(result.volumes.values()))
    return dict(grid_km3=within_cells(total)[0], mapped_km3=components.sum(),
                largest_relative_grid_error=np.max(abs(components / target - 1.)))


def quadrature(component, offset=0., order=4):
    """Integrate transformed native interpolants, independent of the tail primitive."""
    from scipy.special import roots_legendre

    nodes, weights = roots_legendre(order)
    rule = tuple(zip(.5 + .5 * nodes, .5 * weights, strict=True))
    radii = component.field.radii
    dr = np.diff(radii)[:, None]
    z = component.field.log10_cm * np.log(10.)
    dz = np.roll(z, -1, axis=1) - z
    integral = 0.
    for angle, wa in rule:
        column = z + angle * dz
        change = np.diff(column, axis=0)
        for fraction, wr in rule:
            r = radii[:-1, None] + fraction * dr
            logs = component.project(column[:-1] + fraction * change)
            integral += wa * wr * np.sum(r * dr * np.exp(logs + offset))
    return float(integral * (2.e-5 * np.pi / z.shape[1]))
