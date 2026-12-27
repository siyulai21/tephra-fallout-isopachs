"""Draw the primary median and evaluate geometry and numerical sensitivity."""

import csv
import numpy as np

from ..models.review import support
from ..visualization.contour_limits import inner_contour, near_frame, outer_contour
from ..visualization.deposit import describe_surface, publish_plate, write_json
from ..visualization.deposit_field import digest, doubling_levels, write_map_grid
from ..visualization.deposit_maps import frames
from ..visualization.thickness_band import median_trials
from ..models import STEERED
from ..thickness_area.contours import rank_table
from ..thickness_area.terminal import segmented_estimate
from . import LABELS


def thickness_band(check, volume):
    """Estimate pointwise quartile integrals relative to the directly integrated median."""
    trials = np.asarray(check["km3"])
    halves = np.asarray(check["half_grid_km3"])
    ratios = trials / trials[:, 1:2]
    half_ratios = halves / halves[:, 1:2]
    r = ratios.mean(axis=0)
    values = volume * r
    change = np.maximum(np.ptp(ratios, axis=0)/r, abs(half_ratios.mean(axis=0)/r - 1.))
    return dict(probabilities=[.25, .5, .75], volumes_km3=values.tolist(),
                independent_integrals=[check], relative_ratio_change=change.tolist(),
                definition="Mean of paired integral ratios times the median grid integral",
                passed=bool(np.all(change < .01) and np.all(np.diff(values) >= 0)))


def render(folder, data, meta, name, field, info):
    """Reuse the equal-area quadrature, contour policy and three-scale map renderer."""
    levels = doubling_levels(10.**max(field.log10_cm.max(), data.log_value.max() / np.log(10.)))
    outer = outer_contour(field, data)
    inner = inner_contour(field, data, outer)
    bounds, _, rim = frames(field, data, outer["level_cm"])
    near = max(near_frame([field], data, limits=[(outer["level_cm"], inner["level_cm"])]),
               meta.get("presentation", {}).get("proximal_min_half_width_km", 0))
    trial = info["quantile_integrals"]
    volume, area, coarse, checks = describe_surface(
        field, levels, median_trials({"independent_integrals": [trial]}), bounds, outer["level_cm"])
    with (folder / "thickness-area.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["thickness_cm", "area_km2", "sqrt_area_km", "coarse_area_km2", "resolution_status"])
        for cm, a, b in zip(levels, area, coarse, strict=True):
            status = "grid sensitive" if abs(a-b) > max(1., .05*a) else "resolved"
            writer.writerow([cm, a, np.sqrt(a), b, status if a else "no sampled exceedance"])
    grid = folder / "median-grid.npz"
    method, protocol = info["model"], info["protocol"]
    write_map_grid(grid, field, meta, dict(model=method, protocol=protocol))
    receipt = dict(protocol=protocol, model=method, model_label=LABELS[method], domain="WGS84 whole Earth",
                   input_sha256=meta["input_sha256"], median_map_volume_km3=volume,
                   thickness_band=thickness_band(trial, volume), outer_contour=outer, inner_contour=inner,
                   full_bounds_km=bounds.tolist(), near_bounds_km=[-near, -near, near, near],
                   reached_antipodal_rim=rim, levels_cm=levels.tolist(), median_grid_sha256=digest(grid),
                   thickness_area_sha256=digest(folder / "thickness-area.csv"), **checks)
    if method == STEERED:
        ranks, _, _ = rank_table(field, data)
        receipt["terminal"] = segmented_estimate(ranks, np.sqrt(np.pi)*field.radii[-1])
    publish_plate(folder, data, meta, name, receipt, field=field, wrapped_page=False)
    views = receipt["map_views"]
    shown = sorted({cm for view in views.values() for cm in view["visible_levels_cm"]})
    diagnostics = support(field, data, views, shown)
    thin = support(field, data, {}, (.1, .25, .5))
    diagnostics.update(model=method, input_sha256=meta["input_sha256"],
                       median_grid_sha256=receipt["median_grid_sha256"],
                       thin_geometry=thin["geometry"], thin_contours=thin["contours"])
    write_json(folder / "support.json", diagnostics)
    return receipt, diagnostics
