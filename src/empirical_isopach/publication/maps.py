"""Publish the primary median and evaluate geometry and numerical sensitivity."""

import csv
import numpy as np

from ..core.fitting import map_observation_policy
from ..models.review import support
from ..visualization.contour_limits import inner_contour, near_frame, outer_contour
from ..visualization.deposit import describe_surface, write_json
from ..visualization.deposit_field import PolarField, digest, doubling_levels, write_map_grid
from ..visualization.deposit_maps import frames, intermediate_half_width, proximal_half_width, regular_axes
from ..visualization.thickness_band import median_trials
from ..models import STEERED
from ..thickness_area.contours import rank_table
from ..thickness_area.terminal import segmented_estimate
from ..visualization.deposit_integrals import within_cells
from ..visualization.maps import boundary_points
from .segmented import displayed, target_root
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
    """Compute the equal-area quadrature and the levels used by the atlas."""
    levels = doubling_levels(10.**max(field.log10_cm.max(), data.log_value.max() / np.log(10.)))
    outer = outer_contour(field, data)
    bounds = frames(field, data, outer["level_cm"])[0]
    trial = info["quantile_integrals"]
    volume, _, _, checks = describe_surface(
        field, (), median_trials({"independent_integrals": [trial]}), bounds, outer["level_cm"])
    grid = folder / "median-grid.npz"
    method, protocol = info["model"], info["protocol"]
    write_map_grid(grid, field, meta, dict(model=method, protocol=protocol))
    receipt = dict(protocol=protocol, model=method, model_label=LABELS[method], domain="WGS84 whole Earth",
                   input_sha256=meta["input_sha256"], median_map_volume_km3=volume,
                   thickness_band=thickness_band(trial, volume), levels_cm=levels.tolist(),
                   median_grid_sha256=digest(grid), **checks)
    if method == STEERED:
        ranks, _, _ = rank_table(field, data)
        receipt["terminal"] = segmented_estimate(ranks, np.sqrt(np.pi)*field.radii[-1])
    return publish_map(folder, data, meta, name, field, receipt)


def atlas_views(native, data, bounds, half, levels, thresholds, outer, inner):
    """Keep the three survey windows and the contour visibility test independent of raster rendering."""
    mid = intermediate_half_width(half, bounds)
    selected = [(cm, np.log10(t)) for cm, t in zip(levels, thresholds, strict=True)
                if inner is not None and outer <= cm <= inner and t > 0]
    views = {}
    for key, box in (("full", bounds), ("proximal", np.array([-half, -half, half, half])),
                     ("intermediate", np.array([-mid, -mid, mid, mid]))):
        z = native.on_grid(*regular_axes(box, 650 if key == "full" else 520))
        finite = z[np.isfinite(z)]
        visible = []
        if finite.size:
            low, high = finite.min(), finite.max()
            visible = [cm for cm, t in selected if low < t < high]
        inside = np.all((data.xy >= box[:2]) & (data.xy <= box[2:]), axis=1)
        views[key] = dict(bounds_km=box.tolist(), visible_levels_cm=visible, sites_in_frame=int(inside.sum()))
    return views


def publish_map(folder, data, meta, name, native, receipt):
    """Derive the displayed extent, geometry and integration checks from one field."""
    method = receipt["model"]
    levels = receipt["levels_cm"]
    estimate = receipt.get("terminal")
    field = displayed(native, estimate)
    outer = outer_contour(field, data)
    inner = inner_contour(field, data, outer)
    bounds, _, rim = frames(field, data, outer["level_cm"])
    near = max(near_frame([field], data, limits=[(outer["level_cm"], inner["level_cm"])]),
               meta.get("presentation", {}).get("proximal_min_half_width_km", 0))
    edge = 10.**field.at_xy(*boundary_points(bounds).T)
    maximum = float(np.nanmax(edge)) if np.isfinite(edge).any() else None
    if maximum is not None and maximum >= outer["level_cm"]:
        raise ArithmeticError("Clipped outer isopach")
    thresholds = [field.native_cm(cm) for cm in levels]
    check, area = within_cells(field, levels)
    raw = area
    coarse = PolarField(native.radii[::2], native.log10_cm[::2, ::2], native.axis)
    _, small = within_cells(coarse, thresholds)
    if field is not native:
        _, raw = within_cells(native, levels)
        tail = np.asarray(levels) < estimate["outer_cm"]
        roots = target_root(np.asarray(levels)[tail], estimate)
        expected = np.minimum(roots, field.stop)**2
        errors = abs(area[tail]/expected - 1.)
        if not np.isclose(check, estimate["volume_km3"], rtol=1.e-4, atol=0) or not np.all(errors < 1.e-4):
            raise ArithmeticError("Spatial map and segmented thickness–area estimate disagree")
        receipt["segmented_map"] = dict(quadrature_km3=check, tail_levels=int(tail.sum()),
                                        max_area_relative_error=float(errors.max(initial=0.)))
    table = folder / "thickness-area.csv"
    with table.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["thickness_cm", "area_km2", "sqrt_area_km", "coarse_area_km2", "resolution_status",
                         "native_threshold_cm", "native_area_km2"])
        for cm, a, b, threshold, original in zip(levels, area, small, thresholds, raw, strict=True):
            status = "grid sensitive" if abs(a-b) > max(1., .05*a) else "resolved"
            writer.writerow([cm, a, np.sqrt(a), b, status if a else "no sampled exceedance", threshold, original])
    near = proximal_half_width(near, bounds)
    views = atlas_views(native, data, bounds, near, levels, thresholds, outer["level_cm"], inner["level_cm"])
    if presentation := meta.get("presentation"):
        title = presentation["title"] if name == meta["catalogue_name"] else name
        receipt["presentation"] = {**presentation, "title": title}
    receipt.update(outer_contour=outer, inner_contour=inner, full_bounds_km=bounds.tolist(),
                   near_bounds_km=[-near, -near, near, near], reached_antipodal_rim=rim,
                   maximum_display_edge_cm=maximum, thickness_area_sha256=digest(table))
    receipt.update(eruption=name, map_views=views, **map_observation_policy(data, meta))
    write_json(folder / "deposit.json", receipt)
    shown = sorted({cm for view in views.values() for cm in view["visible_levels_cm"]})
    diagnostics = support(field, data, views, shown)
    thin = support(field, data, {}, (.1, .25, .5))
    diagnostics.update(model=method, input_sha256=meta["input_sha256"],
                       median_grid_sha256=receipt["median_grid_sha256"],
                       thin_geometry=thin["geometry"], thin_contours=thin["contours"])
    write_json(folder / "support.json", diagnostics)
    return receipt, diagnostics
