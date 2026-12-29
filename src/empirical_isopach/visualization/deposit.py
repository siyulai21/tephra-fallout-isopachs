"""Publish the wrapped median map, its integral and contour-area table."""

import csv
import json
from pathlib import Path

import numpy as np

from ..core.fitting import map_observation_policy
from ..models.wrapped_angular.packet import FAMILY
from .contour_limits import contour_evidence, inner_contour, near_frame, outer_contour, near_levels, visible_levels
from .deposit_field import (
    PolarField, digest, doubling_levels, open_field, read_grid, write_map_grid,
)
from .deposit_integrals import largest_gap, within_cells
from .deposit_maps import frames, plate, proximal_half_width
from .maps import boundary_points
from .style import case_summary
from .thickness_band import checked_band, median_trials


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def describe_surface(field, levels, checks, bounds, outer_cm=.5):
    volume,area=within_cells(field,levels)
    lower_order,_=within_cells(field,order=2,angles=2)
    coarse=PolarField(field.radii[::2],field.log10_cm[::2,::2],field.axis)
    coarse_volume,coarse_area=within_cells(coarse,levels)
    edge=boundary_points(bounds)
    edge_cm=10.**field.at_xy(*edge.T)
    edge_max=float(np.nanmax(edge_cm)) if np.isfinite(edge_cm).any() else None
    if edge_max is not None and edge_max>=outer_cm:
        raise ArithmeticError(f"The full-deposit map clips the {outer_cm:g} cm contour")
    probe=zip(np.linspace(0,len(field.radii)-2,13).astype(int),np.linspace(0,len(field.angles)-1,13).astype(int),strict=True)
    points=[[field.radii[i]*np.sin(field.angles[j])*field.axis,field.radii[i]*np.cos(field.angles[j])/field.axis,
             float(field.log10_cm[i,j])] for i,j in probe]
    reference=float(np.mean(checks[-1]["km3"]))
    record=dict(grid_shape=list(field.log10_cm.shape),independent_integrals=checks,coarse_grid_volume_km3=coarse_volume,
                lower_quadrature_order_volume_km3=lower_order,field_replay_relative_difference=abs(volume/reference-1),
                integration_passed=bool(abs(volume/reference-1)<.015 and abs(coarse_volume/volume-1)<.02
                    and abs(lower_order/volume-1)<.001 and checks[-1]["relative_change"]<.01),
                maximum_display_edge_cm=edge_max,antipodal_ring_maximum_cm=float(10.**np.max(field.log10_cm[-1])),
                check_points_x_y_km_log10_cm=points)
    return volume,area,coarse_area,record


def render_deposit(folder, data, meta, name):
    """Sample and integrate the checked posterior before drawing the map."""
    folder = Path(folder)
    view, sources = open_field(folder, meta)
    latitude = meta["vent_lonlat"][1]
    field, band = checked_band(view, data, latitude)
    levels = doubling_levels(10.**max(field.log10_cm.max(), data.log_value.max() / np.log(10.)))
    border = outer_contour(field, data, archived=True)
    inner = inner_contour(field, data, border)
    bounds, _, rim = frames(field, data, border["level_cm"])
    near = max(near_frame([field], data, limits=[(border["level_cm"], inner["level_cm"])]),
               meta.get("presentation", {}).get("proximal_min_half_width_km", 0))
    volume, area, coarse_area, checks = describe_surface(
        field, levels, median_trials(band), bounds, border["level_cm"]
    )
    np.testing.assert_allclose(volume, band["volumes_km3"][1], rtol=1e-12)
    report = read_json(folder / "report.json")
    receipt = dict(
        protocol="median-thickness-deposit-v2", family=FAMILY, eruption=name, domain="WGS84 whole Earth",
        input_sha256=meta["input_sha256"], sources_sha256=sources, median_map_volume_km3=volume,
        thickness_band=band, outer_contour=border, inner_contour=inner,
        posterior_checks_passed=report["draw_checks_passed"], full_bounds_km=bounds.tolist(),
        near_bounds_km=[-near, -near, near, near], reached_antipodal_rim=rim,
        levels_cm=levels.tolist(), directional_support=None, **checks,
    )
    rows = [
        dict(thickness_cm=cm, area_km2=a, sqrt_area_km=np.sqrt(a), coarse_area_km2=b,
             resolution_status=("no sampled exceedance" if a == 0 else
                                "grid sensitive" if abs(a - b) > max(1., .05 * a) else "resolved"))
        for cm, a, b in zip(levels, area, coarse_area, strict=True)
    ]
    with (folder / "thickness-area.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_map_grid(folder / "median-grid.npz", field, meta, sources)
    receipt["median_grid_sha256"] = digest(folder / "median-grid.npz")
    receipt["thickness_area_sha256"] = digest(folder / "thickness-area.csv")
    return publish_plate(folder, data, meta, name, receipt, field=field)


def directional_summary(field, data, views):
    sites = data.xy * [1./field.axis, field.axis]
    return dict(largest_gap=largest_gap(field, sites), contours=contour_evidence(field, data, views))


def direction_note(summary):
    """Pair predictions with spatial support, including levels outside a cropped panel."""
    gap = summary["largest_gap"]
    if gap:
        note = (f"The largest gap between station bearings spans {gap['width_deg']:.1f}° clockwise "
                f"from {gap['start_deg']:.1f}°. It accounts for **{gap['gap_km3']:.3g} km³ "
                f"({gap['fraction']:.1%})** of the median map. This is extrapolation. "
                "A survey gap gives no evidence of zero deposition or wind direction.")
    else:
        note = "No off-vent bearing constrains the direction of fallout."
    lines = [note]
    if summary["contours"]:
        lines.extend(["", "Inspect each contour at proximal, intermediate and full extent. "
                      "Misses count readings at least as thick as the line where the mapped median is thinner. "
                      "The longest radius uses the outermost crossing on each ray. A tied direction is left blank.",
                      "", "| cm | Longest radius | Bearing from north | Measured misses | Minimum misses | "
                      "Thinner measurements inside | Limit or range conflicts |",
                      "|---:|---:|---:|---:|---:|---:|---:|"])
    for row in summary["contours"]:
        bearing, reach = row["bearing_deg"], row["longest_radius_km"]
        angle = "—" if bearing is None else f"{bearing:.1f}°"
        distance = "—" if reach is None else f"{reach:.3g} km"
        beds = f"{row['missed_measured']}/{row['measured']}" if row['measured'] else "—"
        minima = f"{row['missed_minima']}/{row['minima']}" if row['minima'] else "—"
        lines.append(f"| {row['level_cm']:g} | {distance} | {angle} | {beds} | {minima} | "
                     f"{row['thinner_measured_inside']} | {row['limit_or_range_conflicts']} |")
    return "\n".join(lines)


def publish_plate(folder, data, meta, name, receipt, *, field=None, wrapped_page=True):
    """Draw three views from the signed grid without recomputing the fit or integrals."""
    folder = Path(folder)
    grid = folder / "median-grid.npz"
    if receipt["input_sha256"] != meta["input_sha256"] or digest(grid) != receipt["median_grid_sha256"]:
        raise ValueError("The map grid belongs to a different fitting edition")
    if field is None:
        field = read_grid(grid)
        if "segmented_map" in receipt:
            from ..publication.segmented import displayed
            field = displayed(field, receipt["terminal"])
    receipt.update(eruption=name, **map_observation_policy(data, meta))
    if presentation := meta.get("presentation"):
        # Preserve explicit CLI titles while sourcing the age and fallout unit from the registry.
        title = presentation["title"] if name == meta["catalogue_name"] else name
        receipt["presentation"] = {**presentation, "title": title}
    else:
        receipt.pop("presentation", None)
    for key in ("land_sha256", "historical_input"):
        receipt.pop(key, None)
    half = proximal_half_width(receipt["near_bounds_km"][2], np.asarray(receipt["full_bounds_km"]))
    receipt["near_bounds_km"] = [-half, -half, half, half]
    inner_cm = receipt["inner_contour"]["level_cm"]
    receipt["near_half_width_km"] = half
    outer_cm = receipt["outer_contour"]["level_cm"]
    receipt["near_visible_levels_cm"] = visible_levels(field, half, near_levels(field, outer_cm, inner_cm))
    plate(folder / "deposit.png", field, data, meta, name, receipt)
    views = receipt["map_views"]
    # A figure-only redraw of a legacy packet must not change its signed
    # report. New fits and later redraws of them include directional support.
    if "directional_support" in receipt:
        receipt["directional_support"] = directional_summary(field, data, views)
    receipt.update(full_sites=views["full"]["sites_in_frame"], near_sites=views["proximal"]["sites_in_frame"],
                   near_shoreline=views["proximal"]["shoreline"], full_levels_cm=views["full"]["visible_levels_cm"],
                   figure_sha256=digest(folder / "deposit.png"))
    write_json(folder / "deposit.json", receipt)
    if wrapped_page:
        archived_plot = (folder / "volume-methods/thickness-area.png").is_file()
        (folder / "README.md").write_text(
            deposit_page(name, receipt, read_json(folder / "report.json"), archived_plot=archived_plot))
    return receipt


def deposit_page(name, receipt, report, *, archived_plot=False):
    lo, _, hi = receipt["thickness_band"]["volumes_km3"]
    volume = receipt["median_map_volume_km3"]
    lower, upper = report["conditional_interval95_km3"]
    volume_label = f"{volume:,.0f}" if volume >= 1000 else f"{volume:,.3g}"
    validation = report["validation"].get("geographic")
    support = "[Complete contour support audit](support.json.gz)"
    outer = receipt["outer_contour"]
    inner = receipt["inner_contour"]
    if inner["level_cm"] is None:
        contour_note = "The vent and a modeled observation share no contour within the map's thickness limits."
    else:
        records = "record" if inner["inside"] == 1 else "records"
        contour_note = (
            f"The {outer['level_cm']:g} cm outline encloses {outer['inside']} of "
            f"{outer['accepted_rows']} accepted records. The {inner['level_cm']:g} cm innermost level "
            f"encloses the vent and {inner['inside']} modeled {records} in the same footprint."
        )
        if not outer["target_met"]:
            contour_note += " At the 1 cm minimum, coverage is below the 90% target."
    presentation = receipt.get("presentation")
    title = presentation["title"] if presentation else name
    lines = [f"# {title} · Wrapped angular covariance", ""]
    if presentation:
        lines.extend([case_summary(presentation), ""])
    lines.extend([
        f"The whole-Earth median thickness map integrates to **{volume_label} km³** of bulk airfall. "
        f"The integrals of the pointwise 25th and 75th percentile maps are **{lo:,.3g}–{hi:,.3g} km³**. "
        f"Coherent whole-deposit draws give a conditional 95% interval of **{lower:,.3g}–{upper:,.3g} km³**.",
        "",
        "![Median thickness isopachs at proximal, intermediate and full-deposit scales](deposit.png)",
        "",
        "Solid isopachs show median thickness in centimetres. Contours carry numbers where there is room "
        "between observation symbols and neighboring lines. Circles show point thicknesses, including fitted minima. "
        "Downward triangles show upper limits, and squares show ranges. Marker fills use the plotted contour "
        "breaks across all three frames. Ranges use their lower endpoint for colour. "
        f"{contour_note} The volume integral includes thinner fallout beyond the plotted footprint. {support}",
        "",
        "[Median thickness grid](median-grid.npz) · [Thickness and cumulative area](thickness-area.csv) · "
        "[Map integral and rendering record](deposit.json)",
        "",
        "## Thickness–area extrapolations",
        "",
    ])
    if archived_plot:
        lines.extend(["![Thickness versus square root of area and bulk fallout volumes](volume-methods/thickness-area.png)", ""])
    lines.extend([
        "[Four bulk volume estimates](volume-methods/volume-methods.csv) · "
        "[Contour selection](volume-methods/contour-selection.csv) · [Volume calculation details](volume-methods/volume-methods.json)",
        "",
    ])
    if summary := receipt.get("directional_support"):
        lines.extend(["## Direction and field support", "", direction_note(summary), ""])
    lines.extend(["## Geographic validation", ""])
    if validation:
        score = validation["negative_log_score"]
        coverage = validation["coverage95_exact"]
        if coverage is None:
            lines.extend([f"The equal-block geographic negative log score is {score:.3f}.", ""])
        else:
            lines.extend([
                f"The equal-block geographic negative log score is {score:.3f}. "
                f"For the 95% preserved-bed intervals, mean coverage is {coverage:.1%} for held-out point records. "
                "Each geographic block with point records has equal weight in this mean. "
                "Point records include any reported minima fitted at their lower bounds.",
                "",
            ])
    if (not receipt["posterior_checks_passed"] or not receipt["integration_passed"]
            or not receipt["thickness_band"]["passed"]
            or any(not v["all_folds_passed"] for v in report["validation"].values())):
        lines.extend(["The fit, map integration or at least one held-out fold carries a numerical warning. "
                      "The linked records identify the affected calculation.", ""])
    lines.append(
        "[Fit and numerical checks](report.json) · [Held-out predictions](heldout.csv.gz) · "
        "[Site fits](measured-sites.csv.gz) · [Archive predictions](archive-probes.json) · [Artifact checksums](artifacts.json)"
    )
    return "\n".join(lines) + "\n"
