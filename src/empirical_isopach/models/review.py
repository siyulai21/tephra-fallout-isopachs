"""Matched diagnostic plates against the published all-site median, separate from scoring."""

from collections import Counter
import json
from pathlib import Path

import contourpy
import matplotlib.pyplot as plt
import numpy as np
from shapely import Polygon, get_parts
from shapely.ops import linemerge

from ..core.audit import audited_data
from ..core.archive import load_inventory, positions
from ..core.numerics import current_backend
from ..visualization import shorelines
from ..visualization.contour_limits import contour_evidence, inner_contour, outer_contour
from ..visualization.deposit_integrals import largest_gap
from ..visualization.deposit_field import digest, doubling_levels, read_grid, sample_field
from ..visualization import deposit_maps as maps
from .wrapped_angular import reach
from .wrapped_angular.geometry import NARROW
from .wrapped_angular.trend import TransportTrend


class Median:
    """Adapt log cm marginal predictions to the log10 cm map sampler."""

    def __init__(self, field):
        self.field = field

    def central(self, xy):
        def median(points):
            if isinstance(self.field, TransportTrend):
                return self.field.median(points)
            return self.field.distribution(points).quantile(.5)

        return np.concatenate([median(xy[i:i+256]) for i in range(0, len(xy), 256)]) / np.log(10.)


def pair(record, model, reference):
    data, meta = audited_data(record["path"])
    folder = Path(reference) / record["slug"] / "results/wrapped-angular-covariance"
    receipt = json.loads((folder / "deposit.json").read_bytes())
    path = folder / "median-grid.npz"
    if receipt["input_sha256"] != meta["input_sha256"] or digest(path) != receipt["median_grid_sha256"]:
        raise ValueError("The reference grid does not match the catalogue edition")
    latitude = meta["vent_lonlat"][1]
    fit = model.fit(data, latitude)
    # Resolve narrow distal caps directly. At 400 km the usual 1.5° step
    # leaves more than 10 km between rays and can polygonize a curved tip.
    bearings = 720 if isinstance(fit, reach.ProtectedReach) else 240
    fields = [read_grid(path), sample_field(Median(fit), data, latitude, n_angles=bearings)]
    if model.name in (f"{reach.FAMILY}+{NARROW}", f"{reach.FAMILY}+{reach.TREND}"):
        support = fit.support if isinstance(fit, reach.ProtectedReach) else None
        receipt = dict(receipt, crosswind_support=dict(
            active=support is not None, bearings=bearings,
            distal_centres=len(support.far) if support else 0,
            inner_centres=len(support.near) if support else 0,
        ))
        if isinstance(fit, TransportTrend):
            receipt["crosswind_support"].update(
                trend_active=True, training_bearings=len(fit.rays), radii_km=fit.rings.tolist(),
                protected_arcs_deg=[dict(centre=np.degrees(c) % 360., width=np.degrees(w))
                                    for c, w in fit.gaps],
            )
    return data, meta, fields, receipt


def _loop_turns(generator, level, sites, row_ids):
    """Locate sharp indentations on the largest closed outline, independently of the fit."""
    pieces = []
    for path in generator.lines(np.log10(level)):
        angle, radius = path.T
        # Join pieces crossing north. Use the physical equal-area chart,
        # without the axial stretch used for geographic display.
        angle = np.where(np.abs(angle - 2*np.pi) < 1.e-12, 0., angle)
        radius = np.where(angle == 0, np.round(radius, 9), radius)
        pieces.append(np.column_stack((radius*np.sin(angle), radius*np.cos(angle))))
    if not pieces:
        return None
    loops = get_parts(linemerge(pieces))
    if not len(loops) or not all(line.is_ring for line in loops):
        return None
    outline = max((Polygon(line.coords) for line in loops), key=lambda p: p.area).exterior
    xy = np.asarray(outline.coords)
    if not outline.is_ccw:
        xy = xy[::-1]
    # Sample by distance around the loop so a crowded set of polar nodes
    # cannot by itself create a sharper turn. Anchor the samples at maximum
    # reach, independent of where the angular seam splits a lobe.
    z = xy[:-1, 0] + 1j*xy[:-1, 1]
    z = np.roll(z, -np.abs(z).argmax())
    z = np.r_[z, z[0]]
    arc = np.r_[0., np.cumsum(np.abs(np.diff(z)))]
    p = np.interp(np.arange(500)*arc[-1]/500, arc, z)
    result = []
    for step in (10, 25):
        before, after = p - np.roll(p, step), np.roll(p, -step) - p
        turns = np.angle(after * before.conj(), deg=True)
        i = turns.argmin()
        inward = float(max(0., -turns[i]))
        location = None
        if inward:
            centre = np.array([p[i].real, p[i].imag])
            distance = np.linalg.norm(sites - centre, axis=1)
            location = dict(east_km=float(centre[0]), north_km=float(centre[1]),
                            nearest_row=int(row_ids[distance.argmin()]), nearest_km=float(distance.min()))
        result.append(dict(arc_fraction=step/500, arc_km=float(step*arc[-1]/500),
                           max_inward_deg=inward, max_outward_deg=float(turns.max()), inward_at=location))
    return result


def support(field, data, views, levels):
    """Check even levels absent on a plate. Distances are in the equal-area chart."""
    sites = data.xy * [1. / field.axis, field.axis]
    i, j = np.unravel_index(field.log10_cm.argmax(), field.log10_cm.shape)
    r, angle = field.radii[i], field.angles[j]
    offset = r * np.array([np.sin(angle), np.cos(angle)])
    distance = np.linalg.norm(sites - offset, axis=1)
    peak = dict(cm=float(10.**field.log10_cm[i, j]), radius_km=float(r),
                bearing_deg=float(np.degrees(angle)) if r else None,
                nearest_row=int(data.row_ids[distance.argmin()]), nearest_km=float(distance.min()))
    rows = contour_evidence(field, data, views, levels=levels)
    lines = contourpy.contour_generator(x=np.r_[field.angles, 2*np.pi], y=field.radii,
                                        z=np.column_stack((field.log10_cm, field.log10_cm[:, 0])))
    for row in rows:
        row["largest_loop_turns"] = _loop_turns(lines, row["level_cm"], sites, data.row_ids)
    return dict(grid_peak=peak, largest_gap=largest_gap(field, sites), contours=rows)


def flank_contrasts(data, axis, *, half_angle=45., radius_ratio=1.5, sparse_fraction=.1):
    """Describe measured sections in sparse sectors. Never feed this selection into fitting.

    Count each distinct off-vent location once, including bounds for coverage.
    Compare only exact beds, collapsing repeats to a median on the log scale.
    """
    if not (0 < half_angle < 180 and radius_ratio >= 1 and 0 < sparse_fraction < 1):
        raise ValueError("Invalid flank comparison window")
    xy, inverse = np.unique(data.xy * [1. / axis, axis], axis=0, return_inverse=True)
    inverse = inverse.ravel()
    radii = np.linalg.norm(xy, axis=1)
    degrees = np.degrees(np.arctan2(*xy.T))
    off = radii > 0
    n = int(off.sum())
    measured = ~(data.censored | data.reported_minimum)
    locations = np.unique(inverse[measured & off[inverse]])
    log_cm = np.full(len(xy), np.nan)
    for i in locations:
        log_cm[i] = np.median(data.log_value[measured & (inverse == i)])
    rows = []
    for i in locations:
        sector = np.abs((degrees - degrees[i] + 180.) % 360. - 180.) <= half_angle
        comparable = (~sector & np.isfinite(log_cm) & (radii >= radii[i] / radius_ratio)
                      & (radii <= radii[i] * radius_ratio))
        count = int(comparable.sum())
        if count < 5:
            continue
        occupied = int((sector & off).sum())
        difference = float(log_cm[i] - np.median(log_cm[comparable]))
        rows.append(dict(row_ids=sorted(data.row_ids[measured & (inverse == i)].tolist()),
                         sector_locations=occupied, sparse=occupied <= sparse_fraction * n,
                         compared_locations=count, log_ratio=difference))
    return dict(off_vent_locations=n, half_angle_deg=half_angle, radius_ratio=radius_ratio,
                sparse_fraction=sparse_fraction, measured_comparisons=rows,
                note="Exploratory only. Count distinct off-vent locations over all distances. "
                     "Compare median log cm at each measured location with at least five measured "
                     "locations outside its sector in the same distance band. Exclude bounds from thickness.")


def survey_context(record, data, vent, axis):
    """Contrast near-vent sectors at like distances without inferring survey effort or wind."""
    def cells(xy):
        x, y = (xy * [1 / axis, axis]).T
        angle = np.degrees(np.arctan2(x, y))
        direction = np.floor(((angle + 22.5) % 360) / 45).astype(int)
        radius = np.hypot(x, y)
        band = np.searchsorted([5., 10., 20.], radius, side="right")
        return np.where((radius > 0) & (band < 3), 8 * band + direction, -1)

    inventory, path = load_inventory(record["path"])
    sites = inventory["sites"]
    readings = np.array([s["reading"] for s in sites])
    probes = cells(positions(sites, vent))
    rows = cells(data.xy)
    kinds = np.select([data.interval, data.censored, data.reported_minimum],
                      ["interval", "upper", "minimum"], default="measured")
    grid = (np.arange(400) - 199.5) * .1
    boxes = cells(np.column_stack([a.ravel() for a in np.meshgrid(grid, grid)]))
    palm, lake = shorelines.la_palma_vent(vent), shorelines.calbuco_vent(vent)
    vincent = shorelines.st_vincent_vent(vent)
    land = shorelines.local_mask(grid, grid, vent, "f", la_palma=palm, calbuco=lake,
                                 st_vincent=vincent).ravel()
    credits = ["GSHHG"]
    if palm:
        credits.append(shorelines.IGN_CREDIT)
    if vincent:
        credits.append(shorelines.VINCENT_CREDIT)
    if lake:
        credits.append(shorelines.WATER_CREDIT)
    sectors = []
    for band, (lower, upper) in enumerate(((0, 5), (5, 10), (10, 20))):
        for i, direction in enumerate(("N", "NE", "E", "SE", "S", "SW", "W", "NW")):
            cell = band * 8 + i
            sectors.append(dict(sector=direction, from_km=lower, to_km_exclusive=upper,
                                land_fraction=float(land[boxes == cell].mean()),
                                fitted=dict(Counter(kinds[rows == cell].tolist())),
                                archive=dict(Counter(readings[probes == cell].tolist()))))
    return dict(sectors=sectors, flank_contrasts=flank_contrasts(data, axis),
                archive_sha256=digest(path) if path else None, credits=credits,
                note="The 45° sectors count records by distance band, vent excluded. "
                     "Modern 100 m land grid for context only. Records may share a search. "
                     "Empty sectors give no measured wind or thickness constraint.")


def review(record, model, reference, output):
    """Compare the union of qualified levels in common frames. Never publish a replacement."""
    data, meta, fields, receipt = pair(record, model, reference)
    target = Path(output) / record["slug"]
    target.mkdir(parents=True, exist_ok=False)
    borders = [outer_contour(field, data) for field in fields]
    tops = [inner_contour(f, data, b)["level_cm"] for f, b in zip(fields, borders, strict=True)]
    low = min(b["level_cm"] for b in borders)
    high = max([low] + [t for t in tops if t is not None])
    levels = doubling_levels(max(high, np.exp(data.log_value.max())))
    common = levels[(levels >= low) & (levels <= high)]
    palette = maps.colours(len(levels))
    # Preserve the published close-ups. Expand the shared full view for either tail.
    bounds = {k: np.array(receipt["map_views"][k]["bounds_km"])
              for k in ("full", "intermediate", "proximal")}
    full = np.stack([maps.frames(f, data, low)[0] for f in fields] + [bounds["full"]])
    bounds["full"] = np.r_[full[:, :2].min(axis=0), full[:, 2:].max(axis=0)]
    names = ["Published wrapped", model.name]
    report = {"input_sha256": meta["input_sha256"], "grid_sha256": receipt["median_grid_sha256"],
              "candidate_backend": current_backend().name,
              "survey": survey_context(record, data, meta["vent_lonlat"], fields[0].axis)}
    if "crosswind_support" in receipt:
        report["crosswind_support"] = receipt["crosswind_support"]
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.6))
    fig.subplots_adjust(top=.91, bottom=.19, left=.055, right=.99, wspace=.21, hspace=.34)
    fig.suptitle(f"{record['name']}   ·   Median thickness (cm)   ·   Diagnostic comparison", y=.98)
    credits = {"NOAA ETOPO 2022", "GSHHG"}
    try:
        for i, (name, field, border, top) in enumerate(zip(names, fields, borders, tops, strict=True)):
            views = {}
            for ax, (key, frame) in zip(axes[i], bounds.items(), strict=True):
                handles, view = maps.panel(ax, field, data, meta, frame, levels, palette, low, high,
                                           full=key == "full")
                views[key] = view
                if "la_palma" in view["shoreline"]:
                    credits.add(maps.IGN_CREDIT)
                if "st_vincent" in view["shoreline"]:
                    credits.add(maps.VINCENT_CREDIT)
                if "calbuco" in view["shoreline"]:
                    credits.add(maps.WATER_CREDIT)
                for resolution, metres in ((1, 30), (3, 90)):
                    if view["dem"]["arcseconds"] == resolution:
                        credits.add(maps.COPERNICUS_CREDIT.replace("™-90", f"™-{metres}"))
                ax.set_title(f"{name}   ·   {key}   ·   {view['sites_in_frame']}/{len(data.xy)} sites", fontsize=10)
            report[name] = dict(views=views, outer=border, inner_cm=top,
                                **support(field, data, views, common))
        fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.05, .132), frameon=False,
                   ncol=len(handles), fontsize=9)
        shown, band_colours = maps.contour_colours(levels, palette, low, high)
        bins = maps.band_handles(shown, band_colours)
        fig.legend(handles=bins, loc="lower left", bbox_to_anchor=(.05, .089), frameon=False,
                   handlelength=1, columnspacing=1, ncol=len(bins), fontsize=8,
                   title="Observation thickness (cm)", title_fontsize=8, alignment="left")
        captions = []
        for name, border, top in zip(names, borders, tops, strict=True):
            span = f"{border['level_cm']:g}–{top:g} cm" if top else "no connected range"
            warning = "" if border["target_met"] else " (below 90% enclosure)"
            captions.append(f"{name}   {span}{warning}")
        fig.text(.055, .071, "    ·    ".join(captions) + "    ·    Both rows show the combined range.", fontsize=9)
        fig.text(.055, .015, "\n".join(sorted(credits)), fontsize=6)
        fig.savefig(target / "comparison.png", dpi=130)
    finally:
        plt.close(fig)
    (target / "support.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    return report
