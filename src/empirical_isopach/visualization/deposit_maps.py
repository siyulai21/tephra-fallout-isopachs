"""Render the wrapped posterior median at three scales on shaded relief."""

import textwrap

import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from ..core.projection import make_laea_transform
from .contour_labels import place_contour_labels
from .deposit_field import FIRST_CM
from .contour_limits import local_half_width
from .maps import frame_bounds
from .relief import COPERNICUS_CREDIT, isopach_terrain
from .shorelines import IGN_CREDIT, detail, island_provenance, la_palma_vent, local_mask
from .shorelines import VINCENT_CREDIT, st_vincent_provenance, st_vincent_vent
from .shorelines import WATER_CREDIT, calbuco_vent, water_provenance
from .style import INTERPRETED_UPPER_EDGE, OBSERVATION_MARKERS, case_subtitle


INK = "#203d47"
UNDER = "#9cabb1"
# Fixed lower-edge colours, shared across eruptions.
PALETTE = ("#137889", "#168f8c", "#40a488", "#77b477", "#b2b85f", "#d4ad46",
           "#e39541", "#dd7443", "#c8584a", "#ad4356", "#8b365c", "#70365f",
           "#563256", "#452945", "#38395c", "#2c4970", "#20577d", "#0c6681", "#08748b")
# MaxNLocator may put ticks at fractional kilometres on small deposits.
FMT = FuncFormatter(lambda v, _: f"{round(v, 8) or 0:,.10g}")


def frames(field, data, outer_cm=FIRST_CM):
    outer = field.outer_crossings(outer_cm)
    ok = np.isfinite(outer)
    reach = outer[ok]
    angle = field.angles[ok]
    rim = bool(np.any(reach >= field.radii[-1]*(1.-1e-9)))
    if rim:
        a, b = field.radii[-1]*field.axis, field.radii[-1]/field.axis
        bounds = np.array([-a,-b,a,b])*1.025
    elif len(reach) and np.max(reach) > 0:
        xy = np.column_stack((reach*np.sin(angle)*field.axis,reach*np.cos(angle)/field.axis))
        bounds = frame_bounds(xy,.09)
        # Include extrema lying between angular samples, including detached lobes.
        pad = reach.max()*2*np.pi/len(outer)*max(field.axis,1/field.axis)
        bounds += pad*np.array([-1.,-1.,1.,1.])
    else:
        bounds = frame_bounds(data.xy)
    # Prevent long, thin lobes from forcing unreadably flat panels.
    centre = (bounds[:2]+bounds[2:])/2
    span = bounds[2:]-bounds[:2]
    span = np.maximum(span,[span[1]*.91,span[0]/2.12])
    bounds = np.r_[centre-span/2,centre+span/2]
    local = local_half_width(data)
    return bounds, np.array([-local,-local,local,local]), rim


def regular_axes(bounds, longest):
    delta = bounds[2:]-bounds[:2]
    return tuple(np.linspace(a,b,max(61,round(longest*d/max(delta))))
                 for a,b,d in zip(bounds[:2],bounds[2:],delta,strict=True))


def colours(count):
    # Keep colours keyed to the original doubling levels, including 0.5 cm.
    extra = [colors.to_hex(plt.get_cmap("cividis")(min(.9,.22+.07*i))) for i in range(max(0,count-len(PALETTE)))]
    return list(PALETTE[:count])+extra


def contour_colours(levels, palette, outer_cm, inner_cm):
    """Select the plotted levels and their colours for all frames on a plate."""
    levels, palette = np.asarray(levels), np.asarray(palette)
    if inner_cm is None:
        return levels[:0], palette[:0]
    shown = (levels >= outer_cm) & (levels <= inner_cm)
    return levels[shown], palette[shown]


def observation_bands(levels, palette):
    """A value on a contour threshold belongs to the thicker band."""
    edges = [None, *map(float, levels), None]
    return [dict(lower_cm=lower, upper_cm=upper, color=color)
            for lower, upper, color in zip(edges[:-1], edges[1:], [UNDER, *palette], strict=True)]


def band_handles(levels, palette):
    handles = []
    for band in observation_bands(levels, palette):
        lower, upper = band["lower_cm"], band["upper_cm"]
        if lower is None:
            label = f"<{upper:g}" if upper is not None else "All thicknesses"
        elif upper is None:
            label = f"≥{lower:g}"
        else:
            label = f"{lower:g}–<{upper:g}"
        handles.append(Patch(facecolor=band["color"], edgecolor=INK, linewidth=.4, label=label))
    return handles


def plot_observations(ax, data, meta, levels, palette, bounds):
    ranks = np.searchsorted(np.log(levels),data.log_value,side="right")
    fill = np.array([UNDER,*palette])[ranks]
    upper = data.censored & ~data.lower_censored
    interpreted = upper & np.isin(data.row_ids, [row["row_id"] for row in meta.get("interpreted_upper_limits", [])])
    point_label = "Point (includes reported minima)" if data.reported_minimum.any() else "Point thickness"
    kinds = (
        (~data.censored, "point", point_label, INK),
        (data.lower_censored & ~data.interval, "lower_limit", "Lower limit", INK),
        (upper & ~interpreted, "upper_limit", "Upper limit", INK),
        (interpreted, "upper_limit", "Interpreted upper limit", INTERPRETED_UPPER_EDGE),
        (data.interval, "interval", "Range (lower endpoint)", INK),
    )
    handles = []
    visible = ((data.xy>=bounds[:2]) & (data.xy<=bounds[2:])).all(axis=1)
    for mask, kind, label, edge in kinds:
        if not mask.any():
            continue
        select = mask & visible
        marker = OBSERVATION_MARKERS[kind]
        ax.scatter(*data.xy[select].T, s=9 if kind == "point" else 15, c=fill[select], marker=marker,
                   edgecolors=edge, linewidths=.42, zorder=7)
        handles.append(Line2D([], [], ls="", marker=marker, mfc="white", mec=edge, ms=4.5, label=label))
    vent_marker = OBSERVATION_MARKERS["vent"]
    ax.scatter(0, 0, marker=vent_marker, s=72, c="white", edgecolors="#222b30", linewidths=.85, zorder=8)
    handles.append(Line2D([], [], ls="", marker=vent_marker, mfc="white", mec=INK, ms=7.5, label="Vent"))
    return handles, int(visible.sum())


def draw_relief(ax, bounds, vent):
    shoreline = detail(bounds)
    x, y = regular_axes(bounds, shoreline["raster_long_side"])
    use_ign = la_palma_vent(vent)
    if use_ign:
        shoreline["la_palma"] = island_provenance()
    lakes = calbuco_vent(vent)
    if lakes:
        shoreline["calbuco"] = water_provenance()
    vincent = st_vincent_vent(vent)
    if vincent:
        shoreline["st_vincent"] = st_vincent_provenance()
    mask = local_mask(x, y, vent, shoreline["tier"], la_palma=use_ign, calbuco=lakes, st_vincent=vincent)
    _, inverse, _ = make_laea_transform(*vent)
    longitude, latitude = inverse.transform(*np.meshgrid(x, y))
    image, dem = isopach_terrain(longitude, latitude, mask, x, y)
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    ax.imshow(
        image, origin="lower", interpolation="bilinear",
        extent=[x[0] - dx, x[-1] + dx, y[0] - dy, y[-1] + dy], zorder=0,
    )
    if np.any(mask == 1) and np.any(mask == 0):
        ax.contour(
            x, y, np.ma.masked_less(mask, 0), levels=[.5],
            colors="#758c8d", linewidths=.37, linestyles="solid", zorder=2,
        )
    return shoreline, dem


def panel(ax, field, data, meta, bounds, levels, palette, outer_cm, inner_cm, *, full=False):
    shoreline, dem = draw_relief(ax, bounds, meta["vent_lonlat"])
    x, y = regular_axes(bounds, 650 if full else 520)
    source = getattr(field, "native", field)
    z = source.on_grid(x, y)
    selected, band_colours = contour_colours(levels, palette, outer_cm, inner_cm)
    # Plain grids already use the displayed levels. Only invert a transformed field.
    thresholds = selected if source is field else [field.native_cm(cm) for cm in selected]
    with np.errstate(divide="ignore"):  # zero denotes a level covering the entire Earth
        tiers = np.log10(thresholds)
    finite = z[np.isfinite(z)]
    visible = tiers[(tiers > finite.min()) & (tiers < finite.max())] if len(finite) else np.array([])
    if len(visible):
        lines = ax.contour(
            x, y, z, levels=visible, colors=INK, linewidths=.68, linestyles="solid", zorder=3,
        )
    handles, count = plot_observations(ax, data, meta, selected, band_colours, bounds)
    ax.set(xlim=(bounds[0], bounds[2]), ylim=(bounds[1], bounds[3]), aspect="equal")
    visible_cm = selected[np.isin(tiers, visible)].tolist()
    labels = place_contour_labels(ax, lines, visible_cm, color=INK) if len(visible) else []
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(6 if full else 4))
        axis.set_major_formatter(FMT)
    ax.tick_params(colors=INK, labelsize=8, length=3)
    ax.grid(alpha=.17, linewidth=.45, color="#62787a")
    for spine in ax.spines.values():
        spine.set_color("#97aaad")
    ax.set_xlabel("Easting from vent (km)", fontsize=8)
    ax.set_ylabel("Northing (km)", fontsize=8)
    view = dict(bounds_km=bounds.tolist(), sites_in_frame=count, dem=dem, shoreline=shoreline,
                visible_levels_cm=visible_cm, contour_labels=labels)
    return handles, view


def proximal_half_width(near_half, full):
    """Keep sparse distant stations from making the close-up wider than the full outline."""
    span = max(full[2:] - full[:2])
    # If the survey-based window fails, reserve 40% of the full span for
    # the vent view. The geometric middle scale still has room to expand.
    return span / 5 if 2 * near_half >= span else near_half


def intermediate_half_width(near_half, full):
    """Keep a vent-centred middle view between the two published map scales."""
    far_half = max(abs(full))
    span = max(full[2:] - full[:2])
    # An off-centre vent can make the longest vent-to-edge distance too large
    # for the geometric mean. In that case interpolate the two panel widths.
    if 2 * np.sqrt(near_half * far_half) >= span:
        far_half = span / 2
    return np.sqrt(near_half * far_half)


def plate(path, field, data, meta, name, receipt):
    full = np.asarray(receipt["full_bounds_km"])
    near = np.asarray(receipt["near_bounds_km"])
    mid_half = intermediate_half_width(near[2], full)
    mid = np.array([-mid_half, -mid_half, mid_half, mid_half])
    levels = np.asarray(receipt["levels_cm"])
    palette = colours(len(levels))
    outer = receipt["outer_contour"]
    inner_cm = receipt["inner_contour"]["level_cm"]
    selected, band_colours = contour_colours(levels, palette, outer["level_cm"], inner_cm)
    bands = band_handles(selected, band_colours)

    height = 10.4 if np.ptp(full[[1, 3]]) >= .75 * np.ptp(full[[0, 2]]) else 9.6
    fig = plt.figure(figsize=(10, height), dpi=170)
    grid = fig.add_gridspec(2, 2, height_ratios=(1.25, 1), hspace=.32, wspace=.28,
                           left=.075, right=.965, top=.865, bottom=.192 + .017 * ((len(bands) - 1) // 12))
    views = {}
    for key, bounds, ax in (
        ("full", full, fig.add_subplot(grid[0, :])),
        ("proximal", near, fig.add_subplot(grid[1, 0])),
        ("intermediate", mid, fig.add_subplot(grid[1, 1])),
    ):
        main = key == "full"
        handles, view = panel(
            ax, field, data, meta, bounds, levels, palette,
            outer["level_cm"], inner_cm, full=main,
        )
        views[key] = view
        if main:
            # The plotting floor can leave most observations beyond the outer isopach.
            label = (f"{outer['level_cm']:g} cm outline  ·  "
                     f"{outer['inside']}/{outer['accepted_rows']} sites inside")
        else:
            count = view["sites_in_frame"]
            label = f"{key.title()}  ·  {count} {'site' if count == 1 else 'sites'}"
        relief_label = f"{view['dem']['arcseconds']}″ DEM"
        if main:
            ax.set_title(f"{label}  ·  {relief_label}", fontsize=10, fontweight="bold", color=INK, pad=8)
        else:
            ax.set_title(label, loc="left", fontsize=10, fontweight="bold", color=INK, pad=8)
            ax.set_title(relief_label, loc="right", fontsize=8, color="#4a6268", pad=9)

    presentation = receipt.get("presentation")
    title = presentation["title"] if presentation else name
    fig.suptitle(textwrap.fill(title, 62), x=.075, y=.981, ha="left",
                 fontsize=16, color=INK, fontweight="bold", linespacing=1.05)
    if presentation:
        fig.text(.075, .934, case_subtitle(presentation), color=INK, fontsize=10)
    volume = receipt["median_map_volume_km3"]
    terminal = receipt.get("terminal")
    if terminal:
        volume = terminal["volume_km3"]
    volume_text = f"{volume:,.0f}" if volume >= 1000 else f"{volume:,.3g}"
    caption = f"Median thickness (cm)  ·  {volume_text} km³ of bulk airfall"
    if terminal:
        caption = (f"Thickness (cm)  ·  {volume_text} km³  ·  "
                   f"segmented tail from {terminal['outer_cm']:.3g} cm")
    elif "terminal" in receipt:
        caption = "Median thickness (cm)  ·  insufficient contour support for volume"
    if receipt.get("model_label"):
        caption += "  ·  " + receipt["model_label"]
    fig.text(.075, .910 if presentation else .915, caption, color=INK, fontsize=10)
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.071, .071),
               frameon=False, ncol=min(5, len(handles)), fontsize=8,
               columnspacing=1.3, handletextpad=.45)
    fig.legend(handles=bands, title="Observation thickness (cm)", alignment="left",
               loc="lower left", bbox_to_anchor=(.071, .107), frameon=False,
               ncol=min(12, len(bands)), fontsize=8, title_fontsize=8,
               handlelength=1, columnspacing=1.1, handletextpad=.45)
    credit = "NOAA ETOPO 2022 · GSHHG shorelines"
    if "la_palma" in views["full"]["shoreline"]:
        credit += f" · La Palma 2026 municipal union · {IGN_CREDIT}"
    if "st_vincent" in views["full"]["shoreline"]:
        credit += "\n" + VINCENT_CREDIT
    if "calbuco" in views["full"]["shoreline"]:
        credit += "\n" + WATER_CREDIT
    for resolution, metres in ((1, 30), (3, 90)):
        if any(v["dem"]["arcseconds"] == resolution for v in views.values()):
            credit += "\n" + textwrap.fill(COPERNICUS_CREDIT.replace("™-90", f"™-{metres}"), width=139)
    fig.text(.075, .035, credit, color="#4a6268", fontsize=6.5, va="center", linespacing=1.2)
    receipt["map_views"] = views
    try:
        description = f"{case_subtitle(presentation)}  ·  {caption}" if presentation else caption
        fig.savefig(path, dpi=170, metadata={"Title": title, "Description": description})
    finally:
        plt.close(fig)
