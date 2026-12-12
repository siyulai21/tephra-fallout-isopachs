"""Compare native gridded medians using the same cartography and extent in every row."""

import textwrap

import matplotlib.pyplot as plt
import numpy as np

from src.empirical_isopach.visualization.deposit_maps import INK, colours, panel
from src.empirical_isopach.visualization.relief import COPERNICUS_CREDIT
from src.empirical_isopach.visualization.style import case_subtitle
from src.empirical_isopach.models.wrapped_angular.geometry import DEFAULT_CONTINUATION, TILT_ONLY, SOURCE_GRADIENT

VIEWS = ("proximal", "intermediate", "full")


def loss_table(scores, path):
    """Compare like events within eruptions and show the eligible-case means."""
    metrics = (
        ("Measured beds", "all", "measured_negative_log_score"),
        ("Absolute log error", "all", "measured_mae_log_cm"),
        ("Reported minima", "all", "minimum_negative_log_score"),
        ("Bearing gaps", "exterior_gap", "measured_negative_log_score"),
    )
    folds = scores[scores.design == "geographic"]
    slugs = sorted(folds.slug.unique())
    n = len(slugs)
    fig, ax = plt.subplots(figsize=(12.8, .37 * n + 2.85))
    try:
        fig.subplots_adjust(left=.03, right=.97, bottom=.02, top=.98)
        ax.set(xlim=(-3.1, 8.8), ylim=(n + 2.7, -4.3))
        ax.axis("off")
        ax.text(-3, -3.5, "Geographic prediction by eruption", color=INK, fontsize=18, weight="bold")
        ax.text(-3, -2.8, "Change from the released fit. Negative values improve prediction. "
                "Scores are mean negative log probabilities or densities, except for absolute log error.",
                color=INK, fontsize=10)
        for i, label in enumerate([*slugs, "Equal-weight mean"]):
            ax.text(-3, i, label, va="center", color=INK, fontsize=10,
                    weight="bold" if i == n else "normal")
        for k, (title, region, metric) in enumerate(metrics):
            pairs = folds[folds.region == region].pivot(index="slug", columns="mode", values=metric)
            pairs = pairs.reindex(slugs)
            left = k * 2.25
            ax.text(left + 1., -1.9, title, ha="center", color=INK, fontsize=11, weight="bold")
            for j, (mode, name) in enumerate(((TILT_ONLY, "Tilt"), (SOURCE_GRADIENT, "Tilt + scatter"))):
                x = left + j
                ax.text(x + .5, -1.17, name, ha="center", color=INK, fontsize=9)
                delta = pairs[mode] - pairs[DEFAULT_CONTINUATION]
                for i, v in enumerate([*delta, delta.mean()]):
                    label, colour = "—", "#9eafb4"
                    if np.isfinite(v):
                        colour = INK
                        label = "0" if abs(v) < .0005 else f"{v:+.3f}".replace("-", "−")
                        ax.add_patch(plt.Rectangle((x, i-.475), .98, .95,
                                     fc="#238d7e" if v < 0 else "#e58c46",
                                     alpha=min(.5, 5 * abs(v)), lw=0))
                    ax.text(x + .5, i, label, color=colour, fontsize=10, ha="center", va="center",
                            weight="bold" if i == n else "normal")
        ax.axhline(n-.5, color=INK, lw=.8)
        ax.text(-3, n + 1.23, "Teal indicates lower loss and orange higher loss. Colour saturates at ±0.1. "
                "Dashes indicate no eligible records. Values round to three decimals.", color=INK, fontsize=9)
        ax.text(-3, n + 1.93, "Bearing gaps use only measured beds outside 12 km with no exterior training "
                "station within ±22.5°. Some gaps contain very few measurements.", color=INK, fontsize=9)
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)


def shared_bounds(receipts, view):
    bounds = np.array([r["map_views"][view]["bounds_km"] for r in receipts])
    return np.r_[bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)]


def common_levels(path, data, meta, receipts, fields, lower, upper):
    """Separate diagnostic showing all sites, including those beyond the native map frames."""
    if not (0 < lower < upper and all(lower in r["levels_cm"] and upper in r["levels_cm"] for r in receipts)):
        raise ValueError("Choose two ordered native levels")
    levels = np.array(max((r["levels_cm"] for r in receipts), key=len))
    points = [data.xy]
    for field in fields:
        radius = field.outer_crossings(lower)
        points.append(np.column_stack((radius * np.sin(field.angles) * field.axis,
                                       radius * np.cos(field.angles) / field.axis)))
    extent = np.vstack(points)
    lo, hi = np.nanmin(extent, axis=0), np.nanmax(extent, axis=0)
    pad = .095 * (hi - lo).max()
    bounds = np.r_[lo - pad, hi + pad]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), dpi=160)
    try:
        fig.subplots_adjust(left=.055, right=.98, bottom=.25, top=.78, wspace=.25)
        fig.text(.055, .91, receipts[0]["presentation"]["title"], color=INK, fontsize=18, weight="bold")
        fig.text(.055, .85, case_subtitle(receipts[0]["presentation"]), color=INK, fontsize=11)
        fig.text(.98, .91, f"Same levels in every fit   /   {lower:g}–{upper:g} cm",
                 color=INK, fontsize=13, ha="right")
        fig.text(.98, .85, f"All {len(data.xy)} records in frame", color=INK, fontsize=11, ha="right")
        labels = ("Released fit", "Tilt only", "Tilt + scatter")
        resolutions = set()
        for ax, name, field, receipt in zip(axes, labels, fields, receipts, strict=True):
            handles, view = panel(ax, field, data, meta, bounds, levels, colours(len(levels)), lower, upper, full=True)
            resolutions.add(view["dem"]["arcseconds"])
            z = np.array(receipt["outer_contour"]["mapped_log10_cm"])
            count = np.count_nonzero(z >= np.log10(upper))
            ax.set_title(name, loc="left", color=INK, weight="bold", fontsize=12, pad=9)
            ax.set_title(f"{count} sites inside {upper:g} cm", loc="right", color=INK, fontsize=10, pad=9)
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .092), ncol=len(handles),
                   frameon=False, fontsize=10, columnspacing=2., handletextpad=.5)
        terrain_credit(fig, resolutions, 6.2)
        fig.savefig(path, pil_kwargs={"quality": 94, "subsampling": 0, "optimize": True})
    finally:
        plt.close(fig)


def terrain_credit(fig, resolutions, height):
    credit = "NOAA ETOPO 2022  ·  GSHHG shorelines"
    for resolution, metres in ((1, 30), (3, 90)):
        if resolution in resolutions:
            credit += "\n" + textwrap.fill(COPERNICUS_CREDIT.replace("™-90", f"™-{metres}"), 180)
    fig.text(.055, .29/height, credit, color="#4a6268", fontsize=6.8, va="center")


def paired_plate(path, data, meta, receipts, fields, unchanged):
    """Labels and limits remain native to each row even when the visible spans change."""
    height = 10.8 + 4.4 * (len(fields) - 2)
    fig = plt.figure(figsize=(14., height), dpi=150)
    grid = fig.add_gridspec(len(fields), 3, left=.055, right=.98, bottom=1.45/height, top=1-1.88/height,
                           hspace=.41, wspace=.25)
    presentation = receipts[0]["presentation"]
    fig.text(.055, 1-.55/height, presentation["title"], color=INK, fontsize=18, weight="bold")
    fig.text(.055, 1-.91/height, case_subtitle(presentation), color=INK, fontsize=11)
    fig.text(.98, 1-.57/height, "Median airfall thickness  /  cm", color=INK, fontsize=11, ha="right")
    fig.text(.98, 1-.91/height, f"{len(data.xy)} records   ·   matched map extents", color=INK, fontsize=10, ha="right")
    levels = np.array(max((r["levels_cm"] for r in receipts), key=len))
    palette = colours(len(levels))
    resolutions = set()
    try:
        for row, (receipt, field) in enumerate(zip(receipts, fields, strict=True)):
            outer = receipt["outer_contour"]
            inner = receipt["inner_contour"]["level_cm"]
            name = ("Released fit", "Tilt only", "Source gradient  ·  tilt and local bed variability")[row]
            if row == 1 and unchanged:
                name = "Both alternatives  ·  identical field"
            y = 1 - (1.36 + row * 4.4) / height
            fig.text(.055, y, name, weight="bold", color=("#566873", "#066f71", "#684087")[row], fontsize=12)
            volume = receipt["median_map_volume_km3"]
            value = f"{volume:,.0f}" if volume >= 1000 else f"{volume:,.3g}"
            description = (f"{value} km³   ·   "
                           f"{outer['level_cm']:g}–{inner:g} cm   ·   "
                           f"{outer['inside']} of {len(data.xy)} sites inside outer line")
            fig.text(.98, y, description, fontsize=10, color=INK, ha="right")
            for col, key in enumerate(VIEWS):
                ax = fig.add_subplot(grid[row, col])
                handles, view = panel(
                    ax, field, data, meta, shared_bounds(receipts, key), levels, palette,
                    outer["level_cm"], inner, full=key == "full",
                )
                resolutions.add(view["dem"]["arcseconds"])
                label = "Full deposit" if key == "full" else key.title()
                ax.set_title(label, loc="left", color=INK, fontweight="bold", fontsize=10, pad=7)
                count = view["sites_in_frame"]
                ax.set_title(f"{count} {'site' if count == 1 else 'sites'}", loc="right", color=INK, fontsize=9, pad=7)
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .58/height), ncol=len(handles),
                   frameon=False, fontsize=9, columnspacing=2., handletextpad=.5)
        terrain_credit(fig, resolutions, height)
        fig.savefig(path, pil_kwargs={"quality": 94, "subsampling": 0, "optimize": True})
    finally:
        plt.close(fig)
