"""Compare native gridded medians using the same cartography and extent in every row."""

import textwrap

import matplotlib.pyplot as plt
import numpy as np

from src.empirical_isopach.visualization.deposit_maps import INK, colours, panel
from src.empirical_isopach.visualization.relief import COPERNICUS_CREDIT
from src.empirical_isopach.visualization.style import case_subtitle

VIEWS = ("proximal", "intermediate", "full")


def shared_bounds(receipts, view):
    bounds = np.array([r["map_views"][view]["bounds_km"] for r in receipts])
    return np.r_[bounds[:, :2].min(axis=0), bounds[:, 2:].max(axis=0)]


def terrain_credit(fig, resolutions, height):
    credit = "NOAA ETOPO 2022  ·  GSHHG shorelines"
    for resolution, metres in ((1, 30), (3, 90)):
        if resolution in resolutions:
            credit += "\n" + textwrap.fill(COPERNICUS_CREDIT.replace("™-90", f"™-{metres}"), 180)
    fig.text(.055, .29/height, credit, color="#4a6268", fontsize=6.8, va="center")


def paired_plate(path, data, meta, receipts, fields):
    """Labels and limits remain native to each row even when the visible spans change."""
    height = 10.8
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
            name = ("Previous fit", "Local direction")[row]
            y = 1 - (1.36 + row * 4.4) / height
            fig.text(.055, y, name, weight="bold", color=("#566873", "#066f71")[row], fontsize=12)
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
