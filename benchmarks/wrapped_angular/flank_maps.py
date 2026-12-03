"""Draw matched isopachs at three scales and measure the audited northern sectors."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from src.Laea import make_laea_transform
from src.empirical_isopach.core.audit import audited_data
from src.empirical_isopach.core.catalog import datasets
from src.empirical_isopach.core.earth import EarthDomain
from src.empirical_isopach.visualization.deposit_field import PolarField, read_grid
from src.empirical_isopach.visualization.deposit_maps import (
    colours,
    draw_relief,
    frames,
    plot_observations,
    regular_axes,
)
from src.empirical_isopach.visualization.relief import COPERNICUS_CREDIT
from src.empirical_isopach.visualization.style import case_subtitle
from .flank import CASE, HERE, RELEASED

INK = "#183c46"
RELEASE_INK = "#805273"
REVISED_INK = "#075d67"
LEVELS = np.array([0.5, 1, 2, 4, 8, 16, 32.0])


def profiles(field, bearings):
    index = (np.asarray(bearings) % 360) * len(field.angles) / 360
    lower = np.floor(index).astype(int)
    t = index - lower
    z = field.log10_cm
    return PolarField(field.radii, z[:, lower] * (1 - t) + z[:, (lower + 1) % z.shape[1]] * t, field.axis)


def sector_metrics(field, latitude):
    # Integrate all disjoint radial intervals with midpoint bearings in the two
    # contiguous 45-degree sectors used by the independent source audit.
    start, span = 292.5, 90.0
    domain = EarthDomain.wgs84(latitude)
    rows = []
    for level in LEVELS[:5]:
        row = dict(level_cm=level, global_area_km2=field.area(level))
        for count in (90, 180):
            section = profiles(field, start + (np.arange(count) + 0.5) * span / count)
            row[f"sector_area_{count}_km2"] = section.area(level) * span / 360
        for bearing in (315, 0, 45, 90, 135, 270):
            radius = profiles(field, [bearing]).outer_crossings(level)[0]
            row[f"outer_{bearing:03d}_km"] = domain.arc_km(radius)
        rows.append(row)
    return rows


def lines(ax, field, x, y, levels, color, labels=False, width=0.9):
    z = field.on_grid(x, y)
    levels = np.log10(levels)
    visible = levels[(levels > np.nanmin(z)) & (levels < np.nanmax(z))]
    if not len(visible):
        return
    cs = ax.contour(x, y, z, levels=visible, colors=color, linestyles="solid", linewidths=width, zorder=3)
    if labels:
        text = ax.clabel(
            cs,
            levels=visible[:: max(1, int(np.ceil(len(visible) / 4)))],
            inline=False,
            fmt=lambda v: f"{10**v:g}",
            fontsize=7,
        )
        for label in text:
            label.set_path_effects([patheffects.withStroke(linewidth=2.0, foreground="#fffdf7")])


def style_map(ax, bounds):
    ax.set(xlim=bounds[[0, 2]], ylim=bounds[[1, 3]], aspect="equal", xlabel="Easting from vent (km)")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(5))
    ax.grid(alpha=0.15, linewidth=0.5)
    ax.tick_params(colors=INK, labelsize=8)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)


def archive_marks(ax, meta):
    tr = make_laea_transform(*meta["vent_lonlat"])[0]
    for name, lon, lat in [("Eifel", 6.5951, 50.2825), ("Vienna", 16.3738, 48.2082), ("Baltic", 18.0, 56.0)]:
        x, y = tr.transform(lon, lat)
        if name == "Eifel":
            ax.scatter(x, y, s=17, edgecolors="#752a53", facecolor="white", marker="D", lw=0.85, zorder=8)
        else:
            ax.scatter(x, y, s=16, color="#752a53", marker="+", lw=0.9, zorder=8)
        text = ax.annotate(
            name,
            (x, y),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            fontsize=7,
            color="#6d2e4e",
            zorder=9,
        )
        text.set_path_effects([patheffects.withStroke(linewidth=2.0, foreground="white")])


def campanian(grids, output):
    record = next(d for d in datasets() if d["slug"] == CASE)
    old = Path("data/eruptions/Campanian_Ignimbrite_fit.csv")
    plt.rcParams["font.size"] = 9
    panels = [
        ("earlier", "original", "Earlier audit · original wrapped fit", old),
        ("current", RELEASED, "Current audit · released wrapped fit", record["path"]),
        ("current", "two-reach", "Current audit · two transport reaches", record["path"]),
    ]
    fields = {f.stem: read_grid(f) for f in sorted(grids.glob("*-full.npz"))}
    rows = []
    latitude = audited_data(record["path"])[1]["vent_lonlat"][1]
    for tag, field in fields.items():
        for row in sector_metrics(field, latitude):
            rows.append(dict(experiment=tag, **row))
    pd.DataFrame(rows).to_csv(output / "campanian-sectors.csv", index=False)
    # The union includes the entire outer 0.5 cm line in every panel.
    boxes = [
        frames(fields[f"{edition}-{mode}-full"], audited_data(path)[0], 0.5)[0]
        for edition, mode, _, path in panels
    ]
    bounds = np.r_[np.min(boxes, axis=0)[:2], np.max(boxes, axis=0)[2:]]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.9))
    for ax, (edition, mode, title, path) in zip(axes, panels, strict=True):
        data, meta = audited_data(path)
        field = fields[f"{edition}-{mode}-full"]
        draw_relief(ax, bounds, meta["vent_lonlat"])
        x, y = regular_axes(bounds, 600)
        lines(ax, field, x, y, LEVELS, REVISED_INK, labels=True)
        plot_observations(ax, data, meta, LEVELS, colours(len(LEVELS)), bounds)
        archive_marks(ax, meta)
        style_map(ax, bounds)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK)
    axes[0].set_ylabel("Northing (km)")
    fig.subplots_adjust(left=0.046, right=0.995, top=0.85, bottom=0.18, wspace=0.14)
    fig.suptitle(
        "Campanian Ignimbrite · the northwestern flank",
        x=0.046,
        y=0.965,
        ha="left",
        fontweight="bold",
        fontsize=17,
        color=INK,
    )
    fig.text(
        0.046,
        0.887,
        "39.85 ± 0.14 ka · Plinian and co-ignimbrite airfall · Median thickness in cm",
        color=INK,
        fontsize=10,
    )
    fig.text(
        0.046,
        0.077,
        "Circles include reported minima. Triangles show upper limits and squares show ranges. "
        "The Eifel diamond marks cryptotephra. The two crosses mark prediction probes.",
        fontsize=9,
    )
    fig.text(0.046, 0.038, "NOAA ETOPO 2022 relief and GSHHG shorelines", fontsize=8, color="#49636b")
    fig.savefig(output / "campanian-flank.png", dpi=150)
    plt.close(fig)


def relief_credit(fig, resolutions):
    credit = ["NOAA ETOPO 2022 relief and GSHHG shorelines"]
    for arcsec, metres in ((1, 30), (3, 90)):
        if arcsec in resolutions:
            credit.append(COPERNICUS_CREDIT.replace("™-90", f"™-{metres}"))
    fig.text(0.045, 0.012, "\n".join(credit), fontsize=5.7, color="#49636b", va="bottom")


def survey_plate(record, reference, candidate, dest):
    data, meta = audited_data(record["path"])
    receipt = json.loads((reference / "deposit.json").read_text())
    other = json.loads((candidate / "deposit.json").read_text())
    f, g = [read_grid(p / "median-grid.npz") for p in (reference, candidate)]
    outer = min(receipt["outer_contour"]["level_cm"], other["outer_contour"]["level_cm"])
    boxes = [frames(h, data, outer)[0] for h in (f, g)]
    full = np.r_[np.min(boxes, axis=0)[:2], np.max(boxes, axis=0)[2:]]
    scales = [
        ("Proximal", np.array(receipt["map_views"]["proximal"]["bounds_km"])),
        ("Intermediate", np.array(receipt["map_views"]["intermediate"]["bounds_km"])),
        ("Full deposit", full),
    ]
    levels = np.union1d(receipt["levels_cm"], other["levels_cm"])
    fig, axes = plt.subplots(1, 3, figsize=(13.7, 5.3))
    resolutions = set()
    for ax, (label, bounds) in zip(axes, scales, strict=True):
        _, dem = draw_relief(ax, bounds, meta["vent_lonlat"])
        resolutions.add(dem["arcseconds"])
        x, y = regular_axes(bounds, 520)
        # The catalogues use a doubling series. The shared plot draws the same
        # levels on both surfaces, including every eligible innermost rank.
        selected = levels[
            (levels >= (outer if label == "Full deposit" else 0.5))
            & (levels <= max(receipt["inner_contour"]["level_cm"], other["inner_contour"]["level_cm"]))
        ]
        lines(ax, f, x, y, selected, RELEASE_INK)
        lines(ax, g, x, y, selected, REVISED_INK, labels=True)
        handles, count = plot_observations(ax, data, meta, levels, colours(len(levels)), bounds)
        style_map(ax, bounds)
        ax.set_title(f"{label} · {count} sites", loc="left", color=INK, fontweight="bold", fontsize=10)
    axes[0].set_ylabel("Northing (km)")
    title = record["presentation"]["title"]
    fig.suptitle(title, x=0.045, y=0.976, ha="left", color=INK, fontweight="bold", fontsize=16)
    fig.text(
        0.045,
        0.895,
        case_subtitle(record["presentation"]) + "  ·  Median thickness in cm",
        color=INK,
        fontsize=10,
    )
    fig.subplots_adjust(left=0.045, right=0.995, top=0.83, bottom=0.20, wspace=0.19)
    lines_key = [
        Line2D([], [], color=c, lw=1.4, label=l)
        for l, c in [("Released wrapped fit", RELEASE_INK), ("Two-reach fit", REVISED_INK)]
    ]
    fig.legend(
        handles=lines_key + handles,
        loc="lower left",
        bbox_to_anchor=(0.038, 0.065),
        fontsize=8,
        frameon=False,
        ncol=len(lines_key + handles),
    )
    relief_credit(fig, resolutions)
    fig.savefig(dest, dpi=128)
    plt.close(fig)


def proximal_detail(packets, output):
    """Trace previously disputed, sometimes unpublished levels at a common local scale."""
    cases = (("pinatubo-1991-layer-c", 13, 24), ("sakurajima-bunmei", 128, 5), ("sakurajima-anei", 128, 4))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.8))
    resolutions = set()
    for ax, (slug, cm, half) in zip(axes, cases, strict=True):
        record = next(r for r in datasets() if r["slug"] == slug)
        data, meta = audited_data(record["path"])
        bounds = np.array([-half, -half, half, half], dtype=float)
        fields = [
            read_grid(p / "median-grid.npz")
            for p in (
                Path("eruptions", slug, "results/wrapped-angular-covariance"),
                packets / f"two-reach-{slug}",
            )
        ]
        _, dem = draw_relief(ax, bounds, meta["vent_lonlat"])
        resolutions.add(dem["arcseconds"])
        x, y = regular_axes(bounds, 550)
        for field, ink in zip(fields, (RELEASE_INK, REVISED_INK), strict=True):
            lines(ax, field, x, y, np.array([cm]), ink, width=1.15)
        plot_observations(ax, data, meta, LEVELS, colours(len(LEVELS)), bounds)
        style_map(ax, bounds)
        label = {
            "pinatubo-1991-layer-c": "Pinatubo",
            "sakurajima-bunmei": "Bunmei",
            "sakurajima-anei": "An-ei",
        }[slug]
        ax.set_title(f"{label} · {cm} cm", loc="left", fontweight="bold", color=INK)
    axes[0].set_ylabel("Northing (km)")
    fig.suptitle("Source-area contour details", x=0.06, ha="left", color=INK, fontweight="bold", fontsize=15)
    fig.subplots_adjust(left=0.06, right=0.988, top=0.84, bottom=0.20, wspace=0.22)
    key = [
        Line2D([], [], color=ink, label=name)
        for ink, name in ((RELEASE_INK, "Released wrapped fit"), (REVISED_INK, "Two-reach fit"))
    ]
    fig.legend(handles=key, loc="lower left", bbox_to_anchor=(0.055, 0.065), ncol=2, frameon=False)
    relief_credit(fig, resolutions)
    fig.savefig(output / "source-details.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--grids", type=Path, help="Five crossed-audit grids written by flank.py")
    parser.add_argument("--packets", type=Path, help="Directory containing two-reach-<slug> packets")
    parser.add_argument("--detail", action="store_true", help="Draw the three source-area contour checks")
    parser.add_argument("--case", action="append", choices=[d["slug"] for d in datasets()])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.grids:
        campanian(args.grids, args.output)
    if args.detail:
        if not args.packets:
            parser.error("--detail requires --packets")
        proximal_detail(args.packets, args.output)
    if args.packets:
        dest = args.output / "atlas"
        dest.mkdir(exist_ok=True)
        for record in datasets():
            slug = record["slug"]
            if args.case and slug not in args.case:
                continue
            folder = args.packets / f"two-reach-{slug}"
            survey_plate(
                record,
                Path("eruptions") / slug / "results/wrapped-angular-covariance",
                folder,
                dest / f"{slug}.png",
            )
