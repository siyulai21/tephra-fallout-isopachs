"""Illustrate the frozen analytic deposits and survey extents without fitting a model."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import NullLocator
import numpy as np

from .calibration_design import EARTH, FIELDS, METRIC, SEEDS, true_km3, true_log_cm
from .calibration_inputs import read
from .calibration_receipts import require
from .calibration_runs import STUDY

INK = "#142f40"
MAP_LEVELS = (.5, 1., 8., 32., 128., 512., 2048.)
MAP_COLORS = ("#dcf0eb", "#a6ddcf", "#5fbcbc", "#2d91a5", "#255982", "#182e50")
LINES = {
    "single": (INK, "-"), "fork": ("#a03b15", (0, (6, 2))),
    "secondary": ("#69499a", (0, (3, 2))), "diffuse": ("#00776c", "-"),
}


def outer_radii(inputs):
    """Return the actual largest equal-area radius for each design and replicate."""
    trials, _, _ = read(inputs)
    by_layout = {}
    for _, shape, seed, arm, data in trials:
        if arm not in ("truncated", "inspected"):
            continue
        require(len(data.xy) == (72 if arm == "truncated" else 96), "Unexpected survey size")
        radius = float(EARTH.rho(data.xy).max())
        key = (seed, arm)
        require(by_layout.setdefault(key, radius) == radius, "Different layout within a replicate")
    return np.array([[by_layout[seed, arm] for seed in SEEDS] for arm in ("truncated", "inspected")])


def fraction_outside(shape, radius):
    return true_km3(shape, radius) / true_km3(shape)


def range_label(fractions):
    """Give ranges of percentages without displaying positive tails as zero."""
    low, high = np.sort(100.*np.asarray(fractions))[[0, -1]]
    if high < .01:
        return "<0.01%"
    places = 2 if high < 3. else 1

    def display(z):
        return "<0.01" if z < .01 else f"{z:.{places}f}"

    a, b = display(low), display(high)
    return f"{b}%" if a == b else f"{a}–{b}%"


def maps(fig):
    """Only the maps are rasterized on a square grid. Curves use analytic radial mass."""
    axis = np.linspace(-500., 500., 501)
    xy = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2) / METRIC
    cmap = ListedColormap(MAP_COLORS)
    norm = BoundaryNorm(MAP_LEVELS, len(MAP_COLORS))
    for i, shape in enumerate(FIELDS):
        ax = fig.add_axes((.072 + i*.232, .494, .201, .360))
        thickness = np.exp(true_log_cm(shape, xy, 0.)).reshape(len(axis), len(axis))
        edge = np.r_[thickness[[0, -1]].ravel(), thickness[:, [0, -1]].ravel()]
        require(edge.max() < MAP_LEVELS[0] and thickness.max() < MAP_LEVELS[-1],
                "A displayed level reaches the map or colour boundary")
        image = ax.contourf(axis, axis, thickness, levels=MAP_LEVELS, cmap=cmap, norm=norm)
        ax.contour(axis, axis, thickness, levels=MAP_LEVELS[:2], colors=INK, linewidths=.65)
        ax.plot(0., 0., "^", ms=7., color="#ac3617", markeredgecolor="white", markeredgewidth=.8)
        ax.set_title(f"{shape.title()}     {true_km3(shape):g} km³", color=INK, weight="bold",
                     fontsize=12.5, pad=8)
        ax.set_aspect("equal")
        ticks = [-400, -200, 0, 200, 400]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks, ticks if not i else [""]*len(ticks))
        ax.spines[:].set_edgecolor("#bfcfd6")
        ax.tick_params(length=0., labelsize=8.8, pad=4, colors=INK)
        if not i:
            ax.set_ylabel("Along the reference axis (km)", color=INK)
    bar = fig.colorbar(image, cax=fig.add_axes((.318, .431, .443, .017)), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_ticks(MAP_LEVELS, labels=[f"{z:g}" for z in MAP_LEVELS])
    bar.ax.tick_params(labelsize=9.2, length=0., pad=3., colors=INK)
    fig.text(.299, .434, "True thickness (cm)", color=INK, ha="right", fontsize=10.7)


def profiles(fig, radii):
    ax = fig.add_axes((.072, .095, .435, .225))
    ax.set_xscale("log")
    ax.set_xlim(3., EARTH.rho_max)
    ax.set_ylim(0., 100.)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ticks = [3, 10, 30, 100, 300, 1000, 3000, 10000]
    ax.set_xticks(ticks, [f"{k:,}" for k in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", color="#d6e0e3", lw=.7)
    ax.tick_params(length=0., labelsize=9.3, pad=4., colors=INK)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Equal-area radius from vent (km)", labelpad=6, color=INK)
    for ring, values in zip((6, 8), radii, strict=True):
        ax.axvspan(values.min(), values.max(), color="#d9e2e7", zorder=0)
        ax.text(np.sqrt(values.min()*values.max()), 104., f"{ring} rings", fontsize=9.,
                color=INK, ha="center")
    r = np.geomspace(3., EARTH.rho_max, 700)
    for shape in FIELDS:
        color, style = LINES[shape]
        ax.plot(r, 100.*fraction_outside(shape, r), color=color, linestyle=style, lw=2.)
    fig.text(.033, .363, "Share of total volume beyond a given radius", color=INK, weight="bold", fontsize=12.6)
    fig.text(.558, .363, "Beyond the outermost station", color=INK, weight="bold", fontsize=12.6)
    fig.text(.558, .322, "Ranges across the three layouts", color=INK, fontsize=10.2)
    table = fig.add_axes((.558, .049, .412, .253))
    table.set(xlim=(0., 1.), ylim=(0., 5.))
    table.axis("off")
    for i, (values, label) in enumerate(zip(radii, ("Six rings", "Eight rings"), strict=True)):
        x = .559 + .302*i
        table.text(x, 4.68, label, ha="center", color=INK, weight="bold", fontsize=10.6)
        table.text(x, 4.12, f"{values.min():.0f}–{values.max():.0f} km", ha="center", color=INK, fontsize=9.6)
    for i, shape in enumerate(FIELDS):
        y = 3.48 - i*.93
        color, style = LINES[shape]
        if i % 2 == 0:
            table.axhspan(y-.45, y+.45, facecolor="#f1f5f7", zorder=0)
        table.plot([.018, .105], [y]*2, color=color, linestyle=style, lw=2.)
        table.text(.129, y, shape.title(), fontsize=10.5, color=INK, va="center")
        for j, values in enumerate(radii):
            table.text(.559+.302*j, y, range_label(fraction_outside(shape, values)),
                       va="center", ha="center", color=INK, fontsize=10.5)


def plot(output, inputs):
    radii = outer_radii(inputs)
    fig = plt.figure(figsize=(13., 7.65))
    fig.text(.033, .932, "Four deposits with known fallout volumes", color=INK, fontsize=19., weight="bold")
    fig.text(.033, .898, "The reference bearing points up. The triangle marks the vent. Both axes give kilometres in an equal-area projection.",
             color=INK, fontsize=11.1)
    maps(fig)
    profiles(fig, radii)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--inputs", type=Path, default=STUDY / "synthetic/inputs.npz")
    args = parser.parse_args()
    plot(args.output, args.inputs)
