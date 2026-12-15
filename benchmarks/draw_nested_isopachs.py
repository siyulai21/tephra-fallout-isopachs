"""Draw the three-bearing example in the methods note on nested isopachs.

Run python -m benchmarks.draw_nested_isopachs PATH.png in a full installation.
The companion calculation uses exact fractions and needs no plotting packages.
"""

import argparse
from fractions import Fraction as Q
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle
import numpy as np

from .nested_isopachs import disk, fixed_quarter, three_bearings


INK = "#162e40"
MUTED = "#465f72"
SEA = "#096d93"
FIRE = "#c55b15"
BOTH = "#321d46"
GRID = "#c5d1d7"
C = Q(6, 7)
D = fixed_quarter(C)


def profiles(degrees):
    """Radii of the synthetic 4-unit isopach, bearing clockwise from north."""
    parts = three_bearings()
    coarse = np.array([float(row[0]) for row in parts])
    inserted = np.array([float(row[1]) for row in parts])
    fine = np.column_stack((coarse, inserted)).ravel()

    def trace(g):
        values = np.interp(degrees, np.linspace(0, 360, len(g) + 1), np.r_[g, g[0]])
        return float(C * D) / (float(D) - values)

    return trace(coarse), trace(fine)


def xy(degrees, r):
    a = np.deg2rad(degrees)
    return r * np.sin(a), r * np.cos(a)


def diagram():
    fig = Figure(figsize=(12, 6.75), dpi=180, facecolor="white")
    FigureCanvasAgg(fig)
    pair = disk(three_bearings(), D, C)
    fig.text(0.045, 0.937, "The same area at every level", color=INK, fontsize=21, weight="bold", va="center")
    fig.text(
        0.045,
        0.875,
        "Each 4-unit footprint covers a quarter of the disk. The two surfaces share all coarse knots.",
        color=MUTED,
        fontsize=12,
        va="center",
    )
    angles = np.linspace(0, 360, 36001)
    a, b = profiles(angles)
    both = np.minimum(a, b)
    groups = [("Coarse", SEA, a), ("After bisection", FIRE, b), ("Shared footprint", BOTH, both)]
    for i, (name, color, radius) in enumerate(groups):
        center = 0.185 + i * 0.315
        fig.text(center, 0.787, name, color=color, fontsize=14, ha="center", weight="bold")
        ax = fig.add_axes([center - 0.14, 0.30, 0.28, 0.455], aspect="equal")
        ax.set(xlim=(-1.13, 1.13), ylim=(-1.1, 1.18))
        ax.set_axis_off()
        ax.add_patch(Circle((0, 0), 1, edgecolor=GRID, facecolor="#f5f8f9", lw=1.2))
        if i == 2:
            for r, c in [(a, SEA), (b, FIRE)]:
                ax.fill(*xy(angles, r), color=c, alpha=0.18, lw=0)
                ax.plot(*xy(angles, r), color=c, lw=0.9)
        ax.fill(*xy(angles, radius), color=color, lw=0)
        ax.plot(*xy(angles, radius), color=color, lw=0.85)
        for bearing in range(0, 360, 60):
            common = bearing % 120 == 0
            if not common and i == 0:
                continue
            x, y = xy(bearing, 1)
            ax.plot(
                [0, x],
                [0, y],
                lw=0.8,
                color=INK if common else MUTED,
                linestyle="-" if common else (0, (3, 3)),
                alpha=0.52,
            )
            ax.scatter(
                x,
                y,
                s=25,
                marker="o" if common else "s",
                c=INK if common else "white",
                edgecolors=INK,
                linewidths=1,
                zorder=5,
            )
        ax.scatter(0, 0, c=INK, s=20, marker="o", edgecolors="white", linewidths=0.6, zorder=5)
        ax.text(0, 1.09, "0°", color=MUTED, ha="center", fontsize=9)
        trace = fig.add_axes([center - 0.128, 0.127, 0.256, 0.147])
        if i == 2:
            for r, c in [(a, SEA), (b, FIRE)]:
                trace.plot(angles, r, color=c, lw=1.3, alpha=0.62)
        trace.fill_between(angles, radius, color=color, alpha=0.14)
        trace.plot(angles, radius, color=color, lw=1.85)
        trace.set(xlim=(0, 360), ylim=(-0.015, 1.015))
        trace.set_yticks([0, 0.5, 1], labels=["0", "½", "1"])
        trace.set_xticks(range(0, 361, 60), labels=[f"{j}°" for j in range(0, 361, 60)])
        trace.set_axisbelow(True)
        trace.grid(color=GRID, lw=0.5)
        trace.tick_params(colors=MUTED, labelsize=8, length=0, pad=4)
        trace.spines[:].set_visible(False)
        if not i:
            trace.set_ylabel("Radius", color=MUTED, fontsize=10)
    fig.text(
        0.045,
        0.038,
        "Bearings run clockwise. Circles mark retained outer knots and squares mark new ones.",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.948,
        0.038,
        f"Intersection / union   {100 * float(pair.overlap):.2f}%",
        ha="right",
        color=BOTH,
        fontsize=11,
        weight="bold",
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.path.suffix != ".png":
        parser.error("Choose a fresh PNG path")
    with mpl.rc_context({"font.family": "DejaVu Sans", "path.simplify": False}):
        fig = diagram()
        with args.path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=fig.dpi, metadata={"Software": "Matplotlib"})


if __name__ == "__main__":
    main()
